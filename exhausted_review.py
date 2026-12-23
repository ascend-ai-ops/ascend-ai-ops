"""Build an operator case only for a complete, verified no-placement outcome."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re

from journey_review import audit as audit_source
from recovery_review import selection
from restart_review import require, same
from screening_review import study


def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def describe(source,site):
    profile = site["cpu"]
    rows = profile["calibration"]
    want = source["calibration"][len(rows)-1]
    got = rows[-1]
    changes = [k for k in ("adam","rng") if not same(got[k],want[k])]
    changes.extend(k for k in want["reference"] if not same(got["reference"][k],want["reference"][k]))
    metadata = [k for k in source if k not in ("cpu","calibration") and not same(source[k],profile[k])]
    require(changes or metadata,"unexplained denial")
    return dict(slot=site["slot"],site=site["site"],cpu=profile["cpu"],candidate_digest=digest(site),
                updates=len(rows),changed=sorted(changes),runtime_changes=sorted(metadata),
                injected=site["requested_shift"]==len(rows),container_ns=site["container_ns"])


def build(raw,sites,commit,run,anchor,origin,replica,effects,mode):
    source = json.loads(raw)
    require(sha256(raw).hexdigest()==anchor and re.fullmatch("[0-9a-f]{64}",origin),"source identity")
    require(re.fullmatch("[1-9][0-9]*",replica),"missing source artifact")
    require(mode in ("ordinary","rng-drill") and source["placement_mode"]==mode,"unexpected scenario")
    require(same(effects,["skipped/skipped/skipped"]*3),"missing or active transfer")
    summary = audit_source(source,commit,run)
    study(source["replay_cpu"]["calibration"],source["screening"])
    selection(source,dict(origin=origin,anchor=anchor),sites,exhausted=True)
    flow = source["journey"]
    rows = flow["lines"]
    charges = [r["event"] for r in rows]
    require(summary["verified_after_retry"]==3 and summary["units"]==3 and
            all(r["tenant"]==rows[0]["tenant"] and r["order"]==rows[0]["order"] for r in rows)
            and same(flow["stages"][-1]["books"]["verified"]["posted"],charges),"unreconciled source")
    case = dict(schema="placement-hold-v1",run=run,commit=commit,anchor=anchor,origin=origin,
                tenant=rows[0]["tenant"],order=rows[0]["order"],mode=mode,
                source=dict(replica_id=replica,retention_days=1,units=summary["units"],events=charges,
                            checkpoints=[[r["step"],r["size"],r["digest"]] for r in rows]),
                reasons=[describe(source["replay_cpu"],site) for site in sites],
                effects=effects,status="manual_review",automatic_sites_left=0,transfers=0,
                accepted_batches=0,additional_units=0,release=False,
                options=["keep_hold","close_migration","request_one_probe"])
    return dict(case,case_id=digest(case))


def render(case):
    header = "模拟故障演练" if case["mode"]=="rng-drill" else "常规筛选"
    lines = ["## 迁移暂停，等待人工决策", "",
             f'{header}。租户 `{case["tenant"]}` 的订单 `{case["order"]}` 已用完三次筛选机会。',
             "源站三份检查点已验收，原模拟账单保留三个单位。目标站下载、恢复验收和新增计量均为零。", "",
             "| 候选 | 检查步数 | 不一致项目 | 执行受控扰动 |", "| --- | ---: | --- | --- |"]
    for r in case["reasons"]:
        mismatch = ", ".join(r["changed"]+r["runtime_changes"])
        lines.append(f'| {r["slot"]} | {r["updates"]} | {mismatch} | {"是" if r["injected"] else "否"} |')
    lines += ["",f'接管单 `{case["case_id"]}`。',
              "合成副本的保留设置为一天。复测前需另行核验其可用性。",
              "可继续冻结、关闭本次迁移，或申请一次仅校准的复测。任何选择都不能直接下载、发布或扣费。"]
    return "\n".join(lines)


if __name__=="__main__":
    env = os.environ
    paths = sorted(Path("candidates").glob("candidate-*.json"))
    require([p.name for p in paths]==[f"candidate-{i}.json" for i in range(1,4)] and
            not Path("replacement.json").exists(),"ambiguous outcome")
    case = build(Path("journey.json").read_bytes(),[json.loads(p.read_bytes()) for p in paths],
                 env["GITHUB_SHA"],env["GITHUB_RUN_ID"],env["SOURCE_ANCHOR"],env["SOURCE_BOOT"],
                 env["SOURCE_REPLICA"],env["SITE_EFFECTS"].split(","),
                 "rng-drill" if env["EXHAUST_SITES"]=="true" else "ordinary")
    Path("manual-case.json").write_text(json.dumps(case,indent=2,sort_keys=True)+"\n")
    with open(env["GITHUB_STEP_SUMMARY"],"a") as stream:
        print(render(case),file=stream)
    print(case["status"],case["case_id"])
