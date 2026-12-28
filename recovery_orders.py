"""Read-only operator view. Validate the source and two distinct drills before aggregating."""
from hashlib import sha256
import json
from pathlib import Path

import exhausted_review
import journey_review
import recovery_review
from restart_review import require, same
import site_cost
import version_review

ROOT = Path(__file__).with_name("examples")


def read(run,root=ROOT):
    pins = json.loads((root/"recovery-orders.json").read_bytes())[run]
    return read_pinned(run,pins,root)


def read_pinned(run,pins,root=ROOT):
    evidence = {}
    for name,digest in pins.items():
        raw = (root/f"{name}-{run}.json").read_bytes()
        require(sha256(raw).hexdigest()==digest,"changed evidence: "+name)
        evidence[name] = raw
    return evidence


def summarize(run,evidence):
    raw = evidence["journey"]
    anchor = sha256(raw).hexdigest()
    source = json.loads(raw)
    commit = source["commit"]
    baseline = journey_review.audit(source,commit,run)
    require(source["placement_mode"]=="ordinary","unexpected intervention")
    docs = {k:json.loads(v) for k,v in evidence.items() if k!="journey"}
    count = sum(k.startswith("candidate-") for k in docs)
    names = [f"candidate-{i+1}" for i in range(count)]
    outcome, = [k for k in ("replacement","manual-case") if k in docs]
    require(set(docs)=={"version-check","cost",outcome,*names},"ambiguous report")
    version = version_review.audit(raw,docs["version-check"],commit,run,anchor)
    placement = docs[outcome]
    sites = [docs[n] for n in names]
    pending = outcome=="manual-case"
    ledger = site_cost.audit(docs["cost"],commit,run,sites,exhausted=pending)
    if pending:
        case = exhausted_review.build(raw,sites,commit,run,anchor,placement["origin"],
                   placement["source"]["replica_id"],["skipped/skipped/skipped"]*3,"ordinary")
        require(same(case,placement),"case mismatch")
        accepted = 0
        spans = []
    else:
        receipt = recovery_review.audit(raw,placement,commit,run,anchor,placement["origin"],sites)
        accepted = receipt["accepted_batches"]
        spans = [o["end"]-o["start"] for o in placement["outputs"]]
    flow = source["journey"]
    transfers = flow["budget"]["decisions"]
    received = sum(r["reply"]["size"] for r in flow["attempts"] if r["reply"] is not None)
    require(received==sum(a["observed_bytes"] for a in transfers),"receiver and retry ledger disagree")
    books = flow["stages"][-1]["books"]
    require(books["published"]["posted"]==books["verified"]["posted"],"unsettled events")
    # A synthetic verification batch covers all three steps. It is not a new training step.
    samples = version["fetch_verify_compute_ns"]
    source_usage = dict(units=baseline["units"],checkpoints=baseline["published"],
                        retained=baseline["bytes_retained"],debited=sum(a["debit"] for a in transfers),
                        received=received,
                        posted_after_recheck=len(books["verified"]["added"]))
    storage = dict(received=version["transferred"],batches=version["batches"],
                   accepted=version["accepted"],recheck_ns=version["storage_recheck_ns"] or None,
                   fetch_ns=sum(s[0] for s in samples),verify_ns=sum(s[1] for s in samples),
                   unaccepted_ns=sum(s[2] for s in samples[:-1]),accepted_ns=samples[-1][2])
    target = dict(screened=count,download_jobs=sum(x["downloaded"] for x in ledger["sites"]),
                  image_build_s=sum(x["build_s"] for x in ledger["sites"]),
                  batches=len(spans),accepted=accepted,unaccepted_ns=sum(spans[:-1]),
                  accepted_ns=spans[-1] if spans else None,manual=pending)
    return dict(run=run,elapsed_s=ledger["elapsed_s"],source=source_usage,store=storage,
                placement=target,release=False)


def render(summary):
    bill,store,site = [summary[x] for x in ("source","store","placement")]
    def ms(n):
        return "未测" if n is None else f"{n/1e6:,.2f}"
    elapsed = store["recheck_ns"]
    check = "这一版未复查存储副本。" if elapsed is None else "提交时复查副本分别耗时 "+"、".join(ms(t) for t in elapsed)+" 毫秒。"
    status = "暂停，转值班人员复核" if site["manual"] else "接收端验证通过"
    return f"""### 订单试验 {summary['run']} · {status}

源端发布 {bill['checkpoints']} 份文件，保留 {bill['retained']:,} 字节。传输额度消耗 {bill['debited']:,} 字节，收到 {bill['received']:,} 字节。按验证计 {bill['units']} 个模拟单位，再次对账新增 {bill['posted_after_recheck']}。

| 隔离试验 | 计算批数 | 验收批数 | 未验收计算耗时（毫秒） | 已验收计算耗时（毫秒） |
| --- | ---: | ---: | ---: | ---: |
| 对象版本 | {store['batches']} | {store['accepted']} | {ms(store['unaccepted_ns'])} | {ms(store['accepted_ns'])} |
| 跨主机 | {site['batches']} | {site['accepted']} | {ms(site['unaccepted_ns'])} | {ms(site['accepted_ns'])} |

对象服务向恢复进程交付 {store['received']:,} 字节。{check}
跨主机筛选 {site['screened']} 台，实际下载作业 {site['download_jobs']} 个，候选镜像构建合计 {site['image_build_s']} 秒。
工作流历时 {summary['elapsed_s']} 秒。两个试验都复用源订单，批数不折算训练进度或客户账单。"""


if __name__=="__main__":
    for identity in json.loads((ROOT/"recovery-orders.json").read_bytes()):
        print(render(summarize(identity,read(identity))))
