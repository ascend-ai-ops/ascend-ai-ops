"""One approved CPU receipt, one advisory opinion and one read-only monitoring handoff."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from alarm_review import require, same
from handoff_metrics import order_text
from inference_receipt import digest
from operator_entry import checked_history, identity, unique
from order_evolution import check_opinion


ARCHIVE = Path("examples/order-52459599721")
MANIFEST = "a63633d8b58b5b346e6978e1ea1de7cf99a6fea484ab79b602938c57f3ceb275"
OPINION_FILE = "fbaf74a5ae030e3410528ad93415ddc3da92c3292baccc8ce9780b60b27cf299"
OPINION = "2f030adff7e61d20c37c3dde457ef2e894c2488ef1400424cd98aaa9ebd06790"
BOARD = "8497a998fa1debae612eef5bb61135a8099889fe123e41875a614342452ff09e"
PREFIX = "ascend_ops_order_history_"

# Independent of the exporter and the dashboard. Panel order, units and all label sets are fixed
# by this receipt. Only two customer readings are unknown. No panel may disappear into a fallback.
PANELS = {
    "accepted": dict(service=1, order=1, retained=1, ledger=1),
    "review": dict(vetoes=0, unverified=0, pending_tools=1),
    "review_action": dict(action="trace_usage_writer_exit_and_wait", domain="platform_metering", read_only=1),
    "delivery": dict(protected=8, fallback=4, ordinary=964, after_decision=12, batches=241),
    "training": dict(attempts=6, steps=4, samples=2304, effective_samples=1536, effective_reward=924),
    "usage_seconds": dict(writer=0.001738467, prepare_order=2.068765013, writer_exit_and_wait=2.156038858,
                          copy_order=0.016744526, remove_sidecars=0.088496037, remove_writer=0.077985406,
                          to_host_read=0.090725283, host_read=0.011563346),
    "handoff": dict(checkpoint=1, loaded=1, prediction=1, boot=1, serial=1, harness=1, shutdown=1),
    "reclaimed": dict(training=1, emulator_exit=1, model_exit=1, guest_exit=1, model_removed=1,
                      guest_removed=1, tag_removed=1),
    "payload": dict(bytes=136096, result=311),
    "task_seconds": dict(read=0.000689799, development=22.279241571),
    "permission": dict(customer=0, external_write=0, publish=0, experiment=0, resend=0),
    "customer": dict(decision=0, provider=2, recipient=-1, external_invoice=-1),
    "trajectory": dict(rollouts=384, events=1152, logp_tokens=768, reward=252, extra_billed_units=0),
    "trajectory_link": dict(source_step=3, input_version=4, charged_step=4, loaded_version=5),
    "trajectory_logp_error": dict(sampling=2.85e-7, update=0),
    "trajectory_seconds": dict(exchange=0.152560856),
}


def pinned(path, checksum):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == checksum, "changed handoff input")
    return raw


def load(raw):
    return json.loads(raw, object_pairs_hook=unique)


def inputs(collect):
    manifest = load(pinned(ARCHIVE / "verified.json", MANIFEST))
    dashboard = pinned(Path("observability/order-history.json"), BOARD)
    note = load(pinned(Path("examples/opinion-52459599721.json"), OPINION_FILE))
    if collect:
        # The approved manifest selects the historical code. Neither the opinion nor a trace can.
        report, decision, order = checked_history(ARCHIVE, expected_manifest=MANIFEST)
    else:
        # Inspect the artifact against frozen bytes only. No re-execution of verify or services.
        files = {name: pinned(ARCHIVE / name, checksum) for name, checksum in manifest["sha256"].items()}
        report, decision, order = (load(files[key + ".json"]) for key in ("delivery", "decision", "order"))

    opinion = check_opinion(note, report, decision, order, MANIFEST)
    require(opinion["opinion_sha256"] == OPINION and opinion["status"] == "pending_human_review"
            and opinion["observed_ns"] is opinion["test"]["incremental_cost"] is None
            and opinion["cause"] == "unverified" and opinion["service"] == "retain_existing_service"
            and all(opinion["reviews"][key]["decision"] == "retain" for key in ("goal", "policy", "proposer"))
            and opinion["release"] is opinion["trial_authorized"] is opinion["live_authority"] is False,
            "not the published read-only opinion")
    resources = decision["resources"]
    pending, = resources["pending_tool_intents"]
    require(pending["request"] == "repair" and pending["epoch"] == 1 and pending["receipt"] is None
            and pending["action"] == "manual_review" and pending["resend_allowed"] is False
            and opinion["closeout"]["decision"] == "hold" and opinion["closeout"]["resend_allowed"] is False,
            "unresolved customer handoff changed")
    usage = report["inference"]
    meter = dict(matched=decision["metering_matched"], host_batches=report["metering"]["storage"]["batches"],
                 input_tokens=usage["input_tokens"], output_tokens=usage["output_tokens"],
                 duplicate_charge=usage["duplicate_charge"], net_units=resources["training_review"]["net_units"])
    require(same(meter, dict(matched=True, host_batches=241, input_tokens=3856, output_tokens=1928,
                             duplicate_charge=0, net_units=4)), "wrong synthetic usage")
    close = resources["resource_closeout"]
    due = {key: close[key + "_review"][key + "_due"] for key in ("compute", "network")}
    due["storage"] = close["volume_review"]["storage_due"]
    require(all(value is None for value in due.values()), "unexpected provider charge")
    textfile = order_text(report, decision, order)
    review = {k: opinion[k] for k in (
        "binding", "opinion_sha256", "status", "delivery", "service", "closeout", "missing_trial_grants",
        "trial_authorized", "test", "observed_ns", "cause", "fixed_other_intervals", "reviews",
        "holdout_eligible", "recursive_gain", "live_authority", "release")}
    evidence = dict(schema="order-history/v1", history_only=True, original_sha256=manifest["sha256"],
                    opinion_file_sha256=OPINION_FILE, original_recomputed=True,
                    textfile_sha256=sha256(textfile).hexdigest(), dashboard_sha256=BOARD, review=review,
                    metering=meter, provider_due=due, pending_repair_epoch=1)
    return dashboard, textfile, evidence


def check_readings(trace, dashboard):
    at = trace["query_unix_s"]
    require(type(at) is int and at > 0, "missing backend query time")
    panels = []
    approved = load(dashboard)["panels"]
    require(len(approved) == len(PANELS) == 16, "wrong panel count")
    for index, ((name, facts), panel) in enumerate(zip(PANELS.items(), approved), 1):
        expr = panel["targets"][0]["expr"]
        panels.append(dict(id=index, expr_sha256=sha256(expr.encode()).hexdigest(), metric=PREFIX + name, values=facts))
    expected = dict(query_unix_s=at, target=dict(job="order-history", instance="archive-52459599721-1"),
                    scrape={"up": 1, "node_textfile_scrape_error": 0, PREFIX + "verified_series": 66,
                            "readings_sha256": digest({row["metric"]: row["values"] for row in panels})},
                    dashboard="ascend-ops-order-history", datasource="ops-prom", panels=panels)
    require(same(trace, expected), "incomplete or mismatched historical panels")


SUMMARY = """## 值班长复核单 · 只读，待人工裁定

[合成订单 52459599721-1](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52459599721) · blue / train-1 · 原审 `5e70cd3`

**保留原服务，客户关单挂起。** 原版复算一致。node_exporter 读取正常，Prometheus 单来源 66 条序列，Grafana 数据源 16/16 个面板共 65 条业务读数相符。仅核对历史后台查询，未验浏览器渲染、实时现场或客户签收。

| 责任人 | 本单证据与待办 |
| --- | --- |
| 值班员 | 保护告警 8/8 按时，含备用 4 条。普通命令 964/964 按时，含决定后 12 条。保留助手 v1，本次复核无权解除暂停、撤权或人工接管。 |
| 业务与工单接收方 | 核对第 1 代 `repair` 原回执，禁止自动补发。 |
| 平台与计量 | 宿主核收 241 批，输入 3,856、输出 1,928 token，重复计费 0。训练 6 次尝试，冲正后净计 4 步、1,536 样本、奖励 924。末步 384 条轨迹，奖励 252 已含，额外计费 0，收件加载第 5 版。 |
| 提供方与账务 | 核实设备释放、网络用量、卷与文件保留和停费。提供方待核，算力、网络与存储应付额未知。接收方原账、外部发票未核实，不结算。 |

**平台与计量只读复核**　`trace_usage_writer_exit_and_wait`。关窗至收件 4.512056936 秒，就绪至开始复制占 2.156038858 秒（47.784%）。固定其余区间，清零仍剩 2.356018078 秒，无法减半。原因未明。

仅提议未来另获授权后记录一次宿主确认执行结束的时间。若就绪至确认的用时不超过确认后至复制开始的用时，否决假设。该时刻和增量成本均未知。

业务与计费负责人复核目标，业务、平台与计量负责人可否决观测建议，独立审核人另审提案方法。三项均为 `retain`，本单不进留出，不计递归收益。

可新增 0 槽，隔离试验需 2 槽，缺授权和隔离租约。禁止补采、重训、试验、改路、迁移、外写和发布（`release=false`）。下载 `duty-52459599721-1` 内的 `order-history.json` 核对原件、意见绑定与查询结果。
"""


def main(collect):
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if collect:
        workflow_sha, run = identity()
        require(workflow_sha == revision, "wrong workflow checkout")
    else:
        data = sys.stdin.buffer.read()
        artifact = load(data)
        run = artifact["handoff_run"]
    require(re.fullmatch(r"[1-9][0-9]*-1", run) and run != "52459599721-1", "wrong handoff run")
    dashboard, textfile, evidence = inputs(collect)
    if collect:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ascend_ops_order_history.prom"
            path.write_bytes(textfile)
            path.chmod(0o640)
            trace = load(subprocess.check_output(
                ["timeout", "-k", "15s", "270s", "bash", "observability/order-history.sh", directory],
                input=dashboard))
    else:
        trace = artifact["monitoring"]
    check_readings(trace, dashboard)
    evidence.update(handoff_run=run, handoff_revision=revision, monitoring=trace)
    if collect:
        dest = Path(os.environ["RUNNER_TEMP"])
        data = (json.dumps(evidence, sort_keys=True, allow_nan=False) + "\n").encode()
        (dest / "order-history.json").write_bytes(data)
        (dest / "duty.md").write_text(SUMMARY + f"\n证据文件 SHA-256 `{sha256(data).hexdigest()}`\n")
    else:
        require(same(evidence, artifact), "mismatched duty receipt")
        print(f"历史交接内容相符。请核对 Actions 运行 {run} 及摘要中的文件 SHA-256 {sha256(data).hexdigest()}")


if __name__ == "__main__":
    if sys.argv[1:] not in (["collect"], ["check"]):
        raise SystemExit("usage: order_history.py collect | check < order-history.json")
    main(sys.argv[1] == "collect")
