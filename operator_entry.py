"""One synthetic tenant order. Replay by default, new runs only in the public CPU workflow."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from alarm_review import require
from inflight_review import audit
from site_probe import read_site

PINS = {"ray-source": "b03b26af4bcfdb02ccf431b1e0574b4e1805fc9a",
        "serving-source": "fa951f87b014aa2045694051c9488ce3c5fba8e6"}
LAB = "ascend-ai-ops/ascend-ai-ops"
GIB = 1024**3


def identity():
    env = os.environ
    require(env.get("GITHUB_REPOSITORY") == LAB and env.get("GITHUB_REF") == "refs/heads/codex/platform"
            and env.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
            and env.get("RUNNER_ENVIRONMENT") == "github-hosted", "public lab only")
    return env["GITHUB_SHA"], env["GITHUB_RUN_ID"] + "-" + env["GITHUB_RUN_ATTEMPT"]


def admission(site):
    require(site["mapping"] == "unverified" and site["mode"] == "hold" and site["write_allowed"] is False,
            "external operations forbidden")
    require(site["cpus"] >= 2 and site["available_ram"] >= 7*GIB
            and site["available_bytes"] >= 8*GIB and site["available_inodes"] >= 50000
            and site["interfaces"].get("up", 0) > 0, "insufficient isolated lab capacity")


def collect():
    revision, run = identity()
    sources = {folder: subprocess.check_output(["git", "-C", folder, "rev-parse", "HEAD"],
                                               text=True).strip() for folder in PINS}
    require(sources == PINS, "checkout mismatch")
    memory = next(line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:"))
    site = dict(read_site(), cpus=len(os.sched_getaffinity(0)), available_ram=int(memory.split()[1])*1024,
                boot=sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest(),
                revision=revision, run=run, sources=sources)
    Path("admission.json").write_text(json.dumps(site, sort_keys=True))
    admission(site)
    require(not Path("order.json").exists(), "stale receipt")
    subprocess.run(["bash", "order.sh"], check=True,
                   env=dict(os.environ, OPS_STREAM="1", OPS_TOKEN_LANE="split", ORDER_OUTAGE="2", INFLIGHT="1", STOP_PATH="parallel",
                            METER_LAYOUT="", SLOT_TRIAL="0", SLOT_SITE=""))


def audited_delivery(order, revision, run, site=None):
    """Keep the independent per-phase clocks alongside the pinned delivery summary."""
    if site is not None:
        admission(site)
        require(site["revision"] == revision and site["run"] == run and site["sources"] == PINS
                and site["boot"] == order["state_audit"]["machine"]["boot"], "site/order mismatch")
    r = audit(order, revision, run, "parallel")
    require(r["billing"] == ["pending", "pending", "matched", "matched"]
            and r["training_units"] == 4 and r["projected_once"] and r["deployment_candidates"] == 1
            and r["applied"] == 0 and r["release"] is False, "unsettled order")
    report = dict(evidence="github-cpu" if site else "archive-only", run=run, revision=revision,
                  site_bound=site is not None, order=r["order"], max_alarm_ms=max(r["alarm_ns"])/1e6,
                  late=r["late"], billed_steps=r["training_units"], synthetic_bill=r["billing"][-1],
                  policy_path=[e["name"] for e in order["order"]["events"]],
                  final_policy=order["order"]["events"][-1]["snapshot"], api_p95_ms=r["api_p95_ns"]/1e6,
                  placement_candidates=r["deployment_candidates"], applied=r["applied"],
                  release=False, lab_accepted=site is not None and r["late"] == 0)
    return report, r


def delivery(order, revision, run, site=None):
    return audited_delivery(order, revision, run, site)[0]


def review():
    revision, run = identity()
    inputs = {k: Path(k + ".json").read_bytes() for k in ("order", "admission")}
    order = json.loads(inputs["order"])
    report = delivery(order, revision, run, json.loads(inputs["admission"]))
    from inference_receipt import review as review_inference, review_lanes
    report["inference"] = review_inference(order, run)
    report["lanes"] = review_lanes(order, report)
    report["sha256"] = {k: sha256(v).hexdigest() for k, v in inputs.items()}
    Path("delivery.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
        print("## 运营商 CPU 合成订单", report["order"], file=f)
        print(f"现场绑定通过。保护告警最长 {report['max_alarm_ms']:.2f} ms，超时 {report['late']}。"
              f"模拟对账 {report['synthetic_bill']}，计费 {report['billed_steps']} 步。"
              "人工审核后退回 v1。一个候选，未部署。", file=f)
        usage = report["inference"]
        print(f"在线命令 {usage['commands']} 条，按时 {usage['on_time_commands']} 条，"
              f"输入 {usage['input_tokens']}，输出 {usage['output_tokens']} token。"
              f"接收端 P99 毫秒 {usage['p99_ms']}。", file=f)
        print("告警计算后等待确认期间完整返回的普通批次", report["lanes"]["completed_while_confirming"],
              "普通命令迟到", report["lanes"]["ordinary_late"], "不自动发布。", file=f)
    require(report["lab_accepted"], "protection deadline missed")


def verified(run, *, closeout_evidence=None):
    """Use the exact independent receipt, never treat local replay as fresh site authority."""
    from order_resources import assess

    pins = {
        "52215406551": "9019349cb84b9e74b621578513c84d3837163813198ef0dc654179aeb925c4ff",
        "52090489318": "b859b967b399cf7d226f1d01b970380334bf636ea2f35057f14f1f9f1bf95b3e",
        "52092437509": "38f82ed050a6934b6da7ace35ab59267e37f167c4e0f9c6c20d2e61377e81dd3",
    }
    folder = Path(__file__).with_name("examples") / ("order-"+run)
    receipt = (folder / "delivery.json").read_bytes()
    require(sha256(receipt).hexdigest() == pins[run],
            "unrecognized receipt")
    expected = json.loads(receipt)
    inputs = {name: (folder / (name+".json")).read_bytes() for name in ("order", "admission")}
    hashes = expected.pop("sha256")
    require(hashes == {k: sha256(v).hexdigest() for k,v in inputs.items()},
            "order/admission changed")
    order = json.loads(inputs["order"])
    site = json.loads(inputs["admission"])
    require(expected["run"] == run+"-1", "wrong attempt")
    report, evidence = audited_delivery(order, expected["revision"], expected["run"], site)
    analysis = None
    if "inference" in expected:
        from inference_receipt import review as review_inference, proposal, review_lanes, recovery_window
        report["inference"] = review_inference(order, report["run"])
        analysis = proposal(order, report)
        if "lanes" in expected:
            report["lanes"] = review_lanes(order, report)
            analysis["recovery"] = recovery_window(order, report)
    require(report == expected and report["lab_accepted"], "receipt differs from independent review")
    machine = order["state_audit"]["machine"]
    return dict(replayed=True, original_delivery=report, live_authority=False, analysis=analysis,
                receipt_sha256=pins[run], cpu=machine["cpu"], boot=machine["boot"],
                **assess(site, order, report, hashes, evidence, closeout_evidence=closeout_evidence))


def retained(run="52215406551"):
    print(json.dumps(verified(run), indent=2))


def closeout():
    """Read independently checked records from stdin. Never update the archived decision."""
    def unique(pairs):
        fields = dict(pairs)
        require(len(fields) == len(pairs), "duplicate evidence field")
        return fields

    try:
        packet = json.load(sys.stdin, object_pairs_hook=unique)
        require(type(packet) is dict, "expected closeout evidence")
        item = verified("52215406551", closeout_evidence=packet)
        result = item["resources"]["resource_closeout"].get("consistency")
        require(result is not None, "closeout unavailable")
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(dict(receipt_sha256=item["receipt_sha256"], live_authority=item["live_authority"],
                          **result), indent=2))


def decision():
    """Separate operational acceptance from causal attribution, promotion and RSI claims."""
    baseline, candidate = map(verified, ("52092437509", "52215406551"))
    def outcome(item):
        report = item["original_delivery"]
        usage = report["inference"]
        plan, = item["resources"]["placement"]["candidates"]
        training = item["resources"]["training_review"]
        service = item["resources"]["training_service"]
        settlement = item["resources"].get("endpoint_settlement")
        routes = item["resources"].get("checkpoint_routes")
        retry = item["resources"].get("checkpoint_retry_budget")
        takeover = item["resources"].get("checkpoint_budget_recovery")
        replacement = item["resources"].get("checkpoint_replacement")
        exhaustion = item["resources"].get("checkpoint_candidate_exhaustion")
        version = item["resources"].get("checkpoint_object_version")
        relay = item["resources"].get("training_relay")
        standby = item["resources"].get("shared_pool_standby")
        dispatch = item["resources"].get("takeover_dispatch")
        contention = item["resources"].get("receipt_contention")
        metering = item["resources"].get("same_file_metering")
        meter_takeover = item["resources"].get("meter_takeover")
        rewind = item["resources"].get("meter_rewind")
        closed = item["resources"].get("closed_order")
        restart = item["resources"].get("receipt_restart")
        remote = item["resources"].get("remote_post")
        returned = item["resources"].get("returned_slot")
        reentry = item["resources"].get("slot_reentry")
        reclaim = item["resources"].get("slot_reclaim")
        publication = item["resources"].get("checkpoint_publication")
        controller = item["resources"].get("publication_restart")
        volume = item["resources"].get("meter_volume")
        fork = item["resources"].get("meter_fork")
        path = item["resources"].get("meter_path")
        meter_delivery = item["resources"].get("meter_delivery")
        meter_identity = item["resources"].get("meter_file_identity")
        recipient = item["resources"].get("recipient_authority")
        consistency = item["resources"]["resource_closeout"].get("consistency")
        matched = (training["status"] == "matched" and training["net_units"] == report["billed_steps"]
                   and not usage["duplicate_charge"])
        passed = (report["lab_accepted"] and report["late"] == 0 and matched
                  and usage["on_time_commands"] == usage["commands"])
        return dict(run=report["run"], receipt_sha256=item["receipt_sha256"], cpu=item["cpu"],
                    protected_in_budget=report["late"] == 0, alarm_max_ms=report["max_alarm_ms"],
                    fallback_requests=item["resources"]["fallback_dispatch"]["delivered_requests"],
                    training_window_delivery=service["status"],
                    commands_completed_in_training=service["complete_commands"],
                    ordinary_on_time=usage["on_time_commands"], commands=usage["commands"],
                    metering_matched=matched, all_lab_deadlines_met=passed,
                    resource_closeout=item["resources"]["resource_closeout"]["status"],
                    device_release=item["resources"]["resource_closeout"]["device_review"]["decision"],
                    network_charges=item["resources"]["resource_closeout"]["network_review"]["decision"],
                    volume_charges=item["resources"]["resource_closeout"]["volume_review"]["decision"],
                    compute_charges=item["resources"]["resource_closeout"]["compute_review"]["decision"],
                    business_closeout=consistency["decision"] if consistency else "defer",
                    checkpoint_retention=item["resources"].get("checkpoint_retention", {}).get("decision", "defer"),
                    checkpoint_route=routes["order"]["decision"] if routes else "defer",
                    checkpoint_retry=retry["order"]["decision"] if retry else "defer",
                    checkpoint_takeover=takeover["order"]["decision"] if takeover else "defer",
                    checkpoint_replacement=replacement["order"]["decision"] if replacement else "defer",
                    checkpoint_manual_review=exhaustion["order"]["decision"] if exhaustion else "defer",
                    checkpoint_object_version=version["order"]["decision"] if version else "defer",
                    training_relay=relay["order"]["decision"] if relay else "defer",
                    shared_pool_standby=standby["order"]["decision"] if standby else "defer",
                    takeover_dispatch=dispatch["order"]["decision"] if dispatch else "defer",
                    receipt_contention=contention["order"]["decision"] if contention else "defer",
                    same_file_metering=metering["order"]["decision"] if metering else "defer",
                    meter_takeover=meter_takeover["order"]["decision"] if meter_takeover else "defer",
                    meter_rewind=rewind["order"]["decision"] if rewind else "defer",
                    closed_order=closed["order"]["decision"] if closed else "defer",
                    receipt_restart=restart["order"]["decision"] if restart else "defer",
                    remote_post=remote["order"]["decision"] if remote else "defer",
                    returned_slot=returned["order"]["decision"] if returned else "defer",
                    slot_reentry=reentry["order"]["decision"] if reentry else "defer",
                    slot_reclaim=reclaim["order"]["decision"] if reclaim else "defer",
                    checkpoint_publication=publication["order"]["decision"] if publication else "defer",
                    publication_restart=controller["order"]["decision"] if controller else "defer",
                    meter_volume=volume["order"]["decision"] if volume else "defer",
                    meter_fork=fork["order"]["decision"] if fork else "defer",
                    meter_path=path["order"]["decision"] if path else "defer",
                    meter_delivery=meter_delivery["order"]["decision"] if meter_delivery else "defer",
                    meter_file_identity=meter_identity["order"]["decision"] if meter_identity else "defer",
                    recipient_authority=recipient["order"]["decision"] if recipient else "defer",
                    all_tool_requests_confirmed=item["resources"]["tool_review"]["all_confirmed"],
                    deployment=plan["dependencies"]["deployment"], plan_sha256=plan["plan_sha256"],
                    engine_recommendation=item["resources"].get("engine_comparison", {}).get("recommendation", "defer"),
                    cutover=item["resources"].get("cutover", {}).get("decision", "defer"),
                    existing_endpoint=item["resources"].get("existing_endpoint", {}).get("decision", "defer"),
                    external_invoice=settlement["order"]["external_invoice"] if settlement else "defer",
                    next_action=item["resources"]["next_action"])
    a, b = (item["original_delivery"]["inference"] for item in (baseline, candidate))
    checks = dict(model=a["model"] == b["model"],
                  demand=all(a[k] == b[k] for k in ("commands","input_tokens","output_tokens","synthetic_deadline_ms")),
                  cpu=baseline["cpu"] == candidate["cpu"],
                  boot=baseline["boot"] == candidate["boot"])
    gaps = [key+"_differs" for key, ok in checks.items() if not ok]
    old, new = map(outcome, (baseline,candidate))
    if all("checkpoint_retention" in item["resources"] for item in (baseline, candidate)):
        from checkpoint_retention import compare_runs
        candidate["resources"]["checkpoint_retention"]["serial_comparison"] = compare_runs(
            baseline["resources"], candidate["resources"])
    prior, current = (item["resources"]["resource_closeout"]["device_review"] for item in (baseline, candidate))
    other, target = prior["target"], current["target"]
    require(other["run"] != target["run"] and prior["return_sha256"] != current["return_sha256"],
            "independent returns share an identity")
    current["serial_comparison"] = dict(
        other_run=other["run"], other_owner=other["owner"], other_return_sha256=prior["return_sha256"],
        same_contract=other["order"] == target["order"],
        same_event_label=other["event"] == target["event"], same_epoch=other["epoch"] == target["epoch"],
        same_checkpoint=other["checkpoint_sha256"] == target["checkpoint_sha256"],
        different_fields=[k for k in target if target[k] != other[k]], reuse="reject_foreign_return")
    recovery = candidate["analysis"]["recovery"]
    print(json.dumps(dict(baseline=old, candidate=new, matched_conditions=checks,
                          full_batches_during_recovery=recovery["complete_batches"],
                          concurrent_delivery_demonstrated=new["all_lab_deadlines_met"] and recovery["observed"],
                          evidence_gaps=gaps+["uncontrolled_event_timing", "no_independent_holdout"],
                          speedup_attributable=False, improved_proposer_established=False,
                          resources=candidate["resources"], engine_trial=candidate["engine_trial"],
                          missing=candidate["missing"],
                          live_authority=False, release=False), indent=2))


def replay():
    from reentry_evidence import load, PIN, REV, RUN
    from cut_review import fingerprint
    records = load()
    require(fingerprint(records) == PIN, "archive changed")
    print(json.dumps({k: delivery(v, REV, RUN+"-1") for k,v in records.items()}, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["run"], ["review"], ["serial"], ["first"], ["legacy"], ["decision"], ["closeout"]):
        raise SystemExit("usage: operator_entry.py [run|review|serial|first|legacy|decision|closeout]")
    commands = {"run": collect, "review": review, "legacy": replay, "decision": decision, "closeout": closeout,
                "serial": lambda: retained("52092437509"),
                "first": lambda: retained("52090489318"), "replay": retained}
    commands[sys.argv[1] if len(sys.argv)>1 else "replay"]()
