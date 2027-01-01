"""One synthetic tenant order. Replay by default, new runs only in the public CPU workflow."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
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
    from checkpoint_route import deliver
    from inference_store import reserve, receive
    from order_checkpoint import reserve as reserve_checkpoint, review as review_checkpoint, target as checkpoint_target
    from table_runtime import perform
    from table_task import review as review_task
    from order_trajectory import authorize

    revision, run = identity()
    sources = {folder: subprocess.check_output(["git", "-C", folder, "rev-parse", "HEAD"],
                                               text=True).strip() for folder in PINS}
    require(sources == PINS, "checkout mismatch")
    memory = next(line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:"))
    site = dict(read_site(), cpus=len(os.sched_getaffinity(0)), available_ram=int(memory.split()[1])*1024,
                boot=sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest(),
                revision=revision, run=run, sources=sources)
    admission(site)
    site["trajectory_grant"] = authorize(site)
    output = Path("order.json")
    require(not output.exists(), "stale receipt")
    with reserve(site) as (staging, path, pinned):
        authorized = reserve_checkpoint(site, staging)
        raw = json.dumps(site, sort_keys=True).encode()
        Path("admission.json").write_bytes(raw)
        admission_sha256 = sha256(raw).hexdigest()
        service_env = {k: v for k, v in os.environ.items() if k not in ("OPS_TABLE_GRANT", "OPS_TABLE_SECONDS")}
        result = subprocess.run(["bash", "order.sh"],
                                env=dict(service_env, OPS_ADMISSION_SHA256=admission_sha256,
                                         OPS_RECEIVE_DIR=str(staging), OPS_CHECKPOINT_EXPORT=str(int(authorized)),
                                         OPS_STREAM="1", OPS_TOKEN_LANE="split",
                                         ORDER_OUTAGE="2", INFLIGHT="1", STOP_PATH="parallel",
                                         METER_LAYOUT="", SLOT_TRIAL="0", SLOT_SITE=""))
        # An alarm rejection may still have a complete ledger. Preserve the original failure.
        captured = staging / "writer.json"
        if not captured.exists() and result.returncode:
            captured = staging / "writer.json.pending"
        if captured.is_file():
            order = json.loads(captured.read_bytes(), object_pairs_hook=unique)
            require(not {"usage_delivery", "checkpoint_delivery", "table_task"}.intersection(order),
                    "host receipt supplied by writer")
            log, task = {}, {}
            accepted = False
            preserved = False
            phase = "usage_collection"
            try:
                order["usage_delivery"] = receive(path, pinned, site, admission_sha256, order)
                phase = "writer_removal"
                log["clocks"] = json.loads((staging/"clocks").read_bytes(), object_pairs_hook=unique)
                phase = "service_review"
                result.check_returncode()
                # The same service and billing checks gate the actual read and its later review.
                report, decision = audit_service(site, order, revision, run,
                    dict(admission=admission_sha256, order=sha256(encode(order)).hexdigest()))
                phase = "checkpoint_admission"
                item = checkpoint_target(site, order, log["clocks"], report, decision)
                phase = "isolated_route"
                deliver(staging, item, log)
            except (OSError, sqlite3.Error, KeyError, TypeError, ValueError, subprocess.SubprocessError):
                log.setdefault("failure", phase)
            else:
                # Freeze the original receipt. A failure in the new lease cannot invalidate a transfer.
                checkpoint = review_checkpoint(site, order, report, decision, log)
                if checkpoint["status"] == "received":
                    # A hard stop during image preparation must still leave a reviewable rejection.
                    with output.open("x") as target:
                        json.dump(dict(order, checkpoint_delivery=log), target, allow_nan=False)
                    preserved = True
                    try:
                        perform(staging, site, checkpoint, log, task)
                        accepted = review_task(site, checkpoint, log, task)["status"] == "accepted"
                    except (OSError, KeyError, TypeError, IndexError, ValueError, subprocess.SubprocessError):
                        task.setdefault("failure", "task_review")
            finally:
                # Preserve the order and any partial receipts, including when a send was uncertain.
                order["checkpoint_delivery"] = log
                order["table_task"] = task
                pending = staging/"complete.json" if preserved else output
                with pending.open("x") as target:
                    json.dump(order, target, allow_nan=False)
                if preserved:
                    pending.replace(output)
            require(accepted, "delivery or isolated task held, do not replay")
        result.check_returncode()
        require(output.is_file(), "missing order after storage handoff")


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


def unique(pairs):
    fields = dict(pairs)
    require(len(fields) == len(pairs), "duplicate evidence field")
    return fields


def encode(record):
    return (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()


def audit_service(site, order, revision, run, hashes):
    """Review the original writer and host receipts independently of the later transfer."""
    from inference_receipt import proposal, review as review_inference, review_lanes, review_persistence
    from inference_store import review as review_store
    from order_resources import assess

    report, evidence = audited_delivery(order, revision, run, site)
    require("inference" in order and "lanes" in order, "missing client or lane records")
    report["inference"] = review_inference(order, run)
    report["lanes"] = review_lanes(order, report)
    report["metering"] = review_persistence(order)
    report["sha256"] = hashes
    try:
        storage = review_store(site, report["sha256"]["admission"], order)
    except (KeyError, ValueError, TypeError):
        # A valid in-container read alone must never settle a new order.
        storage = dict(status="hold", reason="missing_or_mismatched_host_receipt",
                       automatic_replay=False, customer_settlement=False)
    report["metering"]["storage"] = storage
    assessment = assess(site, order, report, report["sha256"], evidence)
    dispatch = assessment["dispatch"]
    report["execution"] = dispatch["execution"]
    capacity = dispatch["capacity_review"]
    report["capacity_review"] = capacity
    delays = proposal(order, report, live=True)
    require(delays["late_commands"] == report["lanes"]["ordinary_late"]
            and (not (delays["late_commands"] or report["late"])
                 or (dispatch["next_action"] == capacity["review_first"] == "review_dispatch_delays"
                     and not capacity["placement_checks"])), "missing delay handoff")
    dispatch["delays"] = dict(delays, next_action=dispatch["next_action"])
    report["dispatch_delays"] = {k: v for k, v in dispatch["delays"].items() if k != "late_batches"}
    dispatch["metering"] = report["metering"]
    report["training_feedback"] = assessment["training_feedback"]["summary"]
    resources = assessment["resources"]
    training = resources["training_review"]
    usage = report["inference"]
    matched = (training["status"] == "matched" and training["net_units"] == report["billed_steps"]
               and not evidence["duplicate_training_charged"] and not usage["duplicate_charge"]
               and report["metering"]["committed_batches"] == usage["batches"]
               and storage["status"] == "received")
    # Frozen receipts keep their original alarm-only flag. New orders require both deadlines.
    report["lab_accepted"] = report["lab_accepted"] and report["lanes"]["ordinary_late"] == 0 and matched
    result = dict(schema="operator-decision-v2", order=report["order"], run=run, revision=revision,
                  receipt_sha256=None, lab_accepted=report["lab_accepted"],
                  protected_in_budget=report["late"] == 0, ordinary_on_time=usage["on_time_commands"],
                  commands=usage["commands"], metering_matched=matched,
                  verified_direct_step=evidence["verified_direct_step"], rollback_step=evidence["rollback_step"],
                  live_authority=False, release=False, **assessment)
    return report, result


def review_order(revision, run):
    """Derive both files from one input snapshot, without consulting a retained order."""
    from order_checkpoint import review as review_checkpoint
    from order_evolution import review as review_evolution
    from order_resources import capacity_review
    from table_task import review as review_task

    inputs = {k: Path(k + ".json").read_bytes() for k in ("order", "admission")}
    site = json.loads(inputs["admission"], object_pairs_hook=unique)
    order = json.loads(inputs["order"], object_pairs_hook=unique)
    # The independent usage collector sealed the order before this envelope existed.
    task = order.pop("table_task", {})
    log = order.pop("checkpoint_delivery", {})
    hashes = {k: sha256(v).hexdigest() for k, v in inputs.items()}
    report, result = audit_service(site, order, revision, run, hashes)
    dispatch, resources = result["dispatch"], result["resources"]
    outcome = review_checkpoint(site, order, report, result, log)
    task_outcome = review_task(site, outcome, log, task)
    result["table_task"] = report["table_task"] = task_outcome
    result["checkpoint_delivery"] = report["checkpoint_delivery"] = outcome
    result["service_accepted"] = report["service_accepted"] = report["lab_accepted"]
    if outcome["status"] != "received" or task_outcome["status"] != "accepted":
        report["lab_accepted"] = result["lab_accepted"] = False
        if dispatch["next_action"] == "retain_existing_service":
            resources["next_action"] = dispatch["next_action"] = (
                "hold_checkpoint_delivery" if outcome["status"] != "received" else "hold_table_task")
            dispatch["delays"]["next_action"] = report["dispatch_delays"]["next_action"] = dispatch["next_action"]
            resources["engine_review"] = capacity_review(resources, dispatch["execution"]["site"])
            dispatch["capacity_review"] = report["capacity_review"] = resources["engine_review"]["summary"]
    # The verified service keeps its own decision. Only the read-only follow-up is routed here.
    evolution = review_evolution(report, result)
    result["evolution"] = evolution
    dispatch["review_task"] = report["review_task"] = evolution["task"]
    receipt = encode(report)
    result["receipt_sha256"] = sha256(receipt).hexdigest()
    return report, result, {"delivery": receipt, "decision": encode(result)}


def review():
    write_review(*identity(), Path(os.environ["GITHUB_STEP_SUMMARY"]))


def write_review(revision, run, summary):
    report, result, outputs = review_order(revision, run)
    for name, data in outputs.items():
        with Path(name + ".json").open("xb") as f:
            f.write(data)
    print(json.dumps(report))
    dispatch = result["dispatch"]
    resources = result["resources"]
    training = resources["training_review"]
    status = "通过" if report["lab_accepted"] else "拒收"
    with summary.open("a") as f:
        print("## 运营商 CPU 合成订单", report["order"], report["run"], status, file=f)
        print(f"保护告警 {resources['workload']['protected_requests']} 条，最长 {report['max_alarm_ms']:.2f} ms，"
              f"超时 {report['late']}，"
              f"备用观测交付 {resources['fallback_dispatch']['delivered_requests']} 条。"
              f"人工审核后退回 {report['final_policy'][0]}。", file=f)
        usage = report["inference"]
        print(f"在线命令 {usage['commands']} 条，按时 {usage['on_time_commands']} 条，"
              f"输入 {usage['input_tokens']}，输出 {usage['output_tokens']} token。"
              f"接收端 P99 毫秒 {usage['p99_ms']}。", file=f)
        meter = report["metering"]
        store = meter["storage"]
        if store["status"] == "received":
            print(f"宿主只读收件 {store['batches']} 批，关窗至收件 {store['after_stop_ns']/1e6:.3f} ms，"
                  f"文件 SHA-256 `{store['file_sha256']}`。同一工作盘，独立设备与客户卷未核实。", file=f)
        else:
            print("宿主收件缺失或不一致，冻结普通计量结算，禁止重建或自动重送。", file=f)
        checkpoint = report["checkpoint_delivery"]
        if "usage_stages_ns" in checkpoint:
            print("原计量从关窗至宿主收件的分段时钟（ns）", checkpoint["usage_stages_ns"], file=f)
        if checkpoint["status"] == "received":
            print(f"第 4 步原件已在隔离收件端落盘。发送 {checkpoint['sent_bytes']} 字节，"
                  f"收到 {checkpoint['received_bytes']} 字节。请求至读完的应用层速率 "
                  f"{checkpoint['application_Bps']} B/s。可用带宽与客户资费未知，禁止发布。", file=f)
        else:
            print("训练成果未获交付确认，本单拒收，不自动重发。", file=f)
        table = report["table_task"]
        print(f"原业务通过 {report['service_accepted']}。隔离开发任务 {table['status']}，"
              f"加载 {table['loaded']}，命令 {table.get('command')}，Linux 客体启动 {table['boot']}，"
              f"串口结果 {table.get('result')}，Harness 核对 {table['harness_verified']}，"
              f"客体关机 {table['shutdown']}，容器退出 {table['model_exit']}/{table['guest_exit']}，"
              f"回收 {table['resources']}，阻断阶段 {table['failed_stage']}。不计训练、盲测或发布。", file=f)
        print(f"普通命令账本关闭后回读 {meter['committed_batches']} 批，"
              f"前一批提交确认前已发送 {meter['sent_before_previous_commit']} 批，"
              f"交接时仍达容量上限 {meter['capacity_overlap_batches']} 批，"
              f"最长写事务 {meter['max_transaction_ns']/1e6:.3f} ms。"
              f"关窗后提交 {meter['commits_after_stop']} 批，排空等待 {meter['drain_ns']/1e6:.3f} ms，"
              f"关窗至计量结束 {meter['after_stop_ns']/1e6:.3f} ms。", file=f)
        delays = dispatch["delays"]
        if delays["late_batches"]:
            slow = delays["slowest"]
            print(f"普通命令迟到批次按最长时段分组 {delays['dominant_late_batches']}，"
                  f"最慢批次 {slow['batch']} 用时 {slow['elapsed_ns']/1e6:.3f} ms，"
                  f"其中发送前 {slow['spans_ns']['before_send']/1e6:.3f} ms。"
                  "逐批时钟见 `dispatch.delays.late_batches`，原因未核实。", file=f)
        print("告警计算后等待确认期间完整返回的普通批次", report["lanes"]["completed_while_confirming"],
              "普通命令迟到", report["lanes"]["ordinary_late"], file=f)
        print(f"\n接替续训从第 {result['verified_direct_step']} 步开始，第 {result['rollback_step']} 步回退，"
              f"合成对账 {training['status']}，净计 {training['net_units']} 步。"
              f"租约已归还，客户关单 {result['business_closeout']['decision']}，外部账单未核实。", file=f)
        feedback = report["training_feedback"]
        bridge = feedback["trajectory"]
        print(f"\n接替者第 4 步使用 Agent Lightning {bridge['version']} 同进程轨迹，"
              f"返回 {bridge['rollouts']} 个槽位，核对 {bridge['logp_tokens']} 个采样 logp，"
              f"任务奖励 {bridge['reward']}，归属原计费事件 `{bridge['event']}`。"
              "训练与工具执行仍由 Ray-Ascend 负责，未验证完整外部训练后端。", file=f)
        for label, key in (("全部尝试", "attempted"), ("有效进度", "effective")):
            totals = feedback[key]
            print(f"\nCPU Harness {label}共 {totals['updates']} 次更新，{totals['samples']} 个样本，"
                  f"调用工具 {totals['tool_calls']} 次，任务奖励合计 {totals['reward_sum']}，"
                  f"采样至更新消耗进程 CPU {totals['update_cpu_ns']/1e6:.2f} ms。", file=f)
        print("被拒写入与恢复比较只计尝试。模型提升和递归收益均未核实。", file=f)
        execution = dispatch["execution"]
        boundary = execution["site"]
        print(f"\n宿主可见 {boundary['host_cpus']} CPU，Ray 逻辑 {boundary['ray_cpu_slots']} 槽，"
              f"容器约束后上限 {boundary['cpu_ceiling_milli']} 毫核、{boundary['memory_ceiling_bytes']} 字节。"
              f"扣除占用和保底后余量 {boundary['spare_cpu_slots']} 槽。"
              "网元路径与带宽、卷与文件系统映射、虚机和加速设备归属未核实。", file=f)
        print(f"\n第 {dispatch['epoch']} 代在线决定 `{execution['action']}` 已由原 actor "
              f"{execution['actor']} 执行。生效后新到批次 {execution['batches']}，"
              f"按时 {execution['on_time']}/{execution['commands']} 条。"
              f"决定 SHA-256 `{execution['decision_sha256']}`。", file=f)
        print(f"\n下一步 `{dispatch['next_action']}`，保留原服务。逻辑 CPU 空闲 {dispatch['free']}，"
              f"保底 {dispatch['protected_cpu_slots']}，可评审 {dispatch['reviewable_slots']}，"
              f"专项 {result['engine_trial']}，分配 {dispatch['trial_slots']} 槽。"
              f"候选 {report['placement_candidates']}，部署 {dispatch['applied']}，禁止发布。", file=f)
        print(f"\n专项缺少 `{', '.join(result['missing'])}`。历史演练未在本单核实。", file=f)
        task = dispatch["review_task"]
        local = result["evolution"]["local"]
        print(f"\n本单只读复核 `{task['action']}`，范围 `{task['scope']}`。"
              f"否决项 `{', '.join(task['veto']) or '无'}`。执行策略 `{task['policy']}`，"
              f"提案方法 `{task['proposer']}`。未开展独立留出，无递归收益证据。", file=f)
        if "starts" in local:
            pairs = [(s["batch"], s["commit_batch"]) for s in local["starts"]]
            print(f"迟到批次与重叠写入批次 {pairs}，主要等待前批回执的批次 "
                  f"{local['waiting_for_previous']}。仅复核时钟，不推断原因。", file=f)
        elif "stages_ns" in local:
            spans = local["stages_ns"]
            print(f"原计量交付最长区间 `{max(spans, key=spans.get)}` 为 {max(spans.values())/1e6:.6f} ms，"
                  f"宿主读取核对 {spans['host_read']/1e6:.6f} ms。"
                  "尚无这段交付时间的独立时限，目标调整须另行人审。", file=f)
        capacity = report["capacity_review"]
        print(f"\nCPU 工具策略按到达节奏估算需 {capacity['required_flop_per_s']:,} FLOP/s，"
              f"最紧 actor 预算 {capacity['actor_budget_ns']/1e6:.6f} ms，"
              f"最少交付余量 {capacity['min_delivery_margin_ns']/1e6:.6f} ms。"
              f"容量筛选结果 `{capacity['review_first']}`。四个候选组合均无同条件实测，禁止据此迁移。", file=f)
        for model, screen in resources["engine_review"]["conditional_kv"].items():
            check = local.get("placement_checks", {}).get(model, "deferred")
            print(f"- {model} 假设整份 8K 文本缓存额外串行传输一次，"
                  f"按 {screen['link_gbps_assumed']} Gbit/s 至少需 {screen['link_floor_ns']/1e6:.3f} ms。"
                  f"只读评审 `{check}`。", file=f)
        print(f"\n提交 `{report['revision']}`，启动摘要 `{resources['source']['boot']}`。\n", file=f)
        for name, digest in report["sha256"].items():
            print(f"- {name}.json SHA-256 `{digest}`", file=f)
        for name, data in outputs.items():
            print(f"- {name}.json SHA-256 `{sha256(data).hexdigest()}`", file=f)
    require(report["lab_accepted"], "service, checkpoint delivery or table task failure")


def verify(revision, run):
    """The caller supplies the expected run and revision independently of the four files."""
    report, _, outputs = review_order(revision, run)
    for name, expected in outputs.items():
        require(Path(name + ".json").read_bytes() == expected, name + " differs from recomputation")
    print(json.dumps(dict(run=run, revision=revision, recomputed=True, lab_accepted=report["lab_accepted"],
                          review_task=report["review_task"], live_authority=False,
                          sha256={k: sha256(v).hexdigest() for k, v in outputs.items()})))
    require(report["lab_accepted"], "recomputed rejection: service, checkpoint delivery or table task failure")


# Manifest SHA-256 -> trusted verifier commit, run-attempt and trajectory contract.
# A supplied path or JSON revision must never select executable code.
APPROVED_HISTORY = {
    "903e8092dd929ceb836e99bd95c16773475403fecbaca9dde9108f34c105c38b":
        ("096d10da2263dcd0a1421fbc9cf700fb949737b4", "52450972517-1", False),
    "a63633d8b58b5b346e6978e1ea1de7cf99a6fea484ab79b602938c57f3ceb275":
        ("5e70cd33b2d4b4c12707dd80a0b1fa78ab6d7816", "52459599721-1", True),
}


def history_files(folder, *, expected_manifest=None):
    """Read the four approved files once. No historical code runs at this boundary."""
    raw = (folder / "verified.json").read_bytes()
    checksum = sha256(raw).hexdigest()
    require(expected_manifest is None or expected_manifest == checksum, "opinion for another manifest")
    approved = APPROVED_HISTORY.get(checksum)
    require(approved is not None, "unapproved operator receipt manifest")
    revision, run, _ = approved
    files, hashes = _receipt_bytes(folder, raw, revision, run)
    return approved, files, hashes


def _receipt_bytes(folder, raw, revision, run):
    """Read records after the caller has independently pinned the manifest."""
    manifest = json.loads(raw, object_pairs_hook=unique)
    require((manifest["revision"], manifest["run"]) == (revision, run), "wrong historical release")
    files = {name: (folder / (name + ".json")).read_bytes()
             for name in ("admission", "order", "delivery", "decision")}
    hashes = {name: sha256(data).hexdigest() for name, data in files.items()}
    require({k+".json": v for k, v in hashes.items()} == manifest["sha256"], "mixed or changed order")
    return files, hashes


def review_legacy_scope(examples, review):
    """Data-only reference. It cannot select executable code via APPROVED_HISTORY."""
    from order_evolution import review_transfer

    folder = examples / "order-52438731757"
    raw = (folder / "verified.json").read_bytes()
    pin = "53f6d1b6d0a37c946d111afb8786a297b40e76b97584174ec0b0872e164d1928"
    require(sha256(raw).hexdigest() == pin, "unapproved compatibility manifest")
    revision, run = "b3fd3dac42a6735e330de042ee38b69e8f3e3f81", "52438731757-1"
    files, hashes = _receipt_bytes(folder, raw, revision, run)
    site, order, report, decision = (json.loads(files[k], object_pairs_hook=unique)
                                     for k in ("admission", "order", "delivery", "decision"))
    require((report["run"], report["revision"]) == (run, revision), "wrong compatibility receipt")
    return review_transfer(review, pin, site, order, report, decision, hashes)


def rsi_review():
    """Keep order diagnostics, engine vetoes and dispatch scores in separate evidence scopes."""
    from dispatch_handoff import review as review_dispatch
    from engine_holdout import review_archive
    from order_evolution import priority_case, priority_review

    examples = Path(__file__).resolve().parent / "examples"
    cases = []
    for number in ("52450972517", "52459599721"):
        run = number + "-1"
        pin, = (key for key, approved in APPROVED_HISTORY.items() if approved[1] == run)
        (revision, _, _), files, hashes = history_files(examples / ("order-" + number), expected_manifest=pin)
        site, order, report, decision = (json.loads(files[k], object_pairs_hook=unique)
                                         for k in ("admission", "order", "delivery", "decision"))
        identity = decision["evolution"]["frozen"]["identity"]
        require(run == site["run"] == order["order"]["run"] == report["run"] == decision["run"] == identity["run"]
                and revision == site["revision"] == order["commit"] == report["revision"]
                and revision == decision["revision"] == identity["revision"]
                and site["boot"] == identity["boot"] == order["state_audit"]["machine"]["boot"]
                and identity["inputs"] == report["sha256"] == {k: hashes[k] for k in ("admission", "order")}
                and decision["receipt_sha256"] == hashes["delivery"], "unrelated review feedback")
        cases.append(priority_case(site, order, report, decision, pin))
    review = priority_review(cases)
    legacy = review_legacy_scope(examples, review)
    review["method_review"]["experience"]["compatibility"] = legacy
    review["method_review"]["excluded_seen_runs"].append(legacy["run"])
    review["engine_holdout"] = review_archive(examples)
    target, = (case["binding"] for case in cases if case["binding"]["run"] == "52459599721-1")
    review["dispatch_handoff"] = review_dispatch(review["engine_holdout"], target)
    print(json.dumps(review, ensure_ascii=False, allow_nan=False, indent=2))


def engine_capacity():
    """Use the accepted CPU decision as data only. Never run a historical reviewer or probe a host."""
    from order_capacity import screen

    folder = Path(__file__).resolve().parent / "examples" / "order-52459599721"
    (revision, run, _), files, hashes = history_files(folder)
    order, receipt, decision = (json.loads(files[k], object_pairs_hook=unique)
                                for k in ("order", "delivery", "decision"))
    dispatch = decision["dispatch"]
    source = decision["resources"]["source"]
    summary = decision["resources"]["engine_review"]["summary"]
    require(run == "52459599721-1" == order["order"]["run"] == decision["run"] == receipt["run"]
            and run == source["run"] == summary["run"]
            and revision == order["commit"] == source["revision"] == decision["revision"] == receipt["revision"]
            and source["sha256"] == receipt["sha256"] == {k: hashes[k] for k in ("admission", "order")}
            and source["boot"] == order["state_audit"]["machine"]["boot"] == dispatch["execution"]["site"]["boot"]
            and decision["receipt_sha256"] == hashes["delivery"] and summary["order_sha256"] == hashes["order"]
            and summary == dispatch["capacity_review"] == receipt["capacity_review"]
            and dispatch["review_task"] == receipt["review_task"], "unrelated capacity review")
    evidence = dict(run=run, revision=revision, files_sha256=hashes)
    result = screen(order, receipt, decision)
    print(json.dumps(dict(evidence=evidence, **result), ensure_ascii=False, allow_nan=False, indent=2))


def checkpoint_path():
    """Join the independently accepted handoff to its order, without replaying the verifier."""
    from order_path import review

    examples = Path(__file__).resolve().parent / "examples"
    folder = examples / "handoff-52468640903"
    raw = (folder / "verified.json").read_bytes()
    pin = "339789466d2ec67b6f4c28e6c60c2a5233eb8b365eb049484a7a6a7e79d89b0d"
    require(sha256(raw).hexdigest() == pin, "unapproved duty manifest")
    manifest = json.loads(raw, object_pairs_hook=unique)
    name = "order-history.json"
    raw = (folder / name).read_bytes()
    checksum = sha256(raw).hexdigest()
    require(checksum == manifest["sha256"][name] and len(raw) == manifest["bytes"][name],
            "changed duty receipt")
    handoff = json.loads(raw, object_pairs_hook=unique)
    expected = manifest["order"]
    approved, files, hashes = history_files(examples / "order-52459599721",
                                            expected_manifest=expected["manifest_sha256"])
    binding = handoff["review"]["binding"]
    require((handoff["handoff_run"], handoff["handoff_revision"]) == (manifest["run"], manifest["revision"])
            and (expected["revision"], expected["run"], True) == approved
            and all(binding[k] == v for k, v in expected.items())
            and handoff["original_sha256"] == {k + ".json": v for k, v in hashes.items()}
            and handoff["history_only"] is handoff["original_recomputed"] is True, "unrelated duty receipt")
    records = {k: json.loads(data, object_pairs_hook=unique) for k, data in files.items()}
    source = dict(order=expected, files_sha256=hashes, handoff_run=manifest["run"],
                  handoff_revision=manifest["revision"], handoff_sha256=checksum, handoff_manifest_sha256=pin)
    result = review(handoff=handoff, **records)
    print(json.dumps(dict(**result, evidence=source), ensure_ascii=False, allow_nan=False, indent=2))


def checked_history(folder, *, expected_manifest=None):
    """Verify the exact approved bytes with their original reviewer, never today's scoring rules."""
    from tempfile import TemporaryDirectory

    approved, files, hashes = history_files(folder, expected_manifest=expected_manifest)
    revision, run, has_trajectory = approved

    # Keep the verifier and its recipe together. Only the four checked files enter its working directory.
    with TemporaryDirectory() as tmp:
        code = Path(tmp).resolve()
        inputs = code / "inputs"
        inputs.mkdir()
        for name, data in files.items():
            (inputs / (name + ".json")).write_bytes(data)
        archive = subprocess.check_output(
            ["git", "--no-replace-objects", "archive", revision, "--", "*.py", "table_guest.Dockerfile"],
            cwd=Path(__file__).resolve().parent, env=dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL=""))
        subprocess.run(["tar", "-x", "-C", str(code)], input=archive, check=True)
        receipt = subprocess.check_output(
            [sys.executable, "-E", "-s", "-B", str(code / "operator_entry.py"), "verify", revision, run],
            cwd=inputs)
    proof = json.loads(receipt, object_pairs_hook=unique)
    report, decision = (json.loads(files[k], object_pairs_hook=unique) for k in ("delivery", "decision"))
    require(proof["recomputed"] is True and proof["lab_accepted"] is report["lab_accepted"]
            is decision["lab_accepted"] is True and proof["live_authority"] is decision["live_authority"] is False
            and proof["run"] == report["run"] == decision["run"] == run
            and proof["revision"] == report["revision"] == decision["revision"] == revision
            and proof["sha256"] == {k: hashes[k] for k in ("delivery", "decision")}
            and decision["receipt_sha256"] == hashes["delivery"]
            and proof["review_task"] == report["review_task"] == decision["dispatch"]["review_task"],
            "unverified historical delivery")
    order = json.loads(files["order"], object_pairs_hook=unique)
    require(all(("trajectory" in item) == has_trajectory for item in (
        report["training_feedback"], decision["training_feedback"]["summary"],
        order["training_feedback"][-1]["feedback"])), "wrong historical trajectory coverage")
    return report, decision, order


def opinion(source):
    """Read one advisory question. Only the approved archive selects the verifier."""
    from order_evolution import check_opinion

    try:
        note = json.load(sys.stdin, object_pairs_hook=unique)
        checksum = note["binding"]["manifest_sha256"]
        require(type(checksum) is str, "missing opinion manifest")
        report, decision, order = checked_history(Path(source), expected_manifest=checksum)
        result = check_opinion(note, report, decision, order, checksum)
    except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"opinion rejected: {error}") from error
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


def snapshot(source, directory):
    """One reserved node_exporter textfile. Withdraw it even if reading the next bundle fails."""
    from tempfile import TemporaryDirectory

    require(directory and Path(directory).is_dir(), "supply an existing local textfile directory")
    target = Path(directory) / "ascend_ops_order_history.prom"
    target.unlink(missing_ok=True)
    report, decision, order = checked_history(Path(source))
    from handoff_metrics import order_text
    data = order_text(report, decision, order)
    with TemporaryDirectory(dir=target.parent) as staging:
        pending = Path(staging) / "snapshot.tmp"
        with pending.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fchmod(stream.fileno(), 0o640)
            os.fsync(stream.fileno())
        os.replace(pending, target)
    print(json.dumps(dict(history_only=True, run=report["run"], revision=report["revision"],
                          action=report["review_task"]["action"], live_authority=decision["live_authority"])))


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
                **assess(site, order, report, hashes, evidence, include_history=True,
                         closeout_evidence=closeout_evidence))


def retained(run="52215406551"):
    print(json.dumps(verified(run), indent=2))


def closeout():
    """Read independently checked records from stdin. Never update the archived decision."""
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
                    sender_ack_history=consistency["sender"]["decision"] if consistency else "defer",
                    external_invoice_basis=consistency["external_invoice_basis"]["decision"] if consistency else "defer",
                    work_order_status=consistency["work_order"]["status"] if consistency else "defer",
                    work_order_action=consistency["work_order"]["next_action"] if consistency else "defer",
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
    if len(sys.argv) == 4 and sys.argv[1] == "verify":
        sys.exit(verify(*sys.argv[2:]))
    if len(sys.argv) == 4 and sys.argv[1] == "snapshot":
        sys.exit(snapshot(*sys.argv[2:]))
    if len(sys.argv) == 3 and sys.argv[1] == "opinion":
        sys.exit(opinion(sys.argv[2]))
    if sys.argv[1:] == ["rsi-review"]:
        try:
            sys.exit(rsi_review())
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise SystemExit("复核拒收，订单或留出实验的原件、时钟或审核绑定不一致。") from error
    if sys.argv[1:] == ["engine-capacity"]:
        try:
            sys.exit(engine_capacity())
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise SystemExit("容量评审拒收，缺少同单原件或四格依据不一致。") from error
    if sys.argv[1:] == ["checkpoint-path"]:
        try:
            sys.exit(checkpoint_path())
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise SystemExit("检查点路径拒收，缺少同单原件或交接证据不一致。") from error
    if sys.argv[1:] not in ([], ["run"], ["review"], ["serial"], ["first"], ["legacy"], ["decision"], ["closeout"]):
        raise SystemExit("usage: operator_entry.py [run|review|verify SHA RUN-ATTEMPT|snapshot ARCHIVE TEXTFILE_DIR"
                         "|opinion ARCHIVE < OPINION.json|rsi-review|engine-capacity|checkpoint-path"
                         "|serial|first|legacy|decision|closeout]")
    commands = {"run": collect, "review": review, "legacy": replay, "decision": decision, "closeout": closeout,
                "serial": lambda: retained("52092437509"),
                "first": lambda: retained("52090489318"), "replay": retained}
    commands[sys.argv[1] if len(sys.argv)>1 else "replay"]()
