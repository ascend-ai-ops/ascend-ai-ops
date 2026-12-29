"""Read-only arithmetic demand and client deadline budgets for a verified CPU order."""
from math import ceil

from alarm_review import require
from campaign import ceiling
from inference_receipt import batch_usage, clock_spans
from order_compat import PINNED
from pool_review import PERIOD
from query_work import decoder_steps


def client_target(order, report):
    """Recover shape and endpoint from this order, without loading a reference run."""
    usage, ledger = report["inference"], order["inference"]
    require(ledger["scope"] == order["dispatch"]["scope"] and ledger["scope"][-1] == report["run"],
            "unrelated engine workload")
    events = ledger["events"]
    batch, = {len(frame[5]) for frames in events for frame in frames}
    returns, = {len(frames) for frames in events}
    inputs, remainder = divmod(usage["input_tokens"], usage["commands"])
    require(not remainder and len(events) == usage["batches"] and len(events)*batch == usage["commands"]
            and usage["output_tokens"] == usage["commands"]*returns
            and all(frame[1] == usage["model"] for frames in events for frame in frames),
            "unbound engine workload shape")
    machine = order["state_audit"]["machine"]
    return dict(run=report["run"], model=usage["model"], torch=machine["torch"], boot=machine["boot"],
                batch=batch, input_tokens=inputs, output_tokens=returns, returns_per_batch=returns,
                deadline_ms=usage["synthetic_deadline_ms"], endpoint="client_last_token")


def required_rate(units, budget_ns):
    """Round up to whole units/s. No finite rate can cover an exhausted budget."""
    if budget_ns <= 0:
        return None
    return (units * 10**9 + budget_ns - 1) // budget_ns


def client_budget(order, deadline_ns):
    """Keep the two actor intervals and the five outside spans from the same request."""
    tightest = None
    for api, frames in zip(order["api"], order["inference"]["events"]):
        spans = clock_spans(api, frames)
        actor = spans.pop("first_compute") + spans.pop("next_compute")
        outside = sum(spans.values())
        elapsed = api[6] - api[2]
        require(actor == sum(f[3]-f[2] for f in frames) and actor+outside == elapsed,
                "unreconciled actor and client clocks")
        if tightest is None or outside > tightest["outside_ns"]:
            tightest = dict(batch=api[0], due_ns=api[2], received_ns=api[6], elapsed_ns=elapsed,
                            actor_ns=actor, outside_ns=outside, outside_spans_ns=spans,
                            actor_budget_ns=deadline_ns-outside)
    return tightest


def review(order, report, target):
    """Historical comparison requires an entirely on-time control."""
    usage = report["inference"]
    require(usage["on_time_commands"] == usage["commands"], "late engine comparison control")
    return metered_work(order, report, target)


def metered_work(order, report, target):
    """Count only Service.next_token's full-prefix forward calls, once per billed batch."""
    usage = report["inference"]
    machine = order["state_audit"]["machine"]
    source = machine["source"]["cpu_sequence.py"]
    require(target["run"] == report["run"] == order["order"]["run"]
            and target["boot"] == machine["boot"] and target["model"] == usage["model"]
            and target["endpoint"] == "client_last_token" and usage["scope"] == "local-ray-client"
            and target["deadline_ms"] == usage["synthetic_deadline_ms"] == PERIOD / 10**6,
            "different order, model or timing convention")
    batch, count = target["batch"], usage["batches"]
    billed = batch_usage(order, order["api"])
    require(count == len(order["api"]) == len(order["inference"]["events"]) > 0
            and batch * count == billed["commands"] == usage["commands"]
            and all(billed[k] == usage[k] == billed["commands"] * target[k]
                    for k in ("input_tokens", "output_tokens"))
            and billed["on_time"] == usage["on_time_commands"],
            "work differs from metered delivery")
    require(source == PINNED["cpu_sequence.py"]
            and (target["input_tokens"], target["output_tokens"], target["returns_per_batch"]) == (4, 2, 2),
            "unsupported decoder or return shape")
    require(all(row[2] == order["window"][0]+seq*PERIOD for seq, row in enumerate(order["api"])),
            "different offered cadence")

    steps = [dict(prefix=length, mac=terms, total_mac=sum(terms.values()))
             for length, terms in decoder_steps(incremental=False, batch=batch)]
    flops = 2 * sum(s["total_mac"] for s in steps)
    total = flops * count
    demand = dict(steps=steps, flop_per_batch=flops, order_flop=total,
                  flop_per_command=total // billed["commands"],
                  flop_per_output_token=total // billed["output_tokens"],
                  required_flop_per_s=required_rate(flops, PERIOD))
    tightest = client_budget(order, PERIOD)
    conditional = required_rate(flops, tightest["actor_budget_ns"])
    offered = dict(period_ns=PERIOD, commands_per_s=batch * 10**9 / PERIOD,
                   output_tokens_per_s=batch * target["output_tokens"] * 10**9 / PERIOD)
    return dict(run=report["run"], model=usage["model"], decoder_sha256=source,
                path="torch_full_prefix", batches=count, commands_per_batch=batch,
                deadline_ns=PERIOD, offered=offered, dense_estimate=demand, tightest_observed=tightest,
                required_flop_per_s_if_outside_unchanged=conditional,
                min_delivery_margin_ns=PERIOD-billed["max_latency_ns"])


def control_work(order, report):
    """The billed CPU workload is the sole control. Its arithmetic cannot price a candidate token."""
    target = client_target(order, report)
    work = metered_work(order, report, target)
    slow = max(order["api"], key=lambda r: r[6]-r[2])
    budget = work["tightest_observed"]["actor_budget_ns"]
    outputs = target["batch"] * target["output_tokens"]
    return dict(work, target=target, revision=report["revision"], slowest_batch=slow[0],
                scope="cpu_tool_policy", on_time_commands=report["inference"]["on_time_commands"],
                required_output_tokens_s_if_outside_unchanged=required_rate(outputs, budget),
                precision=None, measured_memory_bytes_per_output=None, measured_link_bytes_per_output=None)


# Conditional text-backbone layouts only. Versioned source boundaries in docs/engine-lab.md.
LAYOUTS = {
    "DeepSeek-R1-0528-W8A8": dict(layout="compressed_mla", layers=61, latent=512, rope=64),
    "MiniCPM-o-4_5": dict(layout="gqa", layers=36, kv_heads=8, head_dim=128),
}


def transfer_screen(layout, margin_ns):
    """One non-overlapped whole-cache transfer. Never feed these bytes to a token roof."""
    if layout["layout"] == "compressed_mla":
        elements = layout["latent"] + layout["rope"]
    elif layout["layout"] == "gqa":
        elements = 2 * layout["kv_heads"] * layout["head_dim"]
    else:
        raise ValueError("unknown cache layout")
    positions, element_bytes, gbps = 8192, 2, 100
    per_token = layout["layers"] * elements * element_bytes
    size = positions * per_token
    rates = ceiling(flops_s=None, memory_Bps=None, link_gbps=gbps, flops=None, memory_bytes=None,
                    link_bytes=size, measured=None, components_only=True)
    floor_ns = ceil(10**9 / rates["fabric"])

    def budget(ns):
        # With a single read and write, each endpoint must also move at least one logical copy.
        max_positions = max(0, ns) * gbps // (8 * per_token)
        return dict(budget_ns=ns, min_link_bps=required_rate(8*size, ns),
                    min_each_endpoint_Bps=required_rate(size, ns), max_cached_tokens=max_positions,
                    link_floor_fits=floor_ns <= ns,
                    remaining_ns=ns-floor_ns)

    return dict(assumption="one_serial_copy_no_sharing_padding_or_replicas", text_backbone=layout,
                cached_tokens=positions, bytes_per_element=element_bytes, bytes_per_position=per_token,
                kv_bytes=size, link_gbps_assumed=gbps, max_copies_per_s=rates["fabric"],
                link_floor_ns=floor_ns, standalone_example=budget(50_000_000),
                added_to_slowest_request=budget(margin_ns))
