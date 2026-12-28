"""Read-only arithmetic demand and client deadline budgets for a verified CPU order."""
from alarm_review import require
from inference_receipt import batch_usage, clock_spans
from order_compat import PINNED
from pool_review import PERIOD
from query_work import decoder_steps


def required_rate(flops, budget_ns):
    """Round up to whole FLOP/s. No finite rate can cover an exhausted budget."""
    if budget_ns <= 0:
        return None
    return (flops * 10**9 + budget_ns - 1) // budget_ns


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
            and billed["on_time"] == usage["on_time_commands"] == billed["commands"],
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
