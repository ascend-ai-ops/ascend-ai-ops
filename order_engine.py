"""Compare one metered order with the pinned, independently checked CPU engine paths."""
from collections import Counter
from hashlib import sha256

from alarm_review import require
from engine_archive import PATH_RUN
from engine_path import CELLS, MODELS
from engine_review import compare
from slot_archive import archived


def reference():
    """Use only the original path archive. Never pool switch traffic into fixed cells."""
    fixed, a, b, audit = archived(*PATH_RUN, review=compare)
    versions = a["catalogs"][0]["versions"]
    require(all(entry["versions"] == versions for sample in (a, b) for entry in sample["catalogs"]),
            "different engine manifests across workers")
    # Call zero in each fixed-path window has the same unrotated prompt order.
    # The receipt is one digest for both output tokens, timed at the worker.
    cells = {}
    for path in CELLS:
        first = {s["sample"]: [r["calls"][0] for block in s["rows"] for r in block["trials"]
                               if r["path"] == path] for s in (a, b)}
        outputs = {c[9] for calls in first.values() for c in calls}
        require(all(first.values()) and len(outputs) == 1, "incomplete fixed-path output evidence")
        model, backend = path.split("-")
        misses = {sample: {shape: row["ordinary"] for shape, row in table[path].items()}
                  for sample, table in audit["sites"].items()}
        cells[path] = dict(model=model, backend=backend, output_sha256=outputs.pop(),
                           sampled_windows={k: len(v) for k, v in first.items()},
                           ordinary_late_batches=misses,
                           disposition="control" if backend == "torch" else audit["decisions"][path]["status"])
    return dict(run=fixed["run"], revision=fixed["revision"], sha256=PATH_RUN[2],
                sites={s["sample"]: {k: s.get(k) for k in ("boot", "deployment")} for s in (a, b)},
                runtime=dict(zip(("torch", "ray", "ort"), fixed["runtime"])),
                input_tokens=fixed["input_tokens"], output_tokens=fixed["output_tokens"],
                widths=fixed["widths"], returns_per_batch=1, endpoint="worker_complete",
                deadline_ms=fixed["slo"]["batch_ms"], versions=versions, cells=cells,
                switches={m: audit["decisions"][m+"-switch"] for m in MODELS},
                release=audit["release"])


def order_outputs(order, report, width):
    """Transpose the two client frames into command order without padding or replay."""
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
    profile = dict(run=report["run"], model=usage["model"], torch=machine["torch"], boot=machine["boot"],
                   batch=batch, input_tokens=inputs, output_tokens=returns, returns_per_batch=returns,
                   deadline_ms=usage["synthetic_deadline_ms"], endpoint="client_last_token")
    commands = [bytes(tokens) for frames in events for tokens in zip(*(f[5] for f in frames))]
    groups, tail = divmod(len(commands), width)
    hashes = [sha256(b"".join(commands[i:i+width])).hexdigest() for i in range(0, groups*width, width)]
    return profile, hashes, tail


def review(order, report, deployment):
    """A missing or changed comparison must not invalidate the original delivery."""
    try:
        ref = reference()
    except (FileNotFoundError, ValueError) as error:
        reason = "missing" if isinstance(error, FileNotFoundError) else str(error)
        run, revision, checksum = PATH_RUN
        return dict(reference=dict(run=run, revision=revision, sha256=checksum), archive_error=reason,
                    recommendation="keep_current", comparable_paths=[], next_action="verify_engine_archive")
    width = ref["widths"][0]
    target, hashes, tail = order_outputs(order, report, width)
    target["deployment"] = deployment
    counts = Counter(hashes)
    checks = {k: target[k] == ref[k] for k in
              ("input_tokens", "output_tokens", "returns_per_batch", "endpoint", "deadline_ms")}
    checks["batch"] = target["batch"] in ref["widths"]
    checks["torch"] = target["torch"] == ref["runtime"]["torch"]
    for key in ("boot", "deployment"):
        identities = [site[key] for site in ref["sites"].values()]
        checks[key] = (all(v == target[key] for v in identities)
                       if target[key] and all(identities) else None)
    complete = checks["input_tokens"] and checks["output_tokens"] and bool(hashes) and tail == 0
    paths, matching, comparable = {}, [], []
    for path, cell in ref["cells"].items():
        matched = counts[cell["output_sha256"]]
        fingerprint = ref["versions"][cell["model"]]["weights"] == target["model"]
        paths[path] = dict(matching_groups=matched, fingerprint_match=fingerprint)
        if complete and matched == len(hashes):
            matching.append(path)
            if all(checks.values()) and fingerprint:
                comparable.append(path)
    candidates = [p for p in comparable if ref["cells"][p]["disposition"] == "review"]
    if len(matching) != len(CELLS):
        action = "review_command_equivalence"
    elif candidates:
        action = "review_engine_profile"
    else:
        action = "review_order_work_bounds"
    return dict(order=target, reference=ref, group_commands=width, complete_groups=len(hashes),
                ungrouped_commands=tail, output_digests=dict(counts), paths=paths, output_matches=matching,
                performance_checks=checks, comparable_paths=comparable, next_action=action,
                recommendation="review_paths" if action == "review_engine_profile" else "keep_current")
