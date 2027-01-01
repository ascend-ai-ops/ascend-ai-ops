"""Assess takeover evidence within the original machine, replication and model/runtime cell."""
from collections import Counter

import paired_archives
from alarm_review import require, same
from clock_review import DEADLINE
from rollback_cross import ARMS


# The pinned audit_window enforces 180 original requests and 60 retries per window.
ORIGINALS = 180
PROTECTED = len(range(0, ORIGINALS, 5))


def path(report, arm):
    cells, veto = {}, Counter()
    for cell in sorted(report["pairs"]["A"]):
        late = protected_late = loss_windows = 0
        example = None
        for draw, pairs in sorted(report["pairs"].items()):
            group = pairs[cell]
            checks = report["summary"][draw][cell][arm]
            for i, current in enumerate(group[arm]):
                base = group["protected"][i]
                lost = set(base["protected"]) - set(current["protected"])
                require(len(lost) == checks["lost_protected"][i], "unpaired protected loss")
                missed = ORIGINALS - current["timely"]
                late += missed
                protected_late += PROTECTED - len(current["protected"])
                loss_windows += bool(lost)
                reasons = dict(deadline=bool(missed), protected_identity=bool(lost),
                               tenant=checks["tenant_loss"][i], learning=checks["learning_loss"][i],
                               retry=current["retry"] < base["retry"], p95=current["p95_ns"] > DEADLINE)
                veto.update(k for k, failed in reasons.items() if failed)
                if any(reasons.values()) and (example is None or (lost and example["lost_request"] is None)):
                    example = dict(draw=draw, round=i+1, baseline_late=ORIGINALS-base["timely"], late=missed,
                                   lost_count=len(lost), lost_request=min(lost, default=None))
        cells[cell] = dict(late=late, protected_late=protected_late, identity_loss_windows=loss_windows,
                           example=example)
    return dict(cells=cells, veto_windows=dict(veto), preserves_baseline_protected=not veto["protected_identity"],
                control=arm in ("protected", "fifo"), decision="veto" if veto else "observed_pass_only",
                takeover_allowed=False)


def review(task, withdrawal, previous_seed):
    """Match the pending task before taking evidence from the separately pinned cross study."""
    data = paired_archives.load("cross")
    pin = paired_archives.STUDIES["cross"][2]
    require(withdrawal["status"] == "verified_in_order" and withdrawal["reinstatement_allowed"] is False
            and task["action"] == "verify_paired_rollback" and task["study"] == "cross" and task["read_only"] is True
            and task["run"] == data["key"] and task["revision"] == data["rev"] and task["archive_sha256"] == pin
            and task["arms"] == list(ARMS) and task["withdrawal_run"] == withdrawal["run"]
            and same(task["expected_decision"], withdrawal["expected_decision"]), "wrong paired review task")
    report = paired_archives.replay("cross", data)
    require(data["key"] != withdrawal["run"] and pin != withdrawal["archive_sha256"]
            and all(s["seed"] != previous_seed and same(s["decision"], task["expected_decision"])
                    for s in data["samples"].values()) and report["release"] is False,
            "reused withdrawal sample or changed decision")
    paths = {arm: path(report, arm) for arm in ARMS}
    surviving = [arm for arm in ("policy", "method") if not paths[arm]["veto_windows"]]
    windows = sum(len(s["runs"]) for s in data["samples"].values())
    return dict(**task, status="verified", windows=windows, deadline_ns=DEADLINE, originals_per_window=ORIGINALS,
                protected_per_window=PROTECTED, paths=paths, orders_without_veto=surviving,
                decision="reject_takeover" if not surviving else "capacity_review_only",
                preferred_order=None, cause=None, cross_model_substitution_allowed=False,
                revocation_deferral_allowed=False, reinstatement_allowed=False, release=False)
