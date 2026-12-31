"""Read-only review of two frozen CPU experiments, independent of order scoring."""
from collections import Counter
from hashlib import sha256
import json

from alarm_review import require
from clock_review import DEADLINE, END
from holdout import CASES, schedule
from matrix_review import CELLS
from method_review import compare


SEAL = "72494f30df2c9f9f68db2059c0b61bab2af30972af57060a3f12f0c4b02582f5"
ARCHIVES = {
    "51266711447": ("83c4a3bb40033886dee2bdbbd9e10f7cd8bef9e1",
                    "a52e0e73a414d98fe33827c45525c017f145c85f60b7faca066d6730ead5cb05",
                    "e0e3d810ac41818018cb8f0db4f4ccaeeb6d4a22a8eac767e7d3b0010dfe27d0"),
    "51267989396": ("771b9cd0d632ece5eb5a4cd9b3b36497b1609e28",
                    "535fabfbc7a346881d18de151af57575b374ba02ab0ffe218c2cb4581b85954a",
                    "b79303f4e604b2ca302236d5ac725e4058bae44c6e20ee0666e5f87b94ee8443"),
}
METHODS = ("P0", "P1")


def read(folder, run, key, pin):
    raw = (folder / f"{key}-{run}.json").read_bytes()
    require(sha256(raw).hexdigest() == pin, "changed holdout archive")
    return json.loads(raw)


def tally(votes):
    """Count paired outcomes, never the means of per-draw rates."""
    keys = ("better", "tied", "worse")
    counts = Counter()
    for vote in votes:
        require(all(type(vote[k]) is int and vote[k] >= 0 for k in keys)
                and sum(vote[k] for k in keys) == len(CASES) * len(CELLS), "incomplete vote")
        counts.update({k: vote[k] for k in keys})
    require(counts, "empty comparison")
    return dict(counts)


def deadline_loss(request, baseline, candidate):
    """Which clock crossed the original deadline? This does not establish causality."""
    due, base_start, base_finish = baseline
    arrival, start, finish = candidate
    deadline = min(END, due + DEADLINE)
    require(due == arrival and due <= base_start < base_finish <= deadline < finish
            and due <= start < finish and request % 5 == 0, "unpaired protected deadline")
    boundary = ("before_start" if start > deadline else
                "at_start" if start == deadline else "during_execution")
    return dict(request=request, arrival_ns=due, deadline_ns=deadline, window_capped=deadline < due + DEADLINE,
                baseline_start_ns=base_start, baseline_finish_ns=base_finish, baseline_slack_ns=deadline-base_finish,
                start_ns=start, finish_ns=finish, wait_ns=start-due, execution_ns=finish-start,
                late_ns=finish-deadline, deadline_crossed=boundary)


def queue_review(sample, case, method, model, engine, losses):
    """Bound a gap-only proposal in the original serial order. Never change E0 scores."""
    records, = (r["records"] for arm in sample["runs"]
                if arm["arm"] == method and arm["receipt"]["case"] == case
                for r in arm["receipt"]["runs"] if (r["model"], r["engine"]) == (model, engine))
    pending = {loss["request"]: loss for loss in losses}
    earliest = 0
    for i, ((due, start, finish, _), (_, rid, _, retry)) in enumerate(zip(records, schedule(sample["seed"], case))):
        # Keep every prior attempt, including retries. Only remove inter-batch gaps.
        earliest = max(earliest, due) + finish - start
        if rid not in pending:
            continue
        loss = pending.pop(rid)
        require(not retry and (due, start, finish) == (loss["arrival_ns"], loss["start_ns"], loss["finish_ns"])
                and earliest <= finish, "unmatched first attempt")
        deadline = loss["deadline_ns"]
        prev = records[i-1][2] if i else None
        ready = max(due, prev or 0)
        active = next((j for j in range(i) if records[j][1] <= deadline < records[j][2]), None)
        loss["queue"] = dict(batch_index=i, previous_finish_ns=prev, until_previous_done_ns=ready-due,
                             gap_after_ready_ns=start-ready, earlier_batch_at_deadline=active,
                             earliest_finish_ns=earliest, residual_late_ns=max(0, earliest-deadline))
    require(not pending, "incomplete queue evidence")
    return ("reject_gap_only" if any(x["queue"]["residual_late_ns"] for x in losses)
            else "not_ruled_out_for_these_losses")


def review_archive(folder):
    """Keep different checkpoint starts separate, including when the selection seal is identical."""
    seeds, groups, runs = set(), {}, {}
    for run, (revision, a, b) in ARCHIVES.items():
        seal = read(folder, run, "seal", SEAL)
        samples = [read(folder, run, "held-a", a), read(folder, run, "held-b", b)]
        result = compare(samples, seal, revision, run, include_draws=True)
        require(result["release"] is False and result["method"] == "retain-P0", "unexpected promotion")
        draws = {}
        for label, sample, check, vote in zip(("a", "b"), samples, result["draws"], result["paired"]):
            require(sample["seed"] not in seeds, "repeated draw across runs")
            seeds.add(sample["seed"])
            start = tuple(sorted(check["checkpoints"].items()))
            groups.setdefault(start, []).append((run, label, vote))
            vetoes = []
            for row in check["pairs"]:
                for method in METHODS:
                    if row[method]["veto"]:
                        model, engine = CELLS[row["cell"]]
                        losses = [deadline_loss(*args) for args in row[method].get("losses", ())]
                        require(bool(losses) == ("protected" in row[method]["veto"]), "missing loss clocks")
                        gap_review = queue_review(sample, row["case"], method, model, engine, losses) if losses else None
                        vetoes.append(dict(gap_review=gap_review, method=method, case=row["case"], model=model, engine=engine,
                                           reasons=row[method]["veto"], protected_losses=losses))
            draws[label] = dict(strategies=check["strategies"], vetoes=vetoes, paired=vote)
        runs[run] = dict(revision=revision, sha256={"seal": SEAL, "held-a": a, "held-b": b},
                         draws=draws, totals=result["totals"], method=result["method"])

    require(len(seeds) == 2 * len(ARCHIVES), "incomplete holdout draws")
    strata = [dict(checkpoints=dict(start), draws=[[run, label] for run, label, _ in members],
                   paired=tally([vote for _, _, vote in members])) for start, members in groups.items()]
    # Descriptive counts only. A veto in a different stratum cannot be averaged away.
    totals = {}
    for method in METHODS:
        rows = [r["totals"][method] for r in runs.values()]
        wins = sum(r["wins"] for r in rows)
        elapsed = sum(r["container_ns"] for r in rows)
        totals[method] = dict(strategy=seal["selected"][method], wins=wins, total=sum(r["total"] for r in rows),
                              protected_veto_windows=sum(r["veto_types"].get("protected", 0) for r in rows),
                              container_ns=elapsed, ns_per_win=elapsed // wins if wins else None,
                              rollback="S0" if any(r["rollback"] == "S0" for r in rows) else None)
    veto = []
    if len(strata) != 1:
        veto.append("different_checkpoint_starts")
    if any(r["protected_veto_windows"] for r in totals.values()):
        veto.append("protected_request_loss")
    return dict(scope="archived_synthetic_cpu_only", goal=seal["goal"], scorer=seal["reviewer"],
                baseline=seal["start"], budget_per_method=seal["budget"], runs=runs, strata=strata,
                descriptive=dict(totals=totals, paired=tally([v for g in groups.values() for _, _, v in g])),
                same_checkpoint_start=len(strata) == 1, veto=veto, method=result["method"],
                next_action="review_vetoes_by_start" if veto else "independent_review_only",
                full_cost_known=False, credit_to_order_review=False, recursive_gain=None,
                promotion_allowed=False, live_authority=False, release=False)
