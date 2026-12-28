"""Reconcile a frozen placement and its isolated one-probe branch without issuing commands."""
import json

import manual_archive
from checkpoint_replacement import RUN as REPLACEMENT_RUN, calibration_changes
from checkpoint_retention import subject
from manual_case import initial_state, transition
from manual_review import audit_rehearsal
from recovery_fence import fingerprint
from restart_review import require, same

TRIAL_RUN = "51330058148"
TRIAL_REVISION = "926023acd3f6258230b58eda973f6f52024fcb7b"
TRIAL_SHA256 = "fa3e1e0a33dbb9f16d1f80f1595b806ae93c95a0c92b823c18a396c3e4d28e63"


def frozen_case(target, case, jobs):
    require(case["run"] == manual_archive.RUN and case["tenant"] == target["tenant"]
            and case["order"] == target["project"] and case["status"] == "manual_review"
            and case["release"] is False and case["automatic_sites_left"] == case["transfers"] == 0
            and case["accepted_batches"] == case["additional_units"] == 0
            and len(case["effects"]) == len(case["reasons"]) == len(jobs) == 3,
            "unbound or active placement")
    sites = []
    for reason, job, effect in zip(case["reasons"], jobs, case["effects"]):
        download, recovery, upload = effect.split("/")
        require(not job["downloaded"] and download == recovery == upload == "skipped",
                "candidate performed a transfer")
        sites.append(dict(slot=reason["slot"], job=job["job"], updates=reason["updates"],
                          changed=reason["changed"], injected=reason["injected"],
                          download=download, recovery=recovery, upload=upload))
    source = case["source"]
    return dict(case_id=case["case_id"], status=case["status"], mode=case["mode"], candidates=sites,
                source_steps=[row[0] for row in source["checkpoints"]], source_net_units=source["units"],
                retention_days=source["retention_days"], replica_available=None,
                **{k: case[k] for k in ("automatic_sites_left", "transfers", "accepted_batches",
                                       "additional_units", "options", "release")})


def replay(case, profile, report):
    checked = audit_rehearsal(report, TRIAL_REVISION, TRIAL_RUN, case, profile)
    state = initial_state(case, report["trial"])
    trace, claims, requests = [], [], {}
    for event in report["events"]:
        receipt = report["receipt"] if event["action"] == "finish" else None
        state, entry = transition(state, event["at"], event["scope"], event["revision"],
                                  event["actor"], event["action"], event["subject"], receipt=receipt)
        require(same(entry, event), "manual decision differs")
        if entry["outcome"] == "proposed":
            requests[fingerprint(state["permit"])] = entry["revision"]
        if entry["outcome"] == "claimed":
            claims.append(state["permit"])
        row = {k: entry[k] for k in ("actor", "action", "revision", "outcome", "current", "remaining")}
        row["at_ns"] = entry["at"]
        if entry["subject"] in requests:
            row["request_revision"] = requests[entry["subject"]]
        trace.append(row)

    permit, = claims
    require(fingerprint(permit) == report["receipt"]["permit"] and same(state, report["state"])
            and state["phase"] == "review_after_probe" and state["remaining"] == 0
            and state["owner"] is state["permit"] is None and checked["operator_review_required"],
            "unresolved or reusable probe")

    # Project the operator's options from the same final snapshot. None is executed.
    choices = []
    for action in case["options"]:
        site = report["site"] if action == "request_one_probe" else ""
        _, verdict = transition(state, report["events"][-1]["at"], state["scope"],
                                state["revision"], "operator", action, site)
        if verdict["outcome"] in ("held", "closed-by-operator", "proposed"):
            choices.append(action)
    require("request_one_probe" not in choices, "unexpected probe renewal")
    probe = report["probe"]
    changes, runtime = calibration_changes(profile, probe["cpu"])
    return dict(status="verified_isolated_rehearsal", case_id=report["case_id"], decisions=trace,
                claimed_permit=permit, worker=report["receipt"]["worker"], receipt=state["receipt"],
                probe=dict(cpu=probe["cpu"]["cpu"], container_ns=probe["container_ns"],
                           updates=checked["updates"], compatible=checked["compatible"],
                           changed_steps={k: v for k, v in changes.items() if v}, runtime_changes=runtime),
                phase=state["phase"], remaining=state["remaining"], active_permit=state["permit"],
                operator_review_required=checked["operator_review_required"],
                simulated_operator_choices=choices, release=checked["release"])


def review(resources):
    target = subject(resources)
    replacement = resources["checkpoint_replacement"]
    order, prior = replacement["order"], replacement["reference"]
    require(same(target, resources["checkpoint_retention"]["subject"])
            and all(order[k] == target[k] for k in ("run", "volume", "step"))
            and order["decision"] == "hold" and order["selected_site"] is None
            and order["download"] is order["migrate"] is prior["release"] is False
            and prior["source"]["run"] == REPLACEMENT_RUN and prior["status"] == "verified_github_cpu_drill"
            and any(not c["eligible"] and not c["replica_downloaded"] for c in prior["candidates"])
            and len({target["run"].split("-")[0], REPLACEMENT_RUN, manual_archive.RUN, TRIAL_RUN}) == 4,
            "unbound candidate rejection")
    # Missing customer evidence says nothing about how many site attempts remain.
    current = dict(run=order["run"], volume=order["volume"], step=order["step"], decision=order["decision"],
                   automatic_sites_left=None, probe_authorized=False, download=order["download"],
                   migrate=order["migrate"], missing=["candidate_limit", "reviewer_identity", "probe_grant"])
    frozen = dict(source=dict(run=manual_archive.RUN, revision=manual_archive.COMMIT,
                              sha256=dict(manual_archive.FILES)))
    branch = dict(source=dict(run=TRIAL_RUN, revision=TRIAL_REVISION, sha256=TRIAL_SHA256), status="defer")
    try:
        case, profile, jobs = manual_archive.verified_case()
        frozen.update(frozen_case(target, case, jobs))
    except (FileNotFoundError, ValueError) as error:
        frozen.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_checkpoint_frozen_case"
    else:
        try:
            raw = manual_archive.read((f"manual-rehearsal-{TRIAL_RUN}.json", TRIAL_SHA256))
            branch.update(replay(case, profile, json.loads(raw)))
        except (FileNotFoundError, ValueError) as error:
            branch.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
            action = "verify_checkpoint_probe_archive"
        else:
            action = ("review_checkpoint_object_version" if frozen["replica_available"] is None
                      and "retention_receipt" in order["missing"] else "await_site_receipts")
    return dict(order=current, frozen_case=frozen, rehearsal=branch, next_action=action)
