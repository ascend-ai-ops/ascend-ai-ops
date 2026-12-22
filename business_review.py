"""Offline review of synthetic, project-scoped change requests. Never grants execution."""
from dataclasses import dataclass
from pulse_archive import replay


@dataclass(frozen=True)
class Request:
    tenant: str
    project: str
    revision: str
    arm: str
    proposer: str


@dataclass(frozen=True)
class Approval:
    request: Request
    epoch: int
    expires: int
    reviewer: str


@dataclass(frozen=True)
class Policy:
    epoch: int
    security: str
    manual: bool
    reviewers: frozenset
    training_min: int
    deadline_budget: int


def review(request, approvals, policies, now):
    policy = policies.get((request.tenant, request.project))
    if not policy or policy.security != "clear":
        return "security_hold"
    if policy.manual is not False:
        return "manual"
    if not any(a.request == request and a.epoch == policy.epoch and a.expires > now
               and a.reviewer != request.proposer and a.reviewer in policy.reviewers
               for a in approvals):
        return "approval_hold"
    if request.arm not in ("feedback", "pinned"):
        return "unknown_action"
    studies = replay()
    if len(studies) < 2 or any(s["commit"] != request.revision for s in studies.values()):
        return "evidence_hold"
    groups = [g for s in studies.values() for g in s["groups"]]
    if any(g[request.arm]["late"] > policy.deadline_budget for g in groups):
        return "service_veto"
    if any(g[request.arm]["steps"] < policy.training_min for g in groups):
        return "training_veto"
    if any(not g["decisions"][request.arm]["eligible"] for g in groups):
        return "retain_baseline"
    return "independent_review"
