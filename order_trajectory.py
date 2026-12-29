"""Single-use, in-process Agent Lightning store for the replacement's last CPU update."""
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
import asyncio
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic_ns

from alarm_review import require, same
from inference_receipt import digest
from lease_ledger import SCOPE

REPOSITORY = "microsoft/agent-lightning"
REVISION = "3c7741de4d2e5cc67878c28ac2b1f9729bd2b739"
VERSION = "1.0.4"
GRANT = "local-step4-once"
SLOTS = 384
FILES = {
    "LICENSE": "8f71659370c5268d9a1dc962a46232540e8fca63462586d8efaa95aab492a208",
    "agentlightning/__init__.py": "167c1a0d79e57e0ec49907fd88a9c5129ba7b48776803d0e407bab8f5acac4f7",
    "agentlightning/schemas.py": "7bb7eafaba1af249668592042a5de7a0dea191a6dd3160383b8a723ffb15c674",
    "agentlightning/server/store.py": "685c500977a9dfbea2fc1836139a73fd2752082739008ecda8842871ccc44efd",
    "agentlightning/server/__init__.py": "0ed64f778922c80b3724d4e06891bf13238c12fb226440023168e47ac3c22042",
    "agentlightning/server/routes/__init__.py": "0ed64f778922c80b3724d4e06891bf13238c12fb226440023168e47ac3c22042",
    "agentlightning/server/routes/events.py": "ae2d9fccef015136267164b8d2fd883a9b11aac062f94f82896ccc11433d0cb6",
    "agentlightning/server/routes/rollouts.py": "0a4e4b48e9e9a73f21c68a141dc1a1183e95155996e73d56741034fc650f31b2"
}
PACKAGES = {"fastapi": "0.118.0", "starlette": "0.46.2", "pydantic": "2.11.7", "torch": "2.7.1+cpu",
            "ray": "2.56.0", "numpy": "2.2.6"}


def permission(site):
    return dict(purpose=GRANT, scope=[*SCOPE, site["run"]], revision=site["revision"], boot=site["boot"],
                source_step=3, step=4, replacement_epoch=5, updates=1, slots=SLOTS, network=False, external=False,
                repository=REPOSITORY, commit=REVISION, version=VERSION, license="MIT",
                files=FILES, python=[3, 12], packages=PACKAGES,
                adapter_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


def check_files(root):
    package = root / "agentlightning"
    paths = [root / "LICENSE", *(p for p in package.rglob("*") if not p.is_dir())]
    require(not package.is_symlink() and all(p.is_file() and not p.is_symlink() for p in paths)
            and {str(p.relative_to(root)) for p in paths} == set(FILES), "unexpected trajectory checkout")
    actual = {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest() for p in paths}
    require(actual == FILES, "trajectory source or license mismatch")
    return digest(actual)


def authorize(site):
    root = Path("trajectory-source")
    lock = json.loads(Path("upstreams.lock.json").read_bytes())["repositories"][REPOSITORY]
    require(os.environ.get("OPS_TRAJECTORY_GRANT") == GRANT and lock["commit"] == REVISION
            and subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
            == REVISION, "missing single-step grant or unlocked trajectory checkout")
    check_files(root)
    return permission(site)


def runtime():
    """Verify the image and import the pinned routes in this process only."""
    root = Path(__file__).resolve().parent / "trajectory-source"
    files_sha256 = check_files(root)
    packages = {name: version(name) for name in PACKAGES}
    require(sys.version_info[:2] == (3, 12) and packages == PACKAGES
            and not any(k.split(".")[0] == "agentlightning" for k in sys.modules), "trajectory runtime mismatch")
    sys.path.insert(0, str(root))
    try:
        import agentlightning
        from agentlightning import schemas
        from agentlightning.server import store
        from agentlightning.server.routes import rollouts, events
    finally:
        sys.path.pop(0)
    imported = {str(Path(module.__file__).resolve().relative_to(root))
                for name, module in sys.modules.copy().items() if name.split(".")[0] == "agentlightning"}
    require(imported == set(FILES) - {"LICENSE"} and agentlightning.__version__ == VERSION,
            "unexpected trajectory import")
    return schemas, store, rollouts, events, dict(python=list(sys.version_info[:2]), packages=packages,
                                                 version=agentlightning.__version__, files_sha256=files_sha256)


def check_limits(limits):
    require(limits["affinity_cpus"] >= 2 and limits["period_us"] > 0
            and limits["quota_us"] == 2 * limits["period_us"]
            and limits["memory_bytes"] == 6144 * 1024**2, "unconfirmed order CPU or memory envelope")


def validate_logp(prefixes, batch, behavior):
    """Independent scalar arithmetic on logits observed during the two sampling forwards."""
    version_id, model, prompts, actions = batch
    scores = behavior["token_logp"]
    require(same(behavior, dict(schema="cpu-behavior/v1", version=version_id, checkpoint=model, token_logp=scores))
            and len(prompts) == len(actions) == len(scores) == SLOTS and len(prefixes) == 2
            and all(type(pair) is list and len(pair) == 2 for pair in scores), "invalid behavior batch")
    maximum = 0.0
    for token, frame in enumerate(prefixes):
        require(same(frame["inputs"], [p + a[:token] for p, a in zip(prompts, actions)])
                and len(frame["logits"]) == SLOTS, "wrong sampling prefix")
        for logits, pair, command in zip(frame["logits"], scores, actions):
            selected = pair[token]
            require(len(logits) == 4 and all(type(x) is float and math.isfinite(x) for x in logits)
                    and type(selected) is float and math.isfinite(selected) and selected <= 0,
                    "invalid token scores")
            peak = max(logits)
            expected = logits[command[token]] - peak - math.log(sum(math.exp(x-peak) for x in logits))
            maximum = max(maximum, abs(selected - expected))
    require(maximum <= 1e-5, "behavior disagrees with sampling logits")
    return maximum


async def exchange(modules, key, batch, trace, logps, rewards):
    schemas, store, rollouts, events = modules
    require(not (store._events or store._rollouts or store._terminal_order), "nonempty trajectory store")
    version_id, model, prompts, commands = batch
    ids = [f"{key}-{i}" for i in range(SLOTS)]
    requests = [schemas.RolloutCreate(rollout_id=rid, input=prompt,
                metadata=schemas.RolloutMetadata(batch_idx=version_id, sample_idx_in_batch=i))
                for i, (rid, prompt) in enumerate(zip(ids, prompts))]
    queued = await rollouts.enqueue_rollouts(requests)
    require([r.rollout_id for r in queued] == ids, "enqueue dropped or reordered a slot")

    async def move(rid, state):
        patch = schemas.RolloutStatusPatch(state=state, last_attempt_id=key)
        return await rollouts.patch_rollout(rid, schemas.RolloutPatch(status=patch))

    records = []
    for i, (rid, item) in enumerate(zip(ids, queued)):
        active = await move(rid, schemas.RolloutState.RUNNING)
        # This is the local sample, with no gateway, HTTP status, or remote inference.
        choice = dict(token_ids=commands[i], logprobs=dict(token_logprobs=logps[i]))
        events.record_event(rid, key, "model_request", dict(
            server=dict(model=model, version=version_id),
            response=dict(prompt_token_ids=prompts[i], choices=[choice])))
        events.record_event(rid, key, "table_tool", dict(harness=trace[0], event=trace[3][i]))
        events.record_event(rid, key, "reward", dict(value=rewards[i]))
        final = await move(rid, schemas.RolloutState.SUCCEEDED)
        detail = await rollouts.get_rollout(rid)
        # Check the raw store as well: a triplet query can silently deduplicate model requests.
        written = store._events[rid][key]
        require([e.event_type for e in written] == ["model_request", "table_tool", "reward"],
                "duplicate or missing source event")
        triplet = await events.query_events(rid, format="triplet")
        require(detail.rollout == final and detail.attempts == [key] and final.is_train
                and final.status.last_attempt_id == key and final.input == prompts[i]
                and final.metadata.batch_idx == version_id
                and all(r.rollout_id == rid for r in (item, active, final)), "wrong rollout owner or attempt")
        records.append(dict(slot=final.metadata.sample_idx_in_batch, rollout_id=final.rollout_id,
                            lifecycle=[[r.status.state.value, r.status.version] for r in (item, active, final)],
                            written=[e.timestamp for e in written],
                            events=[e.model_dump() for e in triplet]))
    require(store._terminal_order == ids and len(store._rollouts) == len(store._events) == SLOTS,
            "incomplete terminal rollouts")
    return records


def returned(records, key):
    """Construct the actual inputs of SequencePolicy.update from the query, in store order."""
    prompts, commands, scores, tools, rewards = [], [], [], [], []
    require(len(records) == SLOTS, "partial trajectory")
    server = records[0]["events"][0]["data"]["server"]
    for i, row in enumerate(records):
        rid = f"{key}-{i}"
        request, tool, reward = row["events"]
        require(same([row["rollout_id"], row["slot"], row["lifecycle"]],
                     [rid, i, [["queuing", 1], ["running", 2], ["succeeded", 3]]])
                and [e["event_type"] for e in row["events"]] == ["model_request", "table_tool", "reward"]
                and same(row["written"], [e["timestamp"] for e in row["events"]])
                and all(e["rollout_id"] == rid and e["attempt_id"] == key
                        and type(e["timestamp"]) is float and math.isfinite(e["timestamp"])
                        for e in row["events"]), "missing, repeated or mixed trajectory")
        data = request["data"]
        require(set(data) == {"prompt_token_ids", "response_token_ids", "response_log_probs", "server"}
                and set(server) == {"version", "model"} and same(server, data["server"])
                and set(tool["data"]) == {"harness", "event"} and tool["data"]["harness"] == "table-harness/v1"
                and set(reward["data"]) == {"value"},
                "mixed model or harness")
        prompts.append(data["prompt_token_ids"])
        commands.append(data["response_token_ids"])
        scores.append(data["response_log_probs"])
        tools.append(tool["data"]["event"])
        rewards.append(reward["data"]["value"])
    v, model = server["version"], server["model"]
    return ((v, model, prompts, commands), ("table-harness/v1", v, model, tools),
            dict(schema="cpu-behavior/v1", version=v, checkpoint=model, token_logp=scores), rewards)


class Trajectory:
    def __init__(self, binding, current):
        from site_probe import dispatch_inputs

        site, admission, limits = dispatch_inputs(binding["scope"][-1], binding["revision"])
        grant = site["trajectory_grant"]
        require(same(grant, permission(site)) and binding["scope"] == grant["scope"]
                and binding["epoch"] == grant["replacement_epoch"] and binding["step"] == grant["step"]
                and site["write_allowed"] is False, "unrelated trajectory permission")
        check_limits(limits)
        self.current = current
        self.until = current()
        self.key = digest([admission, binding, self.until])
        self.prefixes = []
        self.receipt = dict(admission_sha256=admission, grant_sha256=digest(grant), limits=limits,
                            until_ns=self.until, attempt_id=self.key, prefixes=self.prefixes)

    @contextmanager
    def capture(self, policy):
        def observe(module, inputs, logits):
            self.prefixes.append(dict(inputs=inputs[0].tolist(), logits=logits[:, -1, :].detach().tolist()))

        hook = policy.model.register_forward_hook(observe)
        try:
            yield
        finally:
            hook.remove()

    def consume(self, batch, trace, behavior):
        from cpu_harness import verify
        from cpu_sequence import prompts

        require(batch[0] == 4 and "behavior" not in self.receipt, "wrong step or reused trajectory")
        rewards, _ = verify(batch, trace, prompts(False).repeat(4, 1).tolist())
        validate_logp(self.prefixes, batch, behavior)
        original = digest([batch, trace, behavior, rewards])
        *modules, identity = runtime()
        require(self.current() == self.until, "lease changed before enqueue")
        start = monotonic_ns()
        rows = asyncio.run(exchange(modules, self.key, batch, trace, behavior["token_logp"], rewards))
        stop = monotonic_ns()
        result = returned(rows, self.key)
        require(digest(result) == original, "triplet differs from sampled tokens, behavior, tool or reward")
        self.receipt.update(runtime=identity, behavior=behavior, sampled_sha256=original,
                            enqueue_ns=start, returned_ns=stop, rollouts=rows)
        require(self.current() == self.until, "lease changed before update")
        self.receipt["update_ns"] = monotonic_ns()
        require(self.receipt["update_ns"] < self.until, "expired trajectory")
        return result[:3]
