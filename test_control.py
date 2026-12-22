import unittest
from control import sandbox_candidate, telemetry_candidate, verify_telemetry
from control import quota_candidate
from control import dependencies_candidate, services_candidate
from control import publication_candidate, verify_publication
from control import resume_candidate, verify_resume
from control import ack_candidate, verify_ack
from control import handoff_candidate, verify_handoff
from control import delivery_candidate, verify_delivery
from control import restart_candidate, verify_restart
from control import drain_candidate, tenant_candidate, tenant_replay, verify_drain
from control import candidate, check, extract, paired, parity, plan, priority_candidate, read, training_transport


class Integration(unittest.TestCase):
    def setUp(self):
        self.lock = read()
        self.e = read("examples/ray-cpu.json")

    def test_wrong_trajectory(self):
        record = read("examples/trajectory-candidate.json")
        self.assertNotEqual(candidate(self.lock, record)["cpu"], self.lock["cpu"])
        self.assertEqual(self.lock, read())
        for key, value in [("index_sha256", "f" * 64), ("batches", 15), ("bytes", 0)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                transfer = dict(record["summary"]["transport"], **{key: value})
                candidate(self.lock, dict(record, summary=dict(record["summary"], transport=transfer)))

    def test_join_receipts(self):
        rows = [{"task": f"train-{i}", "attempt": 2 if i == 0 else 1, "version": i + 1,
                 "bytes": 100, "sha256": f"{i:064x}"} for i in range(16)]
        leases = [dict(task=b["task"], attempt=b["attempt"], status="returned") for b in rows]
        seq = {"transport": {"schema": "cpu-trajectory/v1", "batches": rows},
               "harness": {"leases": leases}, "reinforced": {"version": 17}}
        self.assertEqual(training_transport(seq)["bytes"], 1600)
        for key, val in [("attempt", 1), ("version", True), ("task", "held"),
                         ("sha256", rows[1]["sha256"]), ("raw", "unexpected")]:
            old = rows[0]
            rows[0] = dict(old, **{key: val})
            with self.subTest(key=key), self.assertRaises(ValueError):
                training_transport(seq)
            rows[0] = old
        leases[0]["status"] = "expired"
        with self.assertRaises(ValueError):
            training_transport(seq)

    def test_direct_run(self):
        record = read("examples/paired-candidate.json")
        self.assertNotEqual(paired(self.lock, record)["cpu"], self.lock["cpu"])
        self.assertEqual(self.lock, read())
        record["summary"]["parity"]["final"] = "bad"
        with self.assertRaises(ValueError):
            paired(self.lock, record)

    def test_control_replay(self):
        rows = [{"version": i, "direct": f"{i:064x}", "wire": f"{i:064x}",
                 "adam": f"{i+20:064x}" if i else None} for i in range(18)]
        seq = {name: {"version": i, "digest": rows[i]["direct"]}
               for name, i in (("initial", 0), ("supervised", 1), ("reinforced", 17))}
        seq["direct_control"] = {"schema": "cpu-direct-control/v1", "cpu_threads": 1,
                                 "extra_tool_calls": 0, "held_out": seq["reinforced"],
                                 "checkpoints": rows}
        self.assertEqual(parity(seq)["matched_versions"], 18)
        for key, val in (("wire", rows[8]["wire"]), ("adam", rows[8]["adam"]), ("version", 7)):
            before = rows[9]
            rows[9] = dict(before, **{key: val})
            with self.assertRaises(ValueError):
                parity(seq)
            rows[9] = before
        seq["direct_control"]["extra_tool_calls"] = 1
        with self.assertRaises(ValueError):
            parity(seq)

    def test_priority_choice(self):
        record = read("examples/priority-candidate.json")
        lock = priority_candidate(self.lock, record)
        self.assertNotEqual(lock["cpu"], self.lock["cpu"])
        self.assertFalse(plan(lock)["release"])
        self.assertEqual(self.lock, read())
        self.assertEqual(record["summary"]["shadow"], "reject")
        self.assertIsNone(record["summary"]["score"])

    def test_priority_counterexamples(self):
        for key, bad in (("losses", [2]), ("manifest", "wrong"),
                         ("recommendation", "accept"), ("wins", 8)):
            record = read("examples/priority-candidate.json")
            record["summary"]["priority"][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                priority_candidate(self.lock, record)
        for key in ("calls", "success", "protected", "expired", "retried", "unattempted"):
            record = read("examples/priority-candidate.json")
            record["summary"]["priority"]["totals"]["protected_first"][key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                priority_candidate(self.lock, record)

    def test_telemetry_review(self):
        record = read("examples/telemetry-candidate.json")
        self.assertFalse(plan(telemetry_candidate(self.lock, record))["release"])
        self.assertEqual(self.lock, read())
        facts = record["summary"]["telemetry"]
        for key in facts:
            old = facts[key]
            facts[key] = False
            with self.subTest(key=key), self.assertRaises(ValueError):
                telemetry_candidate(self.lock, record)
            facts[key] = old
        with self.assertRaises(ValueError):
            telemetry_candidate(self.lock, read("examples/sandbox-candidate.json"))

    def test_sampling_during_a_lease_and_after_drain(self):
        frames = []
        for i in range(17):
            completed = i // 2 * 8
            rows = [[completed * 4 + i % 2 * 4, 0, completed, 0]] + [[0] * 4] * 3
            frames.append([i + 1, i % 2, rows])
        stats = dict(schema="cpu-prometheus/v1", scope="worker-loopback", frames=frames,
                     pairs=[[arm, t] for arm in ("burst", "alternate") for t in ("red", "blue")],
                     counters=["charged_commands", "retry_commands", "reclaimed_leases",
                               "interrupted_leases"], stopped=True, errors=0)
        lease = [1, "holdout-18/burst/red/0", 1, 1, 0, 4, "reclaimed"]
        seq = dict(telemetry=stats, sandbox=dict(leases=[lease] * 64))
        self.assertEqual(verify_telemetry(seq)["final"], [256, 0, 64, 0])
        for row, col, value in [(1, 1, 0), (3, 0, 3), (5, 2, frames[6][2]),
                                (8, 2, frames[2][2]), (16, 1, False)]:
            original = frames[row][col]
            frames[row][col] = value
            with self.assertRaises(ValueError):
                verify_telemetry(seq)
            frames[row][col] = original
        frames.pop()
        with self.assertRaises(ValueError):
            verify_telemetry(seq)

    def test_sandbox_review(self):
        record = read("examples/sandbox-candidate.json")
        self.assertFalse(plan(sandbox_candidate(self.lock, record))["release"])
        self.assertEqual(self.lock, read())
        facts = record["summary"]["sandbox"]
        for key in facts:
            old = facts[key]
            facts[key] = False
            with self.assertRaises(ValueError):
                sandbox_candidate(self.lock, record)
            facts[key] = old
        with self.assertRaises(ValueError):
            sandbox_candidate(self.lock, read("examples/quota-candidate.json"))

    def test_quota_review(self):
        record = read("examples/quota-candidate.json")
        self.assertFalse(plan(quota_candidate(self.lock, record))["release"])
        self.assertEqual(self.lock, read())
        facts = record["summary"]["quota"]
        for key, bad in (("losses", [[19, "red"]]), ("recommendation", "accept"),
                         ("manifest", "wrong")):
            old = facts[key]
            facts[key] = bad
            with self.assertRaises(ValueError):
                quota_candidate(self.lock, record)
            facts[key] = old
        for arm in facts["totals"].values():
            for tenant in arm.values():
                for key in tenant:
                    old = tenant[key]
                    tenant[key] = 0
                    with self.assertRaises(ValueError):
                        quota_candidate(self.lock, record)
                    tenant[key] = old
        with self.assertRaises(ValueError):
            quota_candidate(self.lock, read("examples/dependencies-candidate.json"))

    def test_dependency_review(self):
        record = read("examples/dependencies-candidate.json")
        self.assertFalse(plan(dependencies_candidate(self.lock, record))["release"])
        self.assertEqual(self.lock, read())
        facts = record["summary"]["dependencies"]
        for key, bad in (("regressions", [17]), ("recommendation", "accept"),
                         ("counts", []), ("manifest", "wrong")):
            old = facts[key]
            facts[key] = bad
            with self.assertRaises(ValueError):
                dependencies_candidate(self.lock, record)
            facts[key] = old
        for section in ("fresh", "totals"):
            for arm in facts[section].values():
                for key in arm:
                    arm[key] += 1
                    with self.assertRaises(ValueError):
                        dependencies_candidate(self.lock, record)
                    arm[key] -= 1
        with self.assertRaises(ValueError):
            dependencies_candidate(self.lock, read("examples/services-candidate.json"))

    def test_service_costs_and_guards(self):
        record = read("examples/services-candidate.json")
        self.assertFalse(plan(services_candidate(self.lock, record))["release"])
        self.assertEqual(self.lock, read())
        facts = record["summary"]["services"]
        for key, bad in (("regressions", []), ("recommendation", "retest"),
                         ("counts", []), ("manifest", "wrong")):
            old = facts[key]
            facts[key] = bad
            with self.assertRaises(ValueError):
                services_candidate(self.lock, record)
            facts[key] = old
        for arm in facts["totals"].values():
            for key in arm:
                arm[key] += 1
                with self.assertRaises(ValueError):
                    services_candidate(self.lock, record)
                arm[key] -= 1
        with self.assertRaises(ValueError):
            services_candidate(self.lock, read("examples/publication-candidate.json"))

    def test_publication_summary(self):
        record = read("examples/publication-candidate.json")
        self.assertFalse(plan(publication_candidate(self.lock, record))["release"])
        self.assertEqual(self.lock, read())
        facts = record["summary"]["publication"]
        for key in facts:
            old = facts[key]
            facts[key] = True
            with self.assertRaises(ValueError):
                publication_candidate(self.lock, record)
            facts[key] = old
        with self.assertRaises(ValueError):
            publication_candidate(self.lock, read("examples/resume-candidate.json"))

    def test_publication_audit(self):
        checks = [dict(version=i, wire=f"w{i}") for i in range(18)]
        data = dict(schema="cpu-publication/v1", fault="exit_before_ack",
                    before="w8", after="w9", version=9, retired="retired",
                    repeated="stale", sender="next")
        seq = dict(publication=data, resume=dict(current="next", weights="w9"),
                   direct_control=dict(checkpoints=checks))
        self.assertEqual(verify_publication(seq)["published_version"], 9)
        for key, value in (("sender", "old"), ("fault", "normal"), ("before", "w9"),
                           ("after", "w8"), ("retired", "published"), ("repeated", "accepted")):
            old = data[key]
            data[key] = value
            with self.assertRaises(ValueError):
                verify_publication(seq)
            data[key] = old
        checks[9]["wire"] = "w8"
        with self.assertRaises(ValueError):
            verify_publication(seq)

    def test_resume_summary(self):
        record = read("examples/resume-candidate.json")
        self.assertFalse(plan(resume_candidate(self.lock, record))["release"])
        self.assertEqual(self.lock, read())
        facts = record["summary"]["resume"]
        for key in facts:
            old = facts[key]
            facts[key] = 1
            if type(old) is int and old == 1:
                facts[key] = 2
            with self.assertRaises(ValueError):
                resume_candidate(self.lock, record)
            facts[key] = old
        with self.assertRaises(ValueError):
            resume_candidate(self.lock, read("examples/ack-candidate.json"))

    def test_resume_audit(self):
        workers = [dict(role="learner", actor="old", node="cpu"), dict(role="rollout", actor="r")]
        ack = dict(version=9, task="train-7", weights="w", adam="a", packet="p")
        data = dict(schema="cpu-learner-resume/v1", previous="old", current="new", node="cpu",
                    version=9, weights="w", adam="a", packet="p", duplicate="stale",
                    receipt_matched=True, owners=["old"] * 8 + ["new"] * 8)
        seq = dict(resume=data, acknowledgements=dict(records=[{}, ack]), harness=dict(actor="h"),
                   tenants=dict(actors=dict(red="red", blue="blue"), handoff=dict(current="next")))
        self.assertEqual(verify_resume(seq, workers)["remaining_updates"], 8)
        for key, value in (("current", "old"), ("current", "next"), ("node", "other"),
                           ("duplicate", "updated"), ("weights", "wrong"), ("adam", "other"),
                           ("packet", "old"), ("receipt_matched", 1), ("owners", ["old"] * 16)):
            old = data[key]
            data[key] = value
            with self.assertRaises(ValueError):
                verify_resume(seq, workers)
            data[key] = old

    def test_ack_summary(self):
        record = read("examples/ack-candidate.json")
        self.assertFalse(plan(ack_candidate(self.lock, record))["release"])
        self.assertEqual(self.lock, read())
        facts = record["summary"]["ack"]
        for key in facts:
            old = facts[key]
            facts[key] = False
            with self.assertRaises(ValueError):
                ack_candidate(self.lock, record)
            facts[key] = old
        with self.assertRaises(ValueError):
            ack_candidate(self.lock, read("examples/handoff-candidate.json"))

    def test_ack_audit(self):
        batches = [dict(task=f"train-{i}", attempt=2 if i == 0 else 1,
                        version=i+1, sha256=f"batch-{i}") for i in range(16)]
        checks = [dict(version=i, direct=f"w{i}", wire=f"w{i}", adam=f"a{i}") for i in range(18)]
        rows = [dict(task=f"train-{i}", attempt=2 if i == 0 else 1, packet=f"batch-{i}",
                     version=i+2, weights=f"w{i+2}", adam=f"a{i+2}", duplicate="stale",
                     unrelated="denied") for i in (0, 7, 15)]
        seq = dict(acknowledgements=dict(schema="cpu-update-ack/v1", records=rows),
                   transport=dict(batches=batches), direct_control=dict(checkpoints=checks))
        self.assertEqual(verify_ack(seq)["extra_updates"], 0)
        for obj, key, value in ((rows[0], "attempt", 1), (rows[1], "packet", "batch-0"),
                                (rows[2], "duplicate", "updated"), (rows[0], "unrelated", "accepted"),
                                (checks[9], "wire", "w8"), (checks[17], "adam", "a16"),
                                (batches[0], "version", 2)):
            old = obj[key]
            obj[key] = value
            with self.assertRaises(ValueError):
                verify_ack(seq)
            obj[key] = old
        rows.pop()
        with self.assertRaises(ValueError):
            verify_ack(seq)

    def test_handoff_summary(self):
        record = read("examples/handoff-candidate.json")
        self.assertFalse(plan(handoff_candidate(self.lock, record))["release"])
        self.assertEqual(self.lock, read())
        facts = record["summary"]["handoff"]
        for key in facts:
            old = facts[key]
            facts[key] = True
            with self.assertRaises(ValueError):
                handoff_candidate(self.lock, record)
            facts[key] = old
        with self.assertRaises(ValueError):
            handoff_candidate(self.lock, read("examples/delivery-candidate.json"))

    def test_handoff_audit(self):
        data = dict(schema="cpu-handoff/v1", task="red/1", previous="red", current="next",
                    node="worker", lost_reply=True, sealed=True, writer_denied=True, denied_attempts=2)
        red = [dict(executor="red"), dict(executor="red")]
        red.extend(dict(executor="red" if i == 1 else "next", task=f"red/{i}", attempt=1,
                        status="returned", success=4) for i in range(1, 4))
        events = dict(red=red, blue=[dict(executor="blue") for _ in range(5)])
        seq = dict(tenants=dict(actors=dict(red="red", blue="blue"), handoff=data,
                                events=events, node="worker"),
                   portfolio=dict(manifest=dict(executor="h", producer="p")))
        self.assertEqual(verify_handoff(seq)["successor_calls"], 8)
        for obj, key, value in ((data, "current", "red"), (data, "current", "blue"),
                                (data, "node", "other"), (data, "sealed", False),
                                (data, "denied_attempts", 1), (red[2], "executor", "next"),
                                (red[3], "executor", "red"), (red[4], "attempt", 2),
                                (events["blue"][4], "executor", "next")):
            old = obj[key]
            obj[key] = value
            with self.assertRaises(ValueError):
                verify_handoff(seq)
            obj[key] = old

    def test_delivery_summary(self):
        record = read("examples/delivery-candidate.json")
        self.assertFalse(plan(delivery_candidate(self.lock, record))["release"])
        self.assertEqual(self.lock, read())
        facts = record["summary"]["delivery"]
        for key in facts:
            old = facts[key]
            facts[key] = True
            with self.assertRaises(ValueError):
                delivery_candidate(self.lock, record)
            facts[key] = old
        with self.assertRaises(ValueError):
            delivery_candidate(self.lock, read("examples/restart-candidate.json"))

    def test_delivery_audit(self):
        audit, events, restart = {}, {}, {}
        for name, task, fault, state, n in (("red", "red/0", "request", "fenced", 0),
                                             ("blue", "blue/2", "reply", "completed", 1)):
            audit[name] = dict(task=task, attempt=2, fault=fault, observed=state, starts=[n, 1],
                               terminal="completed", foreign="unknown", old_key="denied")
            restart[name] = dict(task=task)
            events[name] = [dict(task=task, attempt=2, status="returned", calls=4)]
        seq = dict(tenants=dict(delivery=dict(schema="cpu-delivery/v1", audit=audit),
                                events=events, recovery=dict(audit=restart)))
        self.assertEqual(verify_delivery(seq)["extra_calls"], 0)
        for key, bad in (("starts", [0, 2]), ("starts", [False, True]), ("old_key", "accepted"),
                         ("foreign", "completed"), ("fault", "reply"), ("observed", "unknown"),
                         ("terminal", "pending"), ("task", "blue/2")):
            old = audit["red"][key]
            audit["red"][key] = bad
            with self.assertRaises(ValueError):
                verify_delivery(seq)
            audit["red"][key] = old
        restart["red"]["task"] = "red/3"
        with self.assertRaises(ValueError):
            verify_delivery(seq)

    def test_restart_summary(self):
        record = read("examples/restart-candidate.json")
        self.assertFalse(plan(restart_candidate(self.lock, record))["release"])
        self.assertEqual(self.lock, read())
        for key in record["summary"]["restart"]:
            facts = record["summary"]["restart"]
            old = facts[key]
            facts[key] = 0
            with self.assertRaises(ValueError):
                restart_candidate(self.lock, record)
            facts[key] = old
        with self.assertRaises(ValueError):
            restart_candidate(self.lock, read("examples/drain-candidate.json"))

    def test_restart_audit(self):
        audit, events = {}, {}
        for name, task in (("red", "red/0"), ("blue", "blue/2")):
            audit[name] = dict(task=task, exit_code=73, before="blocked", peer="foreign",
                               terminal="closed", claims=["granted", "spent"],
                               replay="duplicate", final="spent")
            events[name] = [dict(task=task, attempt=i, status=status) for i, status in
                            ((1, "expired"), (2, "returned"))]
        seq = dict(tenants=dict(recovery=dict(schema="cpu-restart/v1", audit=audit),
                                events=events))
        self.assertEqual(verify_restart(seq)["grants"], 2)
        for key, bad in (("exit_code", 0), ("task", "red/0"), ("before", "granted"),
                         ("peer", "closed"), ("terminal", "foreign"), ("final", "granted"),
                         ("claims", ["granted", "granted"]), ("replay", "closed")):
            old = audit["blue"][key]
            audit["blue"][key] = bad
            with self.assertRaises(ValueError):
                verify_restart(seq)
            audit["blue"][key] = old
        events["red"].append(events["red"][-1])
        with self.assertRaises(ValueError):
            verify_restart(seq)

    def test_drain_summary(self):
        record = read("examples/drain-candidate.json")
        self.assertFalse(plan(drain_candidate(self.lock, record))["release"])
        self.assertEqual(self.lock, read())
        self.assertIsNone(record["summary"]["score"])
        record["summary"]["drain"]["blocked_resumes"] = 0
        with self.assertRaises(ValueError):
            drain_candidate(self.lock, record)

    def test_tenant_scope(self):
        record = read("examples/tenants-candidate.json")
        lock = tenant_candidate(self.lock, record)
        self.assertFalse(plan(lock)["release"])
        self.assertEqual(self.lock, read())
        for key in ("denials", "capacity_returned", "accepted", "peer_groups_during_expiry"):
            facts = record["summary"]["tenants"]
            old = facts[key]
            facts[key] = 0
            with self.assertRaises(ValueError):
                tenant_candidate(self.lock, record)
            facts[key] = old

    def test_tenant_intervals(self):
        data = dict(schema="cpu-tenants/v1", calls=40, capacity_returned=True,
                    node="node", actors=dict(red="r", blue="b"), workload="same",
                    cross_key_denials=2, cross_receipt_denials=2, replay_denials=2, events={})
        seq = {"tenants": data, "harness": {"node": "node"},
               "portfolio": {"manifest": dict(workload="same", executor="h", producer="p")}}
        for i, name in enumerate(("red", "blue")):
            events = []
            for group in range(4):
                slow = group == i * 2
                start = group // 2 * 1000 + (0 if slow else 850 if group // 2 == i
                                             else 100 + (group % 2) * 60)
                for attempt in range(1, 3 if slow else 2):
                    expired = slow and attempt == 1
                    delay = 750 if expired else 40
                    events.append(dict(task=f"{name}/{group}", attempt=attempt, calls=4,
                                       wait_expired=False, status="expired" if expired else "returned",
                                       delay_ms=delay, timeout_ns=(10 if expired else 10000)*10**6,
                                       success=0 if expired else 4, start=start*10**6,
                                       end=(start+delay)*10**6, elapsed_ns=delay*10**6))
                    start += delay + 1
            data["events"][name] = events
        self.assertEqual(tenant_replay(seq)["accepted"], 32)
        traces = {}
        for name, n in (("red", 0), ("blue", 2)):
            traces[name] = [
                [1, "draining", "pause", n], [1, "draining", "duplicate", n],
                [1, "draining", "blocked", n], [1, "draining", "refused", n],
                [1, "paused", "refused", n + 1], [2, "open", "resume", n + 1],
                [2, "open", "duplicate", n + 1], [2, "open", "stale", n + 1],
            ]
        data["admission"] = {"schema": "cpu-drain/v1", "audit": traces}
        self.assertEqual(verify_drain(seq)["drains"], 2)
        for field, value in enumerate((1, "paused", "stale", 2)):
            event = traces["blue"][5]
            prior = event[field]
            event[field] = value
            with self.assertRaises(ValueError):
                verify_drain(seq)
            event[field] = prior
        data["events"]["blue"][1].update(start=800_000_000, end=840_000_000)
        with self.assertRaisesRegex(ValueError, "peer overlap"):
            tenant_replay(seq)

    def test_scope(self):
        check(self.lock, self.e)
        result = plan(self.lock)
        self.assertFalse(result["release"])
        self.assertIn("paused", result["cross_repo"])
        self.assertEqual(result["retest"][-1], "service-replay")

    def test_one_engine(self):
        self.assertEqual(plan(self.lock, "sglang-npu")["retest"],
                         ["sglang-npu", "serving", "inference-rsi", "service-replay"])

    def test_hccl(self):
        tasks = plan(self.lock, "hccl")["retest"]
        self.assertTrue({"agentrl", "vllm-ascend", "sglang-npu", "ray-ascend"} <= set(tasks))
        self.assertNotIn("driver-firmware", tasks)

    def test_unblock_by_manifest_is_forbidden(self):
        self.lock["repositories"]["inference-rsi"]["state"] = "active"
        with self.assertRaises(ValueError):
            plan(self.lock)

    def test_bad_graph(self):
        for dep in ["absent", "ray-ascend"]:
            self.lock["ascend_target"]["device"] = [dep]
            with self.assertRaises(ValueError):
                plan(self.lock)

    def test_wrong_artifact(self):
        with self.assertRaises(ValueError):
            extract(self.lock, b"invalid")

    def test_mixed_evidence(self):
        for key, value in [("commit", "0"*40), ("versions", {}), ("nodes", 1),
                           ("success", 31), ("returned", False), ("stale_rejected", False),
                           ("shadow", "accept"), ("promote", True), ("score", 1)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(self.lock, dict(self.e, **{key: value}))

    def test_unequal_calls(self):
        self.e["totals"]["fresh_first"]["calls"] += 1
        with self.assertRaises(ValueError):
            check(self.lock, self.e)
