"""Offline template contracts only. No exporter, PromQL engine or Grafana server."""

import json
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "observability"
JOB = 'job="ascend-ops-cpu"'
PREFIX = "ascend_ops_quota_"
ACTIVE = PREFIX + "active_leases"
COUNTERS = [PREFIX + k + "_total" for k in (
    "charged_commands", "retry_commands", "reclaimed_leases", "interrupted_leases"
)]


def load(name):
    return json.loads((ASSETS / name).read_text(encoding="utf-8"))


class ObservabilityTests(unittest.TestCase):
    def test_dashboard_uses_raw_series_and_preserves_missing_data(self):
        dashboard = load("grafana.json")
        source, = dashboard["__inputs"]
        self.assertEqual((source["name"], source["pluginId"]), ("DS_PROMETHEUS", "prometheus"))
        panels = dashboard["panels"]
        self.assertEqual(len(panels), 6)
        self.assertEqual(len({p["id"] for p in panels}), 6)
        for panel, name in zip(panels, ["up", ACTIVE] + COUNTERS):
            self.assertEqual(panel["datasource"], {"type": "prometheus", "uid": "${DS_PROMETHEUS}"})
            query, = panel["targets"]
            self.assertEqual(query["expr"], name + "{" + JOB + "}")
            labels = "{{instance}}" + (" / {{arm}} / {{tenant}}" if name in COUNTERS else "")
            self.assertEqual(query["legendFormat"], labels)
            self.assertIs(panel["fieldConfig"]["defaults"]["custom"]["spanNulls"], False)

    def test_rules_cover_each_counter_and_scope_absence_to_successful_scrapes(self):
        group, = load("prometheus.rules.yml")["groups"]
        count, alarm = group["rules"]
        expr = count["expr"]
        pattern = re.search(r'__name__=~"([^"]+)"', expr).group(1)
        for name in COUNTERS:
            self.assertRegex(name, "^" + pattern + "$")
        self.assertIsNone(re.fullmatch(pattern, ACTIVE))
        self.assertIn(JOB, expr)
        self.assertIn('arm=~"burst|alternate"', expr)
        self.assertIn('tenant=~"red|blue"', expr)
        self.assertIn("count by (job, instance, __name__, arm, tenant)", expr)
        self.assertIn("up{" + JOB + "} == 1", alarm["expr"])
        self.assertIn("unless on (job, instance)", alarm["expr"])
        self.assertIn(count["record"] + " == 16", alarm["expr"])
        self.assertIn("count by (job, instance) (" + ACTIVE + "{" + JOB + "}) == 1", alarm["expr"])

    def test_summary_reconciles_commands_with_leases(self):
        # Each arm sends four commands per lease. Interrupted and retried work
        # remains charged. The summary contains totals, not a time series.
        expected = [256, 56, 64, 26]
        summary = ROOT / "examples" / "batching-candidate.json"
        # Pinned red and blue summaries are identical across the two arms.
        per_tenant = [(64, 12, 32), (64, 16, 20)]  # charges, retries, expirations
        charged, retried, expired = (sum(column) for column in zip(*(per_tenant * 2)))
        self.assertEqual([charged, retried, charged // 4, expired // 4], expected)
        if not (ROOT / "platform.lock.json").exists() and not summary.exists():
            return  # Stand-alone copy. The meta repository requires the fixture.
        record = json.loads(summary.read_text(encoding="utf-8"))["summary"]
        box, telemetry = record["sandbox"], record["telemetry"]
        self.assertEqual(telemetry, dict(schema="cpu-prometheus/v1", scope="worker-loopback",
                         samples=17, active_samples=8, stopped=True, errors=0, final=expected))
        self.assertEqual(box["active"], 0)
        self.assertEqual([box["charged_calls"], box["retry_leases"] * 4,
                          box["reclaimed"], box["interrupted"]], expected)
        totals = record["quota"]["totals"]
        counts = [totals[a][t] for a in ("burst", "alternate") for t in ("red", "blue")]
        self.assertEqual([sum(row[k] for row in counts) for k in ("calls", "retried", "expired")],
                         [expected[0], expected[1], 4 * expected[3]])


if __name__ == "__main__":
    unittest.main()
