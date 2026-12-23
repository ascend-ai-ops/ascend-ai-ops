import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from budget_failover import receipt_trial
from observability import site_monitor


class Preconditions(unittest.TestCase):
    def test_no_settlement_for_wrong_fault_boundary(self):
        examples = Path(__file__).with_name("examples")
        windows = json.loads((examples/"journey-51321754395.json").read_bytes())["journey"]["attempts"]
        receipt_trial(windows[2])
        for event in (windows[1],windows[4],windows[5],None):
            with self.assertRaisesRegex(RuntimeError,"requires a dispatched read") as fault:
                receipt_trial(event)
            if event:
                self.assertIn(event["last"]["decision"]["reason"],str(fault.exception))
                self.assertNotIn("grants",str(fault.exception))

    def test_fresh_query_does_not_suppress_failed_scrape(self):
        def sample(t):
            return [dict(value=[t,str(t)])]
        outage = [{"metric":{"__name__":"up"},"value":[1.1,"0"]}]
        with TemporaryDirectory() as home,patch.object(site_monitor,"ACTIVE",Path(home)/"point"), \
             patch.object(site_monitor.time,"time",side_effect=[1.,1.02,1.0998,1.1]), \
             patch.object(site_monitor.time,"sleep"), \
             patch.object(site_monitor,"vector",side_effect=[sample(1.),sample(1.1),sample(1.1),outage]) as query:
            self.assertEqual(site_monitor.collect(None),dict(issued=1.,scraped=1.1,at=1.1,rows=outage))
            self.assertEqual(query.call_count,4)
