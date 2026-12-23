"""Combine the training slot, monitoring fault, assistant and invoice in one run."""
import os
from blackout_live import Monitor, run
from order_planning import LiveOrder
from order_review import audit

if __name__ == "__main__":
    key = os.environ["ORDER_RUN"]
    factory = Monitor
    if os.environ.get("ORDER_OUTAGE")=="1":
        from outage_live import Outage
        factory = Outage
    run(LiveOrder(key),lambda data,sha: audit(data,sha,key),"/tmp/order.json",factory)
