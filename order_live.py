"""Combine the training slot, monitoring fault, assistant and invoice in one run."""
import os
from blackout_live import Monitor, run
from order_planning import LiveOrder
from order_review import audit

if __name__ == "__main__":
    key = os.environ["ORDER_RUN"]
    factory = Monitor
    stalled = os.environ.get("ORDER_OUTAGE")=="2"
    if stalled:
        from outage_live import Burst
        factory = Burst
        if os.environ.get("INFLIGHT")=="1":
            from inflight_live import Joint
            factory = Joint
    elif os.environ.get("ORDER_OUTAGE")=="1":
        from outage_live import Outage
        factory = Outage
    order = LiveOrder(key)
    order.inspect_states = factory is not Monitor
    if order.inspect_states:
        from outage_review import audit
    def review(data,sha):
        if stalled and os.environ.get("INFLIGHT")=="1":
            if os.environ.get("METER_LAYOUT"):
                from meter_review import inspect_order
                return inspect_order(data,sha,key,os.environ["METER_LAYOUT"])
            from inflight_review import audit as check_order
            return check_order(data,sha,key,os.environ.get("STOP_PATH") or None)
        return audit(data,sha,key,stalled=stalled)
    run(order,review,"/tmp/order.json",factory)
