"""Combine the training slot, monitoring fault, assistant and invoice in one run."""
import os
from blackout_live import run
from order_flow import OrderFlow
from order_review import audit

if __name__ == "__main__":
    key = os.environ["ORDER_RUN"]
    run(OrderFlow(key),lambda data,sha: audit(data,sha,key),"/tmp/order.json")
