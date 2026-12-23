"""Read only the two artifact names in this workflow run before fetching the seal."""
import json
import os
from pathlib import Path
import subprocess
import time
from relay_contract import stamp


def wait():
    endpoint = f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}/artifacts"
    started = stamp()
    polls = 0
    while time.monotonic_ns()-started[0]<210_000_000_000:
        polls += 1
        call = subprocess.run(["gh","api",endpoint],capture_output=True,timeout=20)
        if call.returncode==0:
            available = {a["name"] for a in json.loads(call.stdout)["artifacts"] if not a["expired"]}
            if {"closed","progress"} <= available:
                Path("out/wait.json").write_text(json.dumps(dict(started=started,seen=stamp(),polls=polls)))
                return
        time.sleep(3)
    raise TimeoutError("source has not published the closed handoff")


if __name__=="__main__":
    wait()
