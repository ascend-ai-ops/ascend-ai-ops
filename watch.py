"""Explicit public GitHub metadata audit. No tokens, redirects, checkout or dispatch."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPSConnection, HTTPException
import json
import re

import upstreams
from control import plan, read
from portfolio import COMPANIONS, OWNER


def get(path):
    connection = HTTPSConnection("api.github.com", timeout=15)
    try:
        connection.request("GET", path, headers={"User-Agent": "ascend-ai-ops-read-only"})
        response = connection.getresponse()
        if response.status != 200:
            raise OSError(f"GitHub HTTP {response.status}")
        return json.loads(response.read(1_000_000))
    finally:
        connection.close()


def probe(name, pin, fetch):
    base = f"/repos/{OWNER}/{name}"
    try:
        info = fetch(base)
        if (info["id"] != pin["github_id"] or info["full_name"] != f"{OWNER}/{name}"
                or info["visibility"] != "public" or info["default_branch"] != pin["branch"]
                or info["archived"] is not False or info["disabled"] is not False
                or info["fork"] is not ("upstream" in pin)
                or info.get("parent", {}).get("full_name") != pin.get("upstream")):
            return {"status": "identity-or-policy-change"}
        ref = fetch(base + "/git/ref/heads/main")
        sha = ref["object"]["sha"]
        if (ref["ref"] != "refs/heads/main" or ref["object"]["type"] != "commit"
                or not re.fullmatch("[0-9a-f]{40}", sha) or sha == "0" * 40):
            raise ValueError("malformed ref")
        root = fetch(base + "/git/trees/" + sha)
        if root["truncated"] is not False or not isinstance(root["tree"], list) or not root["tree"]:
            raise ValueError("no complete root")
        if any(item["path"] == "PAUSE" for item in root["tree"]):
            return {"status": "paused"}
        return {"status": "pinned" if pin["commit"] == sha else "changed", "head": sha}
    except (OSError, HTTPException, KeyError, TypeError, ValueError, AttributeError):
        return {"status": "unknown"}


def audit(lock, names=(), fetch=get):
    """No private repositories, even if a local lock or CLI is edited."""
    plan(lock)
    selected = sorted(set(names) if names else COMPANIONS)
    if not set(selected) <= COMPANIONS.keys():
        raise ValueError("only public companions can be observed")
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = dict(zip(selected, pool.map(
            lambda name: probe(name, lock["repositories"][name], fetch), selected)))
    changed = [n for n in selected if results[n]["status"] == "changed"]
    missing = [n for n in selected if results[n]["status"] not in ("pinned", "changed")]
    return {"repositories": results, "unresolved": missing, "release": False,
            "review": plan(lock, repositories=changed) if changed else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--repo", action="append", choices=sorted(COMPANIONS), default=[])
    scope.add_argument("--upstream", action="append", choices=sorted(upstreams.TRUSTED), default=[])
    scope.add_argument("--track", choices=(upstreams.OPERATIONS, upstreams.TUNING))
    args = parser.parse_args()
    if args.upstream or args.track:
        public = upstreams.catalog()
        names = args.upstream or [n for n, p in public.items() if p["track"] == args.track]
        report = upstreams.observe(public, names, get)
    else:
        report = audit(read(), args.repo)
    print(json.dumps(report, indent=2))
    raise SystemExit(2 if report["unresolved"] else int(report["review"] is not None))
