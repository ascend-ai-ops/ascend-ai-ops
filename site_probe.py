"""Linux lab probe. No tenant IDs, addresses, serials or raw mount options leave the process."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import time


def read_site(root=Path("/"),sysfs=Path("/sys"),mounts=Path("/proc/self/mountinfo")):
    started=time.monotonic_ns()
    st=os.stat(root)
    fs=os.statvfs(root)
    device=f"{os.major(st.st_dev)}:{os.minor(st.st_dev)}"
    kinds=[line.split(" - ",1)[1].split()[0] for line in mounts.read_text().splitlines()
           if line.split()[2]==device and line.split()[4]=="/"]
    if len(kinds)!=1:
        raise ValueError("ambiguous root")
    net=Counter()
    for port in (sysfs/"class/net").iterdir():
        net[(port/"operstate").read_text().strip()]+=1
    blocks=Counter()
    for disk in (sysfs/"block").iterdir():
        kind="virtual" if "/virtual/" in str(disk.resolve()) else "other"
        blocks[kind]+=1
    linked=(sysfs/"dev/block"/device).exists()
    return dict(root_type=kinds[0],available_bytes=fs.f_bavail*fs.f_frsize,
                available_inodes=fs.f_favail,interfaces=dict(net),block_inventory=dict(blocks),
                root_block_link=linked,elapsed_ns=time.monotonic_ns()-started,
                mapping="unverified",mode="hold",write_allowed=False)


def dispatch_inputs(run, revision):
    """Read only the launch file and this container's cgroup v2 limits."""
    path = Path("/lab/admission.json")
    raw = path.read_bytes()
    site = json.loads(raw)
    digest = sha256(raw).hexdigest()
    boot = sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest()
    if not (os.statvfs(path).f_flag & os.ST_RDONLY and digest == os.environ["OPS_ADMISSION_SHA256"]
            and (site["run"], site["revision"], site["boot"]) == (run, revision, boot)):
        raise PermissionError("wrong or writable site admission")
    group = Path("/sys/fs/cgroup")
    try:
        quota, period = map(int, (group/"cpu.max").read_text().split())
    except (OSError, ValueError):
        quota = period = None
    try:
        memory = int((group/"memory.max").read_text())
    except (OSError, ValueError):
        memory = None
    limits = dict(affinity_cpus=len(os.sched_getaffinity(0)), quota_us=quota,
                  period_us=period, memory_bytes=memory)
    return site, digest, limits


def dispatch_boundary(site, digest, limits, slots, free, protected, returning):
    """Intersect the confirmed Ray vector with the lab envelope, never the serving fixture."""
    if (site["mapping"] != "unverified" or site["mode"] != "hold" or site["write_allowed"] is not False
            or set(limits) != {"affinity_cpus", "quota_us", "period_us", "memory_bytes"}
            or not all(type(v) is int and v > 0 for v in (limits["affinity_cpus"], site["cpus"], site["available_ram"]))
            or any(v is not None and (type(v) is not int or v <= 0) for v in limits.values())
            or not 0 < protected <= free <= slots or returning < 0):
        raise ValueError("invalid operator site or limits")
    # With unreadable limits, keep serving without lending capacity. Review still needs the readings.
    ceiling = memory = None
    if limits["quota_us"] and limits["period_us"]:
        quota = limits["quota_us"] * 1000 // limits["period_us"]
        ceiling = min(quota, 1000 * min(site["cpus"], limits["affinity_cpus"], slots))
    if limits["memory_bytes"]:
        memory = min(site["available_ram"], limits["memory_bytes"])
    occupied = slots - free
    spare = max(0, (ceiling or 0) // 1000 - occupied - protected - returning)
    # Host interface counts and root capacity cannot bind any of these targets.
    missing = dict(change_route=["network_element_path", "usable_link_gbps"],
                   move_volume=["volume_binding", "mount_binding"],
                   move_to_vm=["vm_binding"], move_to_accelerator=["accelerator_binding"])
    missing["deploy"] = ["node_binding", "device_binding", "memory_headroom", *missing["change_route"]]
    if not spare:
        missing["deploy"].append("cpu_headroom")
    # Resource eligibility is separate from authority. A plan-only candidate grants neither.
    eligible = ["retain_existing_service"] + [name for name, blockers in missing.items() if not blockers]
    missing["deploy"].append("deployment_permission")
    actions = [name for name in eligible if name == "retain_existing_service" or site["write_allowed"]]
    return dict(admission_sha256=digest, boot=site["boot"], host_cpus=site["cpus"],
                host_available_ram=site["available_ram"], container=limits, ray_cpu_slots=slots,
                occupied_slots=occupied, cpu_ceiling_milli=ceiling, spare_cpu_slots=spare,
                memory_ceiling_bytes=memory,
                blocked_by=missing, resource_eligible=eligible, allowed_actions=actions)


if __name__=="__main__":
    report=read_site()
    report["commit"]=os.environ["GITHUB_SHA"]
    print("SITE",report)
    Path("site-probe.json").write_text(json.dumps(report))
