"""Render the public landing page's repository map from both version locks."""
from hashlib import sha256
import json
from pathlib import Path

import control
import upstreams
from portfolio import OWNER
from upstreams import catalog

START = "<!-- repository-map -->"
END = "<!-- /repository-map -->"
TEAM = {
    "ascend-serving": "已有端点接入与 Kubernetes 发布回滚 · CPU 验证",
    "ray-ascend": "调度与设备适配 · CPU 双容器已验证",
    "inference-rsi": "跨引擎实验 · 暂停",
    "RSI-Harness": "固定模型下的 Harness 训练与评测 · 脚本实验",
    "RSI-Infra": "沙箱制品 · Docker 配对验证",
    "vllm-ascend": "昇腾引擎 · 团队 fork，已核源码",
    "vllm-ascend-dispatch-ab": "图下发实验 · 旧样例版本不匹配",
}
GROUPS = {
    "指标、日志与告警": "host-metrics scrape alert-routing dashboards log-query telemetry container-metrics",
    "异构设备监控": "npu-metrics cuda-metrics rocm-metrics",
    "编排与隔离": "orchestration container-runtime vm-isolation microvm-isolation",
    "分布式调度": "scheduling ray-operator npu-scheduling",
    "推理与缓存": "inference npu-inference cpu-inference kv-transport",
    "训练与智能体": "npu-training rl-training agent-training",
    "张量框架与编译": "tensor-runtime npu-runtime compiler npu-compiler",
    "算子与内核": "npu-kernel cuda-kernel rocm-kernel attention-kernel cpu-kernel",
}


EVIDENCE = {
    "ascend-serving": ("recipient","工单接收与 Pod 替换","docs/recipient.md"),
    "ray-ascend": ("cpu-report","双节点调用计时","docs/irregular.md"),
}


def verified_trials(lock):
    records = lock["verified_trials"]
    if set(records)!=set(EVIDENCE):
        raise ValueError("trial registry")
    links = {}
    for name,(prefix,title,doc) in EVIDENCE.items():
        row = records[name]
        run = row["run"]
        if type(run) is not int or run<=0:
            raise ValueError("invalid trial run")
        raw = (control.ROOT/"examples"/f"{prefix}-{run}.json").read_bytes()
        data = json.loads(raw)
        if (sha256(raw).hexdigest()!=row["sha256"] or data["commit"]!=row["commit"]
                or str(data.get("run",run))!=str(run)):
            raise ValueError("trial evidence mismatch")
        url = f"https://github.com/{OWNER}/{name}"
        commit = row["commit"]
        links[name] = (f"[{title}]({doc}) · [{commit[:7]}]({url}/tree/{commit}) · "
                       f"[CI]({url}/actions/runs/{run})")
    return links


def render():
    lock = control.read()
    control.plan(lock)
    trials = verified_trials(lock)
    team = lock["repositories"]
    public = catalog()
    if set(team) != TEAM.keys():
        raise ValueError("missing team repository description")
    lines = [START, "## 全部仓库", "",
             f"本仓管理 **{len(team)} 个团队仓** 和 **{len(public)} 个公共上游**。"
             "仓名直达项目，短提交号指向复测基点。所有团队仓均已公开，可在 [GitHub 组织](https://github.com/ascend-ai-ops) 中浏览。",
             "", "### 团队仓", "", "| 仓库 | 职责与验证范围 | 基点 |", "|---|---|---|"]
    for name, desc in TEAM.items():
        url = f"https://github.com/{OWNER}/{name}"
        sha = team[name]["commit"]
        ref = f"[{sha[:7]}]({url}/tree/{sha})" if sha else "历史索引"
        lines.append(f"| [{name}]({url}) | {desc} | {ref} |")
    lines += ["","**跨仓专项验证**　" + "　｜　".join(trials.values()),""]
    lines += ["### 监控开发仓", "",
              "两份组织 fork 对应下方的官方上游。服务验证使用发布镜像，源码改造另行验收。", ""]
    for source, item in sorted(upstreams.OPS_FORKS.items()):
        name = item["repository"]
        sha = public[source]["commit"]
        lines.append(f"- [{name}](https://github.com/{name}) · "
                     f"[官方基线 {sha[:7]}](https://github.com/{source}/tree/{sha})")
    lines += ["", "[监控联调](observability/README.md) · [资源调度与训推实验](docs/engine-lab.md)"]
    included = []
    for track, title in (("operations", "运行管理"), ("optimization", "训推与算子优化")):
        lines += ["", "<details>", "<summary>" + title + " · 展开公共仓库</summary>", "", "### " + title, "", "| 领域 | 公共上游 |", "|---|---|"]
        for domain, roles in GROUPS.items():
            names = [name for name, p in public.items()
                     if p["role"] in roles.split() and p["track"] == track]
            if names:
                included.extend(names)
                links = " · ".join(f"[{name}](https://github.com/{name})" for name in names)
                lines.append(f"| {domain} | {links} |")
        lines += ["", "</details>"]
    if sorted(included) != sorted(public):
        raise ValueError("missing or duplicated upstream")
    lines += ["", "公共仓按提交跟踪，部署兼容性需另行验收。"
              "[公共仓版本与复测路线](docs/upstreams.md) · [团队版本与证据](docs/repositories.md) · "
              "[全部工作流](https://github.com/ascend-ai-ops/ascend-ai-ops/actions)", "", END]
    return "\n".join(lines)


def refresh(text):
    before, marker, rest = text.partition(START)
    _, close, after = rest.partition(END)
    if not marker or not close or START in rest or END in after:
        raise ValueError("expected one repository map")
    return before + render() + after


if __name__ == "__main__":
    path = Path(__file__).with_name("README.md")
    path.write_text(refresh(path.read_text(encoding="utf-8")), encoding="utf-8")
