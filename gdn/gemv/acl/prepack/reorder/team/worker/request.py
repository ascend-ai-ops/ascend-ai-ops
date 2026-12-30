# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Exercise a native CPU worker with two local, scheduled Qwen3.5 requests."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

REV = "82b186332050086d6d5abc711168eef352d83d9a"
CONFIG = dict(
    architectures=["Qwen3_5ForCausalLM"], model_type="qwen3_5_text",
    num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
    hidden_size=2560, intermediate_size=9216, hidden_act="silu",
    num_attention_heads=16, num_key_value_heads=4, head_dim=256,
    linear_num_key_heads=16, linear_num_value_heads=32,
    linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
    rope_parameters=dict(rope_type="default", rope_theta=1000000.0, partial_rotary_factor=0.25),
    dtype="bfloat16", max_position_embeddings=4096, tie_word_embeddings=False,
    vocab_size=4096, bos_token_id=1, eos_token_id=2, pad_token_id=0,
)
PROJECTIONS = (("gate_up_proj", 2560, 18432), ("down_proj", 9216, 2560))
PROMPTS = (list(range(32, 96)), list(range(128, 192)))


def offline():
    # Called in the driver before importing torch or vLLM. Spawned children inherit it.
    os.environ.update(
        VLLM_TARGET_DEVICE="cpu", VLLM_PLUGINS="", VLLM_USE_MODELSCOPE="0",
        VLLM_ENABLE_V1_MULTIPROCESSING="1", VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_CPU_OMP_THREADS_BIND="auto", OMP_DYNAMIC="FALSE", OMP_WAIT_POLICY="PASSIVE",
        VLLM_ALLOW_INSECURE_SERIALIZATION="0", VLLM_HOST_IP="127.0.0.1", GLOO_SOCKET_IFNAME="lo",
        VLLM_DO_NOT_TRACK="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1",
        OTEL_SDK_DISABLED="true", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
    )
    for key in ("VLLM_CPU_NUM_OF_RESERVED_CPU", "VLLM_CPU_KVCACHE_SPACE", "VLLM_CPU_SIM_MULTI_NUMA"):
        os.environ.pop(key, None)
    if importlib.util.find_spec("anthropic") is not None:
        raise RuntimeError("an isolated CPU environment without the Anthropic SDK is required")


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    config = root / "config.json"
    if config.is_symlink() or any(p != config for p in root.iterdir()):
        raise ValueError("use a dedicated empty model directory")
    if not config.exists():
        with config.open("x") as f:
            json.dump(CONFIG, f, indent=2)
    elif json.loads(config.read_text()) != CONFIG:
        raise ValueError("unexpected model configuration")


def trace_projection(layer, name, projection, trace, ids):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    def digest(tensor):
        assert tensor.device.type == "cpu" and tensor.dtype == torch.bfloat16
        assert tensor.isfinite().all() and tensor.count_nonzero()
        return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).numpy()).hexdigest()

    class Capture(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func is torch.ops._C.onednn_mm.default:
                self.calls.append(args)
            return result

    mode = Capture()

    def start(module, inputs):
        mode.calls = []
        mode.__enter__()

    def finish(module, inputs, output):
        mode.__exit__(None, None, None)
        if output is None:  # preserve the original exception when forward failed
            return
        if len(mode.calls) != 1:
            raise RuntimeError(f"layer {layer} {name} dispatched {len(mode.calls)} oneDNN calls")
        y, x, bias, handle = mode.calls.pop()
        returned = output[0] if isinstance(output, tuple) else output
        assert bias is None and handle.item() and x.ndim == y.ndim == 2
        assert x.data_ptr() == inputs[0].data_ptr() and x.shape == inputs[0].shape
        assert y.data_ptr() == returned.data_ptr() and y.shape == returned.shape
        assert x.shape[0] == y.shape[0] and x.is_contiguous() and y.is_contiguous()
        trace["events"].append(dict(
            forward=len(trace["forwards"]) - 1, layer=layer, projection=name,
            m=x.shape[0], k=x.shape[1], n=y.shape[1], handler=ids.setdefault(handle.item(), len(ids)),
            kernel="_C::onednn_mm", dtype="bfloat16", input=digest(x), output=digest(y),
        ))

    return [projection.register_forward_pre_hook(start),
            projection.register_forward_hook(finish, always_call=True)]


class ArmWorkerTrace:
    """Only named control messages cross the worker boundary."""

    def start_arm_projection_trace(self):
        import torch
        import vllm
        from vllm import _cpu_ops
        from vllm.platforms import current_platform

        model = self.get_model()
        assert current_platform.is_cpu() and self.parallel_config.tensor_parallel_size == 1
        assert type(model).__name__ == "Qwen3_5ForCausalLM" and len(model.model.layers) == 2
        assert torch.__version__ == "2.14.0+cpu" and platform.machine() == "aarch64"
        assert _cpu_ops._supports_onednn and _cpu_ops.is_onednn_acl_supported()
        assert torch._C._dispatch_has_kernel_for_dispatch_key("_C::onednn_mm", "CPU")
        # ISA variants register under the same torch.ops namespace. Inspect the
        # worker's actual mapping instead of assuming a filename from the host.
        package = Path(vllm.__file__).resolve().parent
        loaded = {Path(line.split()[-1]) for line in Path("/proc/self/maps").read_text().splitlines()
                  if "/vllm/_C" in line and line.endswith(".so")}
        extension, = [p for p in loaded if p.parent == package and p.name.startswith(("_C.", "_C_SVE"))]
        with extension.open("rb") as f:
            fingerprint = hashlib.file_digest(f, "sha256").hexdigest()
        worker = dict(arch=platform.machine(), torch=str(torch.__version__), acl=True,
                      runner=type(self.model_runner).__name__, model=type(model).__name__,
                      extension=extension.name, sha256=fingerprint, threads=torch.get_num_threads(),
                      omp=os.environ.get("OMP_NUM_THREADS"), affinity=os.environ.get("GOMP_CPU_AFFINITY"))
        assert worker["threads"] == 3 and worker["omp"] == "3", worker
        trace = self._arm_trace = dict(worker=worker, events=[], forwards=[])

        def record_inputs(module, args, kwargs):
            trace["forwards"].append(dict(
                input_ids=kwargs["input_ids"].tolist(), positions=kwargs["positions"].tolist()))

        hooks = self._arm_hooks = [model.register_forward_pre_hook(record_inputs, with_kwargs=True)]
        ids = {}
        for i, layer in enumerate(model.model.layers):
            for name, _, _ in PROJECTIONS:
                projection = getattr(layer.mlp, name)
                assert projection.tp_size == 1 and projection.weight.numel() == 0
                hooks.extend(trace_projection(i, name, projection, trace, ids))
        return worker["runner"]

    def finish_arm_projection_trace(self):
        for hook in self._arm_hooks:
            hook.remove()
        del self._arm_hooks
        trace = self._arm_trace
        del self._arm_trace
        return trace


def verify(trace, requests):
    assert trace["forwards"] == [
        dict(input_ids=PROMPTS[0], positions=list(range(64))),
        dict(input_ids=requests[0]["token_ids"][:1], positions=[64]),
        dict(input_ids=PROMPTS[1], positions=list(range(64))),
    ], trace["forwards"]
    expected = [(step, layer, name, m, k, n, layer * 2 + j)
                for step, m in enumerate((64, 1, 64)) for layer in range(2)
                for j, (name, k, n) in enumerate(PROJECTIONS)]
    observed = [(e["forward"], e["layer"], e["projection"], e["m"], e["k"], e["n"], e["handler"])
                for e in trace["events"]]
    assert observed == expected, observed


def run(root):
    import vllm
    from vllm import LLM, SamplingParams

    source = Path(vllm.__file__).resolve().parents[1]
    if (source / ".git").exists():
        assert subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip() == REV
    llm = LLM(
        model=str(root), load_format="dummy", generation_config="vllm",
        skip_tokenizer_init=True, trust_remote_code=False, dtype="bfloat16",
        tensor_parallel_size=1, pipeline_parallel_size=1, enforce_eager=True,
        max_num_seqs=1, max_model_len=128, max_num_batched_tokens=128,
        kv_cache_memory_bytes=256 << 20, enable_prefix_caching=False,
        worker_extension_cls="request.ArmWorkerTrace", kernel_config={"enable_jit_warmup": False},
        seed=42, disable_log_stats=True,
    )
    try:
        runner, = llm.collective_rpc("start_arm_projection_trace")
        requests = []
        for prompt, limit in zip(PROMPTS, (2, 1), strict=True):
            sampling = SamplingParams(temperature=0, max_tokens=limit, ignore_eos=True, detokenize=False)
            output, = llm.generate({"prompt_token_ids": prompt.copy()}, sampling, use_tqdm=False)
            completion, = output.outputs
            tokens = list(completion.token_ids)
            assert output.finished and output.prompt_token_ids == prompt
            assert len(tokens) == limit and all(0 <= t < CONFIG["vocab_size"] for t in tokens)
            requests.append(dict(prompt_tokens=len(prompt), token_ids=tokens))
        trace, = llm.collective_rpc("finish_arm_projection_trace")
        assert runner == trace["worker"]["runner"]
        verify(trace, requests)
        return dict(status="verified", vllm=REV, config=CONFIG, requests=requests, **trace)
    finally:
        llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("request verification requires Python assertions")
    model_dir, result = (Path(p).resolve() for p in sys.argv[1:])
    if result.is_relative_to(model_dir):
        raise ValueError("keep the result outside the dedicated model directory")
    result.parent.mkdir(parents=True, exist_ok=True)
    offline()
    prepare(model_dir)
    try:
        report = run(model_dir)
    except Exception as exc:
        result.write_text(json.dumps(dict(status="failed", error=type(exc).__name__)) + "\n")
        raise
    result.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["status"], report["worker"], report["requests"], flush=True)
