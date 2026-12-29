"""Run pinned V2 request gathering and graph selection on the CPU fixture."""
import ast
import bisect
from collections import defaultdict
from dataclasses import asdict, dataclass, field
import enum
from functools import cached_property
from hashlib import sha1
from itertools import groupby, product
import subprocess
from types import SimpleNamespace as NS
from typing import NamedTuple, cast

import numpy as np
import triton


CONFIG = "vllm/config/compilation.py"
VCONFIG = "vllm/config/vllm.py"
OUTPUT = "vllm/v1/core/sched/output.py"
UTILS = "vllm/v1/worker/utils.py"
GPU = "vllm/v1/worker/gpu/model_runner.py"
GRAPH = "vllm/v1/worker/gpu/cudagraph_utils.py"
DP = "vllm/v1/worker/gpu/dp_utils.py"
NPU = "vllm_ascend/worker/v2/model_runner.py"
ACL = "vllm_ascend/worker/v2/aclgraph_utils.py"
OFFLOAD = "vllm_ascend/distributed/expert_transfer/expert_offload_utils.py"
BLOBS = {
    CONFIG: "74e1245f77830eb7a6ccd5f56cf7a3819d261c06",
    VCONFIG: "99d46cfefe5f52860d2b253f01815eec99e6fb4c",
    OUTPUT: "67d17d367a3833c388a8ca350571658d1fb2f1b0",
    UTILS: "b4ed69e5163dc8ca4d92ac8bff102942db2508c7",
    GPU: "4998e08ddcf0616d08acba8feae4a22e501162bf",
    GRAPH: "cc019cdc90252035cf331ece45e486d4f0110655",
    DP: "906e2eed3cda86141af9ad3045ae8e6c0fbf0461",
    NPU: "7f28b78cde55ccb1a32a622bc73b6ac0cdd4c3dc",
    ACL: "be53cfb814dc3e7689ddbfbbefbfdd48d1fa17c9",
    OFFLOAD: "d1e1c5554f71605cdc47073e85827746a7a0b198",
}


def _sources(request):
    for path, expected in BLOBS.items():
        repo, rev = ("vllm-project/vllm", request.VLLM) if path.startswith("vllm/") else (
            request.ASCEND["repo"], request.ASCEND["rev"])
        url = f"https://raw.githubusercontent.com/{repo}/{rev}/{path}"
        data = subprocess.check_output(["curl", "-fsSL", "--max-time", "45", "--retry", "3", url])
        if sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != expected:
            raise ValueError(f"unexpected upstream blob for {path}")
        yield path, ast.parse(data, path)


def _select(node, *names):
    by_name = {getattr(child, "name", None): child for child in node.body}
    return [by_name[n] for n in names]


def _runtime(request):
    src = dict(_sources(request))
    env = dict(__name__=__name__, bisect=bisect, enum=enum, defaultdict=defaultdict, np=np,
               dataclass=dataclass, field=field, cached_property=cached_property, cast=cast,
               NamedTuple=NamedTuple, product=product, groupby=groupby, cdiv=triton.cdiv,
               AttentionBackendEnum=NS(FLASHMLA_MEGA_ATTN_DSV41=object()),
               get_pp_group=lambda: NS(is_first_rank=True, is_last_rank=True),
               current_platform=NS(get_global_graph_pool=lambda: None),
               is_breakable_cudagraph_enabled=lambda config: False)

    def load(path, *names):
        request.extract(path, _select(src[path], *names), env)

    def methods(path, name, *keep):
        cls, = _select(src[path], name)
        cls.body = _select(cls, *keep)
        if name == "GPUModelRunner":
            cls.bases = []  # No LoRA mixin. Preserve the child class's zero-argument super().
        request.extract(path, [cls], env)

    load(CONFIG, "CUDAGraphMode", "decode_cudagraph_capture_shapes", "decode_cudagraph_capture_max_tokens")
    config, = _select(src[VCONFIG], "VllmConfig")
    request.extract(VCONFIG, _select(config, "get_decode_cudagraph_query_lens"), env)
    load(OUTPUT, "CachedRequestData", "SchedulerOutput")
    load(UTILS, "is_uniform_query_len", "get_uniform_decode_token_count")
    load(OFFLOAD, "get_manager", "prepare_batch", "prepare_graph_capture")
    env["expert_offload"] = NS(prepare_batch=env["prepare_batch"], prepare_graph_capture=env["prepare_graph_capture"])
    load(GRAPH, "BatchExecutionDescriptor", "_is_compatible")
    methods(GRAPH, "CudaGraphManager", "__init__", "_build_lora_dispatch_map", "_resolve_effective_loras",
            "_maybe_ubatch_twin", "_init_candidates", "needs_capture", "dispatch")
    methods(GRAPH, "ModelCudaGraphManager", "__init__")
    load(ACL, "AscendGraphManagerMixin")
    methods(ACL, "ModelAclGraphManager", "__init__")
    load(DP, "dispatch_cg_and_sync_dp")
    load(GPU, "BatchReqState", "sort_batch_req_ids")

    # Keep the contiguous dispatch region including the eligibility guard and
    # the original call arguments. Admission and model execution stay outside.
    gpu, = _select(src[GPU], "GPUModelRunner")
    execute, = _select(gpu, "execute_model")
    region = [s for s in execute.body if 2000 <= s.lineno <= 2047]
    assert region[0].lineno == 2000 and region[-1].end_lineno == 2047
    dispatch, = ast.parse(
        "def select_batch(self, scheduler_output, dummy_run=False, is_profile=False, skip_attn_for_dummy_run=False):\n"
        "    return batch_req_state, batch_desc, dp_sync_state, uniform_tok_count, max_query_len"
    ).body
    dispatch.body[:0] = region
    request.extract(GPU, [dispatch], env)
    methods(GPU, "GPUModelRunner", "gather_batch_req_state")
    methods(NPU, "NPUModelRunner", "gather_batch_req_state")
    return NS(**env)


def _descriptor(desc):
    return dict(asdict(desc), cg_mode=desc.cg_mode.name)


def install(request_module):
    """Install before the first worker is created. Save the returned live report after replay."""
    rt = _runtime(request_module)
    mode = rt.CUDAGraphMode
    # All extracted preparation variants share this namespace in lengths/source.py.
    request_module.MODE.FULL, request_module.MODE.NONE = mode.FULL, mode.NONE
    report = dict(sources=BLOBS, vllm=request_module.VLLM, ascend=request_module.ASCEND["rev"],
                  config=mode.FULL_DECODE_ONLY.name, device_graph_capture=False,
                  assumed_capture_complete=True, capture_plan=[], calls=[])
    make_worker = request_module.worker

    class DispatchRunner(rt.NPUModelRunner):
        def __init__(self, worker):
            self.worker = worker

        def __getattr__(self, name):
            return getattr(self.worker, name)

    def worker(cls, buffers):
        obj = make_worker(cls, buffers)
        assert obj.max_num_reqs == 4 and obj.decode_query_len == 1 and not obj.input_buffers.use_upstream_inputs
        cfg = obj.vllm_config
        cfg.scheduler_config.max_num_seqs = obj.max_num_reqs
        cfg.model_config.max_model_len = obj.req_states.all_token_ids.gpu.shape[1]
        cfg.parallel_config = obj.parallel_config
        cfg.parallel_config.tensor_parallel_size = cfg.parallel_config.data_parallel_size = 1
        cfg.speculative_config, cfg.num_speculative_tokens = None, 0
        cfg.compilation_config = obj.compilation_config = NS(
            cudagraph_mode=mode.FULL_DECODE_ONLY, prefill_cudagraph_capture_token_sizes=[],
            decode_cudagraph_capture_request_sizes=[1, 2, 4], max_cudagraph_capture_size=4,
            max_decode_cudagraph_capture_tokens=4)
        obj.dp_size, obj.dp_rank = 1, 0
        obj.lora_config = obj.ubatch_runner = obj.update_stream = None
        obj.is_encoder_decoder = obj._target_uses_flashmla = False
        obj.req_states.prefill_len.np = obj.req_states.prefill_len.gpu.numpy()[:obj.max_num_reqs]
        manager = obj.cudagraph_manager = rt.ModelAclGraphManager(
            cfg, obj.device, cfg.compilation_config.cudagraph_mode,
            rt.get_decode_cudagraph_query_lens(cfg, obj.decode_query_len), obj)
        assert not manager._graphs_captured and manager.needs_capture()
        plan = manager._capture_descs[mode.FULL]
        assert [(d.num_reqs, d.num_tokens, d.uniform_token_count) for d in plan] == [(4, 4, 1), (2, 2, 1), (1, 1, 1)]
        report["capture_plan"] = [_descriptor(d) for d in plan]
        return obj

    def batch(obj, prior):
        pool = obj.req_states
        row = request_module.ROW
        assert pool.num_computed_tokens_np[row] == prior
        pool.num_computed_prefill_tokens = np.minimum(pool.num_computed_tokens_np, pool.prefill_len.np)
        sched = rt.SchedulerOutput.make_empty()
        n = 1 if prior else int(pool.prefill_len.np[row])
        sched.num_scheduled_tokens = {f"r{row}": n}
        sched.total_num_scheduled_tokens = n
        runner = DispatchRunner(obj)
        manager = obj.cudagraph_manager
        # This flag is the sole simulation of successful device graph capture.
        manager._graphs_captured = False
        _, cold, _, _, _ = rt.select_batch(runner, sched)
        assert cold.cg_mode == mode.NONE
        manager._graphs_captured = True
        req, desc, sync, uniform, bound = rt.select_batch(runner, sched)
        assert sync is None and req.idx_mapping_np.tolist() == [row]
        assert req.has_prefill == (prior < pool.prefill_len.np[row])
        if prior:
            assert any(desc is d for d in manager._capture_descs[mode.FULL])
            assert desc.cg_mode == mode.FULL and desc.num_tokens == desc.num_reqs == desc.uniform_token_count == 1
        else:
            assert desc.cg_mode == mode.NONE and desc.num_tokens == n and uniform is None
        report["calls"].append(dict(worker=type(obj).__name__, prior=int(prior), scheduled=sched.num_scheduled_tokens,
                                    has_prefill=req.has_prefill, decode_graph_eligible=req.decode_graph_eligible,
                                    uniform_token_count=uniform, max_query_len=bound, uncaptured=_descriptor(cold),
                                    selected=_descriptor(desc)))
        return sched, req, desc

    request_module.worker, request_module.batch = worker, batch
    return report
