# SPDX-License-Identifier: Apache-2.0
"""Load only the pinned V2 metadata path and the existing input/dispatch fixture."""
from dataclasses import dataclass, field, replace
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

os.environ["TRITON_INTERPRET"] = "1"
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[4] / "single"), str(Path(sys.argv[1]) / "lib")]
from source_graph import builder, prepare, stage, torch
import run as single
from run import req, dispatch
import numpy as np

BASE = "vllm/v1/attention/backend.py"
COMMON = "vllm_ascend/attention/utils.py"
HYBRID = "vllm/v1/worker/gpu/model_states/mamba_hybrid.py"
ASCEND = "vllm_ascend/worker/v2/model_states/mamba_hybrid.py"
ATTN = "vllm_ascend/worker/v2/attn_utils.py"
BLOBS = {
    BASE: "410c8b22de3de9cec344895b653ee7371eeda019",
    COMMON: "9d5003748155743266d78225c2abed8818f60425",
    HYBRID: "68402d6d00cd8b8211b11ecddfc776f8f6cc3c9c",
    ASCEND: "242ab6224f8b4289a68de42f1f8d05052806f811",
    ATTN: "60d10b33609d28c25c8920ab536027ede22adf86",
}


def runtime(apis):
    with patch.dict(dispatch.BLOBS, BLOBS):
        trees = dict(dispatch._sources(req))
    with patch.object(dispatch, "_sources", return_value=trees.items()):
        rt = dispatch._runtime(req)
    req.MODE.NONE, req.MODE.FULL = rt.CUDAGraphMode.NONE, rt.CUDAGraphMode.FULL

    class OtherBackend:
        pass

    # The two copies of the real GDN builder have separate globals for the flag.
    builders = tuple(api.AscendGDNAttentionMetadataBuilder for api in apis)
    env = dict(__name__=__name__, np=np, torch=torch, dataclass=dataclass, field=field,
               replace=replace, CUDAGraphMode=rt.CUDAGraphMode, vllm_version_is=lambda version: False,
               MambaHybridModelState=type("MambaHybridModelState", (), {}),
               AscendModelState=type("AscendModelState", (), {}), ModelSpecificAttnMetadata=object,
               GDNAttentionMetadataBuilder=builders, AscendGDNAttentionMetadataBuilder=builders,
               uses_turboquant_groups=lambda groups: False)
    for name in ("Mamba2AttentionMetadataBuilder", "ShortConvAttentionMetadataBuilder",
                 "PleShortConvAttentionMetadataBuilder", "AscendDSAMetadataBuilder",
                 "AscendDSAV41MetadataBuilder", "AscendSFAMetadataBuilder", "QSAMetadataBuilder"):
        env[name] = OtherBackend

    def load(path, *names, methods=()):
        nodes = dispatch._select(trees[path], *names)
        if methods:
            cls = nodes[0]
            cls.body = dispatch._select(cls, *methods)
        req.extract(path, nodes, env)

    load(BASE, "CommonAttentionMetadata")
    load(COMMON, "AscendCommonAttentionMetadata")
    load(dispatch.UTILS, "AttentionGroup", "groups_with_metadata_builders")
    load(HYBRID, "MambaHybridAttnMetadata")
    load(ATTN, "build_attn_metadata")
    load(ASCEND, "AscendMambaHybridModelState", "_partition_gdn_groups",
         methods=("mamba_prefix_caching", "_get_aligned_state_index_views", "_get_mamba_group_info",
                  "_ensure_align_ctx", "_build_attn_metadata_for_batch", "prepare_attn"))
    return rt, NS(**env)


def worker(root, rt):
    classes, buffers = single.variants(root)
    _, (cls, module) = prepare.workers(root, req, classes["single"])
    runner = req.worker(cls, buffers)
    runner.input_buffers = buffers(4, 2048, runner.device)
    cfg = runner.vllm_config
    cfg.scheduler_config.max_num_seqs = runner.max_num_reqs
    cfg.scheduler_config.max_num_batched_tokens = runner.max_num_tokens = 2048
    cfg.model_config.max_model_len = prepare.MODEL_LEN
    cfg.parallel_config = runner.parallel_config
    cfg.parallel_config.tensor_parallel_size = cfg.parallel_config.data_parallel_size = 1
    cfg.speculative_config = None
    cfg.num_speculative_tokens = cfg.num_scheduled_spec_tokens = 0
    cfg.compilation_config = runner.compilation_config = NS(
        cudagraph_mode=rt.CUDAGraphMode.FULL_DECODE_ONLY, prefill_cudagraph_capture_token_sizes=[],
        max_cudagraph_capture_size=4, max_decode_cudagraph_capture_tokens=4)
    runner.dp_size, runner.dp_rank = 1, 0
    runner.lora_config = runner.ubatch_runner = runner.update_stream = None
    runner.is_encoder_decoder = runner._target_uses_flashmla = False
    pool = runner.req_states
    pool.prefill_len.gpu = pool.prefill_len.gpu[:4]
    pool.prefill_len.np = pool.prefill_len.gpu.numpy()
    pool.all_token_ids.gpu = torch.zeros((4, prepare.MODEL_LEN), dtype=torch.int32)
    pool.last_sampled_tokens = torch.arange(4, dtype=torch.int64).view(4, 1) + 8000
    pool.draft_tokens = torch.zeros((4, 0), dtype=torch.int64)
    runner.block_tables = prepare.tables(module[0], 2048)
    return runner, module


def select(rt, runner, rows, prior):
    class DispatchRunner(rt.NPUModelRunner):
        def __getattr__(self, name):
            return getattr(runner, name)

    cfg, pool = runner.vllm_config, runner.req_states
    cfg.compilation_config.decode_cudagraph_capture_request_sizes = [rows]
    manager = runner.cudagraph_manager = rt.ModelAclGraphManager(
        cfg, runner.device, cfg.compilation_config.cudagraph_mode,
        rt.get_decode_cudagraph_query_lens(cfg, runner.decode_query_len), runner)
    only, = manager._capture_descs[rt.CUDAGraphMode.FULL]
    manager._graphs_captured = True
    pool.num_computed_tokens_np[req.ROW] = pool.num_computed_tokens.gpu[req.ROW] = prior
    pool.num_computed_prefill_tokens = np.minimum(pool.num_computed_tokens_np, pool.prefill_len.np)
    sched = rt.SchedulerOutput.make_empty()
    sched.num_scheduled_tokens = {"r2": 1}
    sched.total_num_scheduled_tokens = 1
    batch, desc, sync, uniform, _ = rt.select_batch(DispatchRunner(), sched)
    assert sync is None and desc is only and uniform == desc.uniform_token_count == 1
    assert desc.num_reqs == desc.num_tokens == rows and not batch.has_prefill
    return sched, batch, desc
