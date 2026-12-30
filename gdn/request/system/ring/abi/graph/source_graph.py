# SPDX-License-Identifier: Apache-2.0
"""Select pinned builder paths without importing a vLLM installation or device runtime."""
import __future__
import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BOUNDED = HERE.parents[3] / "single/row/join/capacity/bounded"
sys.path.insert(0, str(BOUNDED))
import prepare

src = prepare.joined.src
torch = src.torch
PIN = json.loads((HERE / "pin.json").read_text())
BUILDER, OP, ATTENTION, UTILS, GDN, ALIGN = PIN["original"]


def stage(root, full=True):
    names = PIN["original"] if full else PIN["modified"]

    def fetch(name):
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(src._fetch(name))

    with patch.dict(src.PIN, PIN["original"]), ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, names))
    subprocess.run(["git", "apply", "--whitespace=error", HERE / "builder.patch"], cwd=root, check=True)
    for name, sha in PIN["modified"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == sha
    with patch.dict(sys.modules, {"vllm.triton_utils": NS(tl=src.tl, triton=src.triton)}):
        ops = src._module("_gdn_graph", root / OP)
        align = src._module("_gdn_align", root / ALIGN) if full else None
    return ops, align


def cpu_launch(ops):
    # Only change the device discriminator in the launch wrapper, never the JIT body.
    import types
    fn = ops.prepare_single_gdn_graph_inputs
    consts = fn.__code__.co_consts
    assert consts.count("npu") == 1
    code = fn.__code__.replace(co_consts=tuple("cpu" if x == "npu" else x for x in consts))
    return types.FunctionType(code, vars(ops))


def builder(root, ops, enabled):
    namespace = ModuleType("_gdn_graph_build" + str(enabled))
    sys.modules[namespace.__name__] = namespace
    ns = vars(namespace)
    ns.update(torch=torch, dataclass=dataclass, os=os, GDNAttentionMetadataBuilder=object,
              get_mamba_cache_mode=lambda config: config.mamba_cache_mode,
              prepare_single_gdn_graph_inputs=cpu_launch(ops))

    def select(file, names, methods=None):
        path = root / file
        nodes = []
        for node in ast.parse(path.read_bytes()).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                name = getattr(node.targets[0], "id", "")
            else:
                name = getattr(node, "name", "")
            if name in names:
                if methods and name in methods:
                    node.body = [src._select(node.body, key) for key in methods[name]]
                nodes.append(node)
        assert len(nodes) == len(names), (file, names)
        code = compile(ast.Module(nodes, type_ignores=[]), str(path), "exec",
                       flags=__future__.annotations.compiler_flag, dont_inherit=True)
        exec(code, ns)

    base = "AscendGDNAttentionMetadataBuilder"
    host = "AscendGDNHostMetadataBuilder"
    select(UTILS, ["split_decodes_and_prefills", "NULL_BLOCK_ID"])
    select(GDN, ["GDNAttentionMetadata"])
    select(ATTENTION, ["_normalize_causal_cache_indices", "_flatten_recurrent_state_indices"])
    with patch.dict(os.environ, VLLM_ASCEND_SINGLE_GDN_GRAPH_INPUTS=str(int(enabled))):
        select(BUILDER, ["_SINGLE_GDN_GRAPH_INPUTS", "_treat_single_token_prefills_with_state_as_decodes",
                         "_split_gdn_batch", "_materialize_graph_query_start_loc",
                         "_materialize_graph_request_tensor", "_build_actual_seq_lengths",
                         "GDNCausalConv1dMetadata", "GDNDecodeMetadata", base, host],
               {base: ["_get_decode_layout_key", "_pad_decode_metadata", "_attach_non_spec_decode_metadata",
                       "_attach_spec_decode_metadata", "_attach_non_spec_prefill_metadata",
                       "_build_fused_metadata", "_finalize_metadata", "build"],
                host: ["_ensure_conv_output_buffer", "_ensure_conv_index_buffers", "_build_fused_metadata",
                       "_finalize_metadata", "build"]})
    assert namespace._SINGLE_GDN_GRAPH_INPUTS == enabled and namespace.NULL_BLOCK_ID == 0
    obj = ns[host].__new__(ns[host])
    obj.use_full_cuda_graph = obj.supports_update_block_table = obj._USE_COMMON_KERNEL_METADATA = True
    obj.use_spec_decode = obj._ascend_gdn_checkpoints = False
    obj._spec_conv_indices = obj._conv_output_buffer = None
    obj.compilation_config = NS(static_forward_context={})
    obj._conv_layer_name = "gdn"
    obj.vllm_config = NS(cache_config=NS(mamba_cache_mode="align"))
    obj.decode_cudagraph_max_bs = 4
    obj.non_spec_state_indices_tensor = torch.empty(4, dtype=torch.int32)
    obj.non_spec_query_start_loc = torch.empty(5, dtype=torch.int32)
    obj.non_spec_actual_seq_lengths = torch.empty(5, dtype=torch.int32)
    return obj, namespace
