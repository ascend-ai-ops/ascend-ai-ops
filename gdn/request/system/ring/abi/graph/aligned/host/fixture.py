# SPDX-License-Identifier: Apache-2.0
"""Construct three V2 metadata calls from one archived, unpadded FULL decode."""
import ast
from collections import Counter
from dataclasses import dataclass, field, replace
import enum
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from types import MethodType, ModuleType, SimpleNamespace as NS
from unittest.mock import patch

os.environ["TRITON_INTERPRET"] = "0"
import numpy as np
import torch
from torch.overrides import TorchFunctionMode

HERE = Path(__file__).resolve().parent
ALIGNED, GRAPH, GDN = HERE.parent, HERE.parents[1], HERE.parents[6]
sys.path[:0] = [str(ALIGNED), str(GRAPH), str(GDN / "lengths"), str(GDN / "request/single")]
import dispatch
import source as req
import joined_source as joined
from joined_source import base

DEFAULT = "vllm_ascend/worker/v2/model_states/default.py"
BATCH_PINS = {name: req.PIN[name] for name in (req.BATCH, req.GPU)}
prepare = base.prepare


def staged_helpers(work):
    # Keep the old producer and model-state branch free of all new guards.
    # Apply the later observation patch only to two temporary harness files.
    folder = work / GRAPH.relative_to(GDN.parent)
    for rel in ("source_graph.py", "padded/bridge.py"):
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(GRAPH / rel, folder / rel)
    subprocess.run(["git", "apply", "--whitespace=error", ALIGNED / "fixture.patch"], cwd=work, check=True)
    module = ModuleType("joined_builder_fixture")
    module.__file__ = str(GRAPH / "source_graph.py")
    sys.modules[module.__name__] = module
    path = folder / "source_graph.py"
    exec(compile(path.read_bytes(), str(path), "exec"), vars(module))
    return folder, module


def sources():
    # Reuse the V2 class loader, without activating its interpreter or replaying
    # the scheduler. All production modules below come from the pinned projects.
    with patch.dict(dispatch.BLOBS, {dispatch.CONFIG: dispatch.BLOBS[dispatch.CONFIG]}, clear=True):
        config = dict(dispatch._sources(req))[dispatch.CONFIG]
    req.extract(dispatch.CONFIG, dispatch._select(config, "CUDAGraphMode"), globals())
    names = [name for name in joined.PIN["original"] if name not in (base.BUILDER, base.OP)]
    names += list(BATCH_PINS)
    with patch.dict(base.src.PIN, {**joined.PIN["original"], **BATCH_PINS}):
        trees = {name: ast.parse(base.src._fetch(name), name) for name in names}
    for path, name in ((req.GPU, "InputBatch"), (req.BATCH, "AscendInputBatch")):
        req.extract(path, dispatch._select(trees[path], name), globals())
    observe = GRAPH / "padded/padded.py"
    req.extract(observe, dispatch._select(ast.parse(observe.read_bytes()), "Writes", "context"), globals())
    return trees


def model_state(tree, folder, backend, hybrid):
    path = folder / "padded/bridge.py"
    selected = [n for n in ast.parse(path.read_bytes()).body if
                isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in
                {"BASE", "COMMON", "HYBRID", "ASCEND", "ATTN", "BLOBS"}
                or isinstance(n, ast.FunctionDef) and n.name == "runtime"]
    env = globals().copy()
    req.extract(path, selected, env)
    rt = NS(CUDAGraphMode=CUDAGraphMode)
    args = ([backend],) if hybrid is None else ([backend], hybrid)
    with patch.object(dispatch, "_sources", return_value=tree.items()), patch.object(dispatch, "_runtime", return_value=rt):
        _, api = env["runtime"](*args)
    cls, = dispatch._select(tree[DEFAULT], "AscendModelState")
    names = ("with_idle_dp_attn_metadata", "_check_finegrained_tp_idle_graph_step")
    req.extract(DEFAULT, dispatch._select(cls, *names), env)
    for key in names:
        setattr(api.AscendMambaHybridModelState, key, env[key])
    return api


def restore():
    prior = GRAPH / "evidence" / platform.machine() / "graph.json"
    evidence = json.loads(prior.read_text())
    step = evidence["graph"]["candidate"]["steps"][0]
    record = evidence["graph"]["candidate"]["tables"]["records"][1]
    initial = evidence["variants"]["candidate"]["request"]["steps"][0]["channel"]
    assert (record["row"], record["position"], record["page"]) == (2, 64, 3)
    assert step["position"] == record["position"] and step["state"] == [record["page"]]
    assert step["query"] == step["lengths"] == [0, 1]
    t = prepare.tables(type("Buffers", (), {}), 2048)
    t.pages[1][:, 0] = torch.tensor([2, 0, 3, 1], dtype=torch.int32)
    for src, dst in zip(t.pages, t.input_block_tables, strict=True):
        dst[0, 0] = src[record["row"], 0]
        dst[1:3].zero_()
    t.slot_mappings.fill_(-1)
    t.slot_mappings[:, 0] = torch.tensor(record["last_slots"], dtype=torch.int32)
    assert [prepare.base._hash(x) for x in t.input_block_tables] == record["tables"]
    assert prepare.base._hash(t.slot_mappings) == record["slots"]
    q = torch.tensor(step["query"], dtype=torch.int32)
    seq = torch.tensor([record["position"] + 1, 0, 0, 0], dtype=torch.int32)
    idx = torch.tensor([record["row"]], dtype=torch.int64)
    batch = AscendInputBatch(
        req_ids=["r2"], num_reqs=1, num_reqs_after_padding=1, idx_mapping=idx,
        idx_mapping_np=idx.numpy().copy(), expanded_idx_mapping=idx,
        expanded_local_pos=torch.zeros(1, dtype=torch.int32), num_scheduled_tokens=np.ones(1, dtype=np.int32),
        num_tokens=1, num_tokens_after_padding=1, num_draft_tokens=0, num_draft_tokens_per_req=None,
        query_start_loc=q, query_start_loc_np=q.numpy().copy(), seq_lens=seq[:1],
        seq_lens_np=seq.numpy().copy(), seq_lens_cpu_upper_bound=seq[:1].clone(), dcp_local_seq_lens=None,
        num_computed_tokens_np=np.array([64], np.int32), prefill_len_np=np.array([64], np.int32),
        num_computed_prefill_tokens_np=np.array([64], np.int32), is_prefilling_np=np.array([False]),
        has_prefill=False, decode_graph_eligible=True, input_ids=torch.tensor([initial], dtype=torch.int32),
        positions=torch.tensor([64]), is_padding=torch.tensor([False]), logits_indices=torch.tensor([0]),
        cu_num_logits=q.clone(), cu_num_logits_np=q.numpy().copy(), has_structured_output_reqs=False,
        prompt_lens=None, attn_state=req.STATE.DecodeOnly)
    runner = NS(block_tables=t, vllm_config=NS(num_scheduled_spec_tokens=0,
                parallel_config=NS(decode_context_parallel_size=1)))
    return NS(runner=runner, batch=batch, tables=tuple(x[:1] for x in t.input_block_tables),
              slots=t.slot_mappings[:, :1], config=NS(kv_cache_groups=[None, None], global_kv_cache_groups=None),
              prior=hashlib.sha256(prior.read_bytes()).hexdigest(), record=record, expected=step)


def routes(work):
    trees = sources()
    data = restore()
    folder, helper = staged_helpers(work)
    result = {}
    for label in ("original", "split", "joined"):
        root = work / label
        fused = label == "joined"
        loader = helper if fused else base
        ops, align = (joined if fused else base).stage(root)
        with patch.dict(os.environ, VLLM_ASCEND_JOIN_ALIGNED_GDN=str(int(fused))):
            owner, backend = loader.builder(root, ops, label != "original")
        assert backend._SINGLE_GDN_GRAPH_INPUTS == (label != "original")
        assert getattr(backend, "_JOIN_ALIGNED_GDN", False) == fused
        hybrid = ast.parse((root / joined.HYBRID).read_bytes()) if fused else None
        api = model_state(trees, folder if fused else GRAPH, backend, hybrid)
        obj = context(api, data.runner, owner, align)
        del obj.state.with_idle_dp_attn_metadata, obj.state._check_finegrained_tp_idle_graph_step
        obj.state.is_runtime_idle_dp_run = False
        assert hasattr(owner, "mamba_aligned_state_indices") and owner.mamba_aligned_state_indices is None
        kernels = {"align": align._aligned_indices_kernel}
        if fused:
            kernels = {"joined": ops._aligned_single_gdn_graph}
        elif label == "split":
            kernels["inputs"] = ops._single_gdn_graph_inputs
        args = (data.batch, CUDAGraphMode.FULL, data.tables, data.slots, [[], [obj.group]], data.config)
        result[label] = NS(label=label, obj=obj, backend=backend, kernels=kernels, args=args, data=data)
    return result
