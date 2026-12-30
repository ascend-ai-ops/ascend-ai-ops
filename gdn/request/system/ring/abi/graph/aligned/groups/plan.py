# SPDX-License-Identifier: Apache-2.0
"""Run the pinned upstream KV planner for the Qwen3.5-4B text decoder."""
import __future__
from abc import ABC
import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from enum import IntEnum, StrEnum, unique
from hashlib import sha1
import json
from math import prod
import subprocess
import sys
from types import ModuleType, SimpleNamespace as NS
from typing import cast
from unittest.mock import patch

import torch

VLLM = "82b186332050086d6d5abc711168eef352d83d9a"
MODEL = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
CONFIG = "Qwen/Qwen3.5-4B"
INTERFACE = "vllm/v1/kv_cache_interface.py"
MANAGERS = "vllm/v1/core/single_type_kv_cache_manager.py"
PLANNER = "vllm/v1/core/kv_cache_planning.py"
UTILS = "vllm/v1/core/kv_cache_utils.py"
MAMBA = "vllm/v1/worker/mamba_utils.py"
HISPARSE = "vllm/v1/hisparse/layout.py"
MATH = "vllm/utils/math_utils.py"
BLOBS = {
    CONFIG: "557d961b205319c6a7da5f757f565b69b3967b7d",
    INTERFACE: "ae9d67c19a1493164bf1cc6ea2c2962b66530f6b",
    MANAGERS: "96fe5111c753e95d2997971bb80f9705b615336f",
    PLANNER: "e414746b4b2022480045a9cdf31a305ce1db6b41",
    UTILS: "04b5d76340b022a25086b7258c299c8fbdb1fd6f",
    MAMBA: "16d6298c472285ce48135125620caab6b8627bf4",
    HISPARSE: "22524ad47af3a982210f5e6da2dd8235e95e2402",
    MATH: "54b4fd8059e74ff33c4e61fc17cd8b8e8f5348ac",
}


def _fetch(path):
    url = (f"https://huggingface.co/{CONFIG}/raw/{MODEL}/config.json" if path == CONFIG else
           f"https://raw.githubusercontent.com/vllm-project/vllm/{VLLM}/{path}")
    # Public GET only. Ignore curlrc and proxies, never follow redirects.
    raw = subprocess.check_output(["curl", "-q", "-fsS", "--noproxy", "*", "--max-time", "35",
                                   "--retry", "2", "--max-filesize", "1048576", url])
    blob = sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if blob != BLOBS[path]:
        raise ValueError(f"unexpected git blob for {path}: {blob}")
    return path, raw


def _load(api, data):
    # Run original declarations without loading vLLM's engine or device stack.
    # The backend label is an opaque field in the spec for this single model.
    env = vars(api)
    env.update(ABC=ABC, dataclass=dataclass, field=field, replace=replace, cast=cast, prod=prod,
               IntEnum=IntEnum, StrEnum=StrEnum, unique=unique, torch=torch, get_dtype_size=lambda t: t.itemsize,
               MambaAttentionBackendEnum=NS(MAMBA2="MAMBA2", GDN_ATTN="GDN_ATTN"))

    def select(path, *names, members=None):
        nodes = []
        for node in ast.parse(data[path], path).body:
            if getattr(node, "name", None) not in names:
                continue
            if members:
                keep = members[node.name]
                node.body = [x for x in node.body if getattr(x, "name", None) in keep or
                             isinstance(x, ast.AnnAssign) and x.target.id in keep]
                assert len(node.body) == len(keep)
            nodes.append(node)
        assert len(nodes) == len(names)
        exec(compile(ast.Module(nodes, type_ignores=[]), path, "exec",
                     flags=__future__.annotations.compiler_flag, dont_inherit=True), env)

    select(MATH, "cdiv", "round_up")
    select(INTERFACE, "KVQuantMode", "KVHeadSlotLayout", "ManagerConfig", "KVCacheSpec", "ComponentSpec",
           "MultiComponentSpec", "AttentionSpec", "MLAAttentionSpec", "HiddenStateCacheSpec", "MambaSpec",
           "KVCacheGroupRole", "KVCacheLayerConfig", "KVCacheGroup")
    managers = {
        "SingleTypeKVCacheManager": {"Params", "config", "layer_config", "can_share_block_table", "uses_slot_mapping"},
        "FullAttentionManager": {"supports_fine_grained_hash_lookup"},
        "MambaManager": {"Params", "can_share_block_table"},
    }
    select(MANAGERS, *managers, members=managers)
    select(HISPARSE, "get_hisparse_kv_cache_groups")
    select(PLANNER, "can_share_block_table", "_bucket_layers", "_get_packed_kv_cache_groups",
           "unify_kv_cache_spec_page_size", "_get_kv_cache_groups_uniform_page_size", "get_kv_cache_groups")
    select(UTILS, "is_mamba_group")
    select(MAMBA, "_get_mamba_spec_for_layer", "get_mamba_groups", "get_mamba_group_ids", "get_mamba_group_params")


def _layers(api, config, block):
    assert config["architectures"] == ["Qwen3_5ForConditionalGeneration"]
    cfg = NS(**config["text_config"])
    assert cfg.num_hidden_layers == 32 and cfg.full_attention_interval == 4
    assert cfg.layer_types == (["linear_attention"] * 3 + ["full_attention"]) * 8
    assert cfg.dtype == "bfloat16" and cfg.mamba_ssm_dtype == "float32"
    key_width = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    value_width = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    shapes = ((cfg.linear_conv_kernel_dim - 1, 2 * key_width + value_width),
              (cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim))
    state = api.MambaSpec(block_size=block, shapes=shapes, dtypes=(torch.bfloat16, torch.float32),
                          mamba_type=api.MambaAttentionBackendEnum.GDN_ATTN)
    attention = api.AttentionSpec(block_size=block, num_kv_heads=cfg.num_key_value_heads,
                                  head_size=cfg.head_dim, dtype=torch.bfloat16)
    layers = {}
    for i, kind in enumerate(cfg.layer_types):
        prefix = f"language_model.model.layers.{i}"
        if kind == "linear_attention":
            layers[prefix + ".linear_attn"] = api.MambaManager.layer_config(
                state, enable_prefix_caching=True, num_speculative_blocks=0)
        else:
            layers[prefix + ".self_attn.attn"] = api.FullAttentionManager.layer_config(attention)
    return layers


def plan():
    """Return serialized group order and state-table indices for the V2 handoff."""
    assert __debug__
    with ThreadPoolExecutor(4) as pool:
        data = dict(pool.map(_fetch, BLOBS))
    api = ModuleType("_vllm_gdn_planning")
    # is_mamba_group imports this exact class at call time.
    with patch.dict(sys.modules, {api.__name__: api, MANAGERS[:-3].replace("/", "."): api}):
        _load(api, data)
        layers = _layers(api, json.loads(data[CONFIG]), 128)
        cfg = NS(scheduler_config=NS(disable_hybrid_kv_cache_manager=False),
                 attention_config=NS(hisparse_config=None),
                 cache_config=NS(get_resolved_kv_cache_layout=lambda: NS(is_block_outermost=False)))
        groups = api.get_kv_cache_groups(cfg, layers)
        cache = NS(kv_cache_groups=groups)
        specs = api.get_mamba_groups(cache)
        ids = api.get_mamba_group_ids(specs)
        block, drafts = api.get_mamba_group_params(cache, ids)
        pages = {s.page_size_bytes for g in groups for s in g.kv_cache_specs.values()}
        assert len(pages) == len(specs) == 1 and len(ids) == 3 and len(groups) == 4
        assert (block, drafts) == (128, 0)
        assert all(len(g.layer_names) == 8 and g.uses_slot_mapping for g in groups)
        assert {name for g in groups for name in g.layer_names} == set(layers)
        kinds = {api.MambaManager: "gdn", api.FullAttentionManager: "attention"}
        result = [dict(kind=kinds[g.manager_cls], layers=g.layer_names) for g in groups]
        assert ids == [i for i, g in enumerate(result) if g["kind"] == "gdn"]
        return dict(groups=result, gdn_ids=ids, block_size=block, state_slots=1 + drafts,
                    page_bytes=pages.pop(), model=CONFIG, model_revision=MODEL,
                    vllm=VLLM, blobs=BLOBS.copy())
