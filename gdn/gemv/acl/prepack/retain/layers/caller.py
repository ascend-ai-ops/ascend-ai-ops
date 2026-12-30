# SPDX-License-Identifier: Apache-2.0
"""Isolate the pinned eager TP1 MLP caller without importing a full vLLM worker."""
import __future__
import enum
from functools import partial
import platform
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import fixture


def load(root):
    # The repository revision is checked by build_ops and again before loading.
    # Keep original function bodies, including the attribute probe and fallback.
    def lines(path, first, last):
        return "\n".join((root / "vllm" / path).read_text().splitlines()[first-1:last]) + "\n"

    def run(code, module):
        exec(compile(code, module.__name__, "exec", flags=__future__.annotations.compiler_flag),
             vars(module))

    ops = ModuleType("vllm._cpu_ops")
    ops.torch = torch
    run(lines("_cpu_ops.py", 879, 922), ops)
    assert ops._supports_onednn, "upstream _supports_onednn probe missed registration"
    assert ops.is_onednn_acl_supported() == (platform.machine() == "aarch64")

    utils = ModuleType("vllm.model_executor.layers.utils")
    # No user configuration, LoRA, quantizer, distributed worker or Zen plugin.
    vars(utils).update(torch=torch, nn=nn, F=F, partial=partial, enum=enum, platform=platform,
                       cpu_ops=ops, envs=SimpleNamespace(VLLM_BATCH_INVARIANT=False),
                       logger=SimpleNamespace(debug_once=print, warning_once=print),
                       LinearMethodBase=object, QuantizedActivation=(),
                       get_current_vllm_config_or_none=lambda: None,
                       get_input_quant_key=lambda layer: None, maybe_humming_act_quant=lambda *args: None)
    p = "platforms/interface.py"
    run(lines(p, 77, 96) + "class CpuPlatform:\n" + lines("platforms/cpu.py", 120, 120)
        + lines(p, 210, 211) + lines(p, 219, 220) + lines(p, 226, 227) + lines(p, 1291, 1309)
        + "current_platform = CpuPlatform()\n", utils)
    layer = "model_executor/layers/"
    linear = layer + "linear.py"
    run(lines(layer + "utils.py", 755, 973) + lines(linear, 170, 254), utils)

    class Projection(nn.Module):
        """Only replace weight loading and the TP1 group with deterministic CPU fixtures."""
        def __init__(self, k, n, bias, quant_config, prefix, disable_tp, reduce_results=True):
            super().__init__()
            assert not bias and quant_config is None and not disable_tp
            self.tp_size, self.tp_rank = 1, 0
            self.return_bias = self.input_is_parallel = True
            self.gather_output = self.skip_bias_add = False
            self.bias, self.reduce_results = None, reduce_results
            self.quant_method = utils.UnquantizedLinearMethod()
            gate = isinstance(n, list)
            index = int(prefix.split(".")[1])
            assert (n, k) == (([9216, 9216], 2560) if gate else (2560, 9216))
            seed = (31 if gate else 32) + index * 2
            weight = fixture.samples((sum(n) if gate else n, k), seed, 15, 512 if gate else 1024)
            self.weight = nn.Parameter(weight, requires_grad=False)

    utils.Projection = Projection
    run("class MergedColumnParallelLinear(Projection):\n" + lines(linear, 627, 646)
        + "class RowParallelLinear(Projection):\n" + lines(linear, 1833, 1860)
        + "class SiluAndMul(nn.Module):\n" + lines(layer + "activation.py", 140, 159)
        + "    forward = forward_cpu\n"
        + lines(layer + "fusion/fused_act_quant.py", 306, 324)
        + lines("model_executor/models/qwen3_moe.py", 86, 133), utils)
    result = []
    with patch.dict(sys.modules, {utils.__name__: utils}):
        for i in range(2):
            mlp = utils.Qwen3MoeMLP(2560, 9216, "silu", prefix=f"layers.{i}.mlp")
            for projection in (mlp.gate_up_proj, mlp.down_proj):
                assert projection.weight.dtype == torch.bfloat16 and projection.weight.is_contiguous()
                projection.quant_method.process_weights_after_loading(projection)
                assert projection.weight.numel() == 0, "vLLM fell back to an unpacked weight"
            result.append(mlp)
    return result
