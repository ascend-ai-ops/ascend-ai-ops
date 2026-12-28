"""Isolated, prewarmed Ascend JIT with a synchronous CPU launch target."""
import ast
import importlib.util
import sys
from types import ModuleType, SimpleNamespace as NS
import torch


def module(name, **attrs):
    item = ModuleType(name)
    item.__dict__.update(attrs)
    sys.modules[name] = item
    parent, _, attr = name.rpartition(".")
    if parent in sys.modules:
        setattr(sys.modules[parent], attr, item)
    return item


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def options(folder):
    # Isolate the actual alignment selector without importing CANN or MLIR.
    f = folder / "utils.py"
    body = [x for x in ast.parse(f.read_text()).body
            if isinstance(x, ast.Assign) and getattr(x.targets[0], "id", None) == "_DEPRECATED_NPU_OPTIONS"
            or isinstance(x, (ast.FunctionDef, ast.ClassDef)) and x.name in
            ("_InternalNPUOptionInt", "_is_internal_npu_option_value",
             "_get_deprecated_npu_options", "_remove_deprecated_npu_options")]
    env = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(f), "exec"), env)
    f = folder / "compiler.py"
    classes = {x.name: x for x in ast.parse(f.read_text()).body if isinstance(x, ast.ClassDef)}
    fn, = (x for x in classes["AscendBackend"].body if getattr(x, "name", None) == "use_alignment_specialization")
    mode, = (x.value for x in classes["NPUOptions"].body if isinstance(x, ast.AnnAssign) and x.target.id == "compile_mode")
    env["NPUOptions"] = NS(compile_mode=ast.literal_eval(mode))
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(f), "exec"), env)
    backend = type("AscendBackend", (), {"use_alignment_specialization": env[fn.name]})
    module("triton.backends.ascend.utils", _DEPRECATED_NPU_OPTIONS=env["_DEPRECATED_NPU_OPTIONS"])
    module("triton.backends.ascend.compiler", AscendBackend=backend, NPUOptions=env["NPUOptions"])
    return backend


class Compiled(NS):
    _initialization_complete = True


def load_host(root):
    # Run only in a dedicated process after TileLang has finished building.
    src = root / "triton"
    package = src / "python/triton"
    native = load("_gdn_native", root / "_gdn_native.so")
    module("triton", __path__=[])
    module("triton.runtime", __path__=[])
    module("triton.knobs", ascend=NS(compile_only=False),
           runtime=NS(debug=False, launch_enter_hook=None, launch_exit_hook=None),
           compilation=NS(instrumentation_mode=""))
    module("triton.runtime.driver", driver=NS(active=NS(get_current_device=lambda: 0, get_current_stream=lambda device: 0)))
    module("triton.runtime._async_compile")
    module("triton.runtime.cache", get_cache_key=None)
    module("triton._C", __path__=[])
    module("triton._C.libtriton", native_specialize_impl=native.native_specialize_impl,
           native_match_tensor_prefix=native.native_match_tensor_prefix, get_cache_invalidating_env_vars=None)
    for path in ("triton.tools.tensor_descriptor", "triton.experimental.gluon.amd.gfx1250",
                 "triton.experimental.gluon.nvidia.hopper"):
        module(path, TensorDescriptor=type("UnusedDescriptor", (), {}))
    module("triton.language", __path__=[], constexpr=type("UnusedConstant", (), {}))
    module("triton.language.core")
    load("triton._utils", package / "_utils.py")
    compiler = load("triton.backends", package / "backends/compiler.py")
    jit = load("triton.runtime.jit", package / "runtime/jit.py")
    sys.modules["triton.runtime"].jit = jit
    torch.npu = NS(is_current_stream_capturing=lambda: False)
    module("triton.compiler", CompiledKernel=Compiled)
    module("triton.runtime.autotuner", _autotuning_kernel=NS(get=lambda: None))
    module("triton.backends.ascend", __path__=[])
    module("triton.backends.ascend.reuse", __path__=[])
    folder = src / "third_party/ascend/backend"
    config = load("triton.backends.ascend.reuse.config", folder / "reuse/config.py")
    assert config.mode() == 0
    cls = options(folder)
    cls.supports_native_tensor_specialization = compiler.BaseBackend.supports_native_tensor_specialization
    policies = [load("triton.backends.ascend." + p, folder / (p + ".py")) for p in ("baseline", "block_batching")]
    return native, jit, cls, policies


def signature(g, y, log_a, a, b, bias, seq_len, heads, batch, beta, threshold,
              raw: "constexpr", block_h: "constexpr", block_b: "constexpr", rows, short_32: "constexpr" = False):
    raise RuntimeError("CPU target is installed in the kernel cache")


TILES = dict(raw=False, block_h=32, block_b=8, rows=1, short_32=True)
OPTS = dict(TILES, debug=False, instrumentation_mode="")


def bind(jit, cls, policy, args, launch):
    backend = cls()
    backend.target = NS(arch="Ascend910B2")
    backend._warm_binding_policy = backend.use_alignment_specialization
    fn = jit.JITFunction(signature, do_not_specialize=["seq_len", "heads", "batch", "beta", "threshold", "rows"])
    binder = jit.create_function_from_signature(fn.signature, fn.params, backend)
    kernel = Compiled(function=None, packed_metadata=None, launch_metadata=lambda *a: None, run=launch)
    handler = policy._BatchLaunchHandler()
    keys = handler.create_key_cache()
    keys["block_auto_vector_cores"] = 48
    bound, spec, opts = binder(*args, **OPTS)
    key = jit.compute_cache_key(keys, spec, opts)
    kernels = {key: kernel}
    assert not backend.use_alignment_specialization(opts)
    fn.device_caches[0] = (kernels, keys, None, backend, binder)
    backend.jit_run = handler.bind(fn, backend, fn._run_jit_tail, keys)
    lookup = policy._make_warm_binding(fn, backend, binder, args, OPTS, bound, spec, opts, key)
    if type(args[2]) is torch.nn.Parameter and policy.__name__.endswith(".baseline"):
        # Upstream accepts exact Tensor only, so model weights force a rebind.
        assert lookup is None
        return fn[(8, 1)], backend
    assert lookup(args, OPTS, kernels)[0] is kernel
    class Derived(torch.nn.Parameter):
        pass

    assert lookup((*args[:2], Derived(args[2]), *args[3:]), OPTS, kernels) is None
    # A simt_only cache entry must miss on a change of address alignment.
    aligned = dict(OPTS, compile_mode="simt_only")
    values, types, options = binder(*args, **aligned)
    simt = policy._make_warm_binding(fn, backend, binder, args, aligned, values, types, options, key)
    if type(args[2]) is torch.nn.Parameter:
        assert simt is None
    else:
        assert simt(args, aligned, kernels)[0] is kernel
        shifted = torch.empty(args[0].numel() + 1)[1:].view_as(args[0])
        assert simt((shifted, *args[1:]), aligned, kernels) is None
    assert lookup((args[0].half(), *args[1:]), OPTS, kernels) is None
    if type(args[2]) is torch.nn.Parameter:
        # Simulate a weight changing dtype after the binder computed the key.
        changed = (*args[:2], torch.nn.Parameter(args[2].half(), False), *args[3:])
        stale = policy._make_warm_binding(fn, backend, binder, changed, OPTS, bound, spec, opts, key)
        assert stale is None or stale(changed, OPTS, kernels) is None
        # An overridden pointer accessor must still fail in specialization.
        weight = torch.nn.Parameter(args[2].detach(), False)
        def fail_on_pointer():
            raise ValueError("invalid weight pointer")
        weight.data_ptr = fail_on_pointer
        try:
            lookup((*args[:2], weight, *args[3:]), OPTS, kernels)
        except ValueError as exc:
            assert str(exc) == "invalid weight pointer"
        else:
            raise AssertionError("missed invalid weight pointer")
    assert lookup(args, dict(OPTS, short_32=False), kernels) is None
    assert lookup(args, dict(OPTS, raw=True), kernels) is None
    assert lookup(args, OPTS, {}) is None
    return fn[(8, 1)], backend
