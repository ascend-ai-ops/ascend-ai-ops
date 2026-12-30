# SPDX-License-Identifier: MIT
"""Build the final A2 decode unit with the original checked, synchronous CPU arithmetic."""
import importlib.util
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
VECTOR = HERE.parents[4] / "norm/tile/reserve/vector"
LIFE = VECTOR / "host/lifetime"
UNITS = LIFE / "evidence/generated"
PIN = "3e0a3d8f4b5ddd08ba946b260cfadbdba7856e16a97add17957b8b94405dc477"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model(name, path):
    model = _load(name, path)
    model.SHAPES = (("decode", 1),)
    original = model.replay.compiler

    def compiler(folder, kernels):
        compile_body = original(folder, kernels)

        def prepare(base, tmp, label, tokens, item):
            if label == "prefill":
                return None  # The common bridge enumerates both sizes. Only decode is reachable.
            assert label == "decode" and tokens == 1 and folder == UNITS
            # Only the temporary model's old five-argument prototype and invocation change.
            header = tmp / "cpu/request/norm/tile/replay.h"
            text = header.read_text()
            for old, new in (("GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, uint64_t);",
                              "GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR);"),
                             ("main_kernel(x, z, weight, out, 0);", "main_kernel(x, z, weight, out);")):
                assert text.count(old) == 1
                text = text.replace(old, new)
            header.write_text(text)
            shutil.copyfile(HERE / "observe.h", tmp / "observe.h")
            return compile_body(base, tmp, label, tokens, item)

        return prepare

    def build_replay(base, _old, tmp, pins):
        pins["decode"] = dict(pins["decode"], sha256=PIN)
        with patch.object(model.replay, "compiler", compiler):
            return model.build_replay(base, UNITS, tmp, pins)

    return SimpleNamespace(emit=model.emit, SHAPES=model.SHAPES, build_replay=build_replay)


def build(root: Path):
    if not __debug__:
        raise RuntimeError("AIV replay requires assertions")
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with patch.dict(sys.modules), patch.object(sys, "path", sys.path.copy()):
        for key in ("adapter", "project"):
            sys.modules.pop(key, None)
        backend = _load("projection_backends", VECTOR / "consumer/backends.py")
        delivery = LIFE / "kit/evidence/x86_64/delivery.json"
        receipt = LIFE / "evidence" / backend.ARCH / "lifetime.json"
        manifest = backend.read(delivery)["manifest"]
        checked = backend.read(receipt)
        assert checked["stage"] == "verified" and checked["arch"] == backend.ARCH
        assert backend.digest(receipt) == manifest["evidence"][backend.ARCH]["lifetime"]
        assert backend.digest(UNITS / "decode.cc") == checked["kernels"]["decode"]["sha256"] == PIN
        assert manifest["bundle"]["generated/decode.cc"] == manifest["generated"]["decode"]["vector"]["sha256"] == PIN
        report = {}
        replay = backend.vector(root, report, _model)
        assert report["header"] == manifest["bundle"]["src/tl_templates/ascend/common.h"]
        report.update(lifetime=backend.digest(receipt), delivery=backend.digest(delivery),
                      decode=PIN, observer=backend.digest(HERE / "observe.h"),
                      event_pairs_per_task=2, destroys_per_launch=2)

    def fn(x, z, weight, out):
        if x.shape != (1, 32, 128):
            raise ValueError("only a single 32-head GDN decode readout is supported")
        return replay.fn(x, z, weight, out)

    fn.sources = report
    return fn
