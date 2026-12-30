# SPDX-License-Identifier: Apache-2.0
"""Feed three V2 graph metadata objects to the original decode consumers."""
import ast
import ctypes as ct
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

os.environ["TRITON_INTERPRET"] = "1"
HERE = Path(__file__).resolve().parent
RING, REQUEST = HERE.parents[4], HERE.parents[6]
sys.path.insert(0, str(HERE.parent))
import replay
from replay import fixture, torch

rec = fixture.req.load("group_recurrent", REQUEST / "recurrent/consumer.py")
STEPS = replay.STEPS[:2]
PAGES = 1 + max(max(ids) for _, ids in STEPS)
ATN = "vllm_ascend/worker/v2/attn_utils.py"


def digest(t):
    return sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def build_update(work, pitch):
    """Resize only the CPU observer. Keep original FLA headers and event checks."""
    work.mkdir()
    for name in ("bridge.py", "source.py", "ring.cc"):
        shutil.copyfile(RING / name, work / name)
    for delta in ("rows/model.patch", "rows/tile/check.patch", "rows/tile/hybrid/slot-model.patch"):
        subprocess.run(["git", "apply", "--whitespace=error", RING / delta], cwd=work, check=True)
    observer = work / "ring.cc"
    text = observer.read_text()
    assert pitch == 3 * 8192 * 2 + math.prod(rec.PAGE) * 4
    # The old observer expected a constant page and extra synthetic padding.
    # Its address checks must now follow the graph's page over the actual pitch.
    for old, new in (
        ("constexpr int page = 3;", "static thread_local int page, stateBase;"),
        ("constexpr int pageSize = 3 * dim + 2 * 32 * 128 * 128 + 32;",
         f"constexpr int pageSize = {pitch // 2};"),
        ("constexpr int stateBase = page * pageSize;", f"constexpr int pageCount = {PAGES};"),
        ("i < 4 * pageSize", "i < pageCount * pageSize"),
        ("data.numCacheLines = 4;", "data.numCacheLines = pageCount;"),
        ("auto* history = pages + stateBase;",
         "if (*cache <= 0 || *cache >= pageCount) return 1;\n"
         "    page = *cache;\n    stateBase = page * pageSize;\n    auto* history = pages + stateBase;"),
    ):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    assert "t.cacheReads == 1" in text and "if (!query || !cache" in text
    observer.write_text(text)
    bridge = fixture.req.load("three_group_ring", work / "bridge.py")
    src = bridge.sources
    for name in src.PIN:
        path = work / "original" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(src._read(name))
    call = bridge._compile(work / "original" / src.HEADER, work, False)
    assert len(call.argtypes) == 9
    return NS(call=call, counters=bridge.COUNTERS, revision=src.REV, header=src.ORIGINAL,
              observer=sha256(observer.read_bytes()).hexdigest())


def helpers(root, trees):
    env = dict(torch=torch, math=math, get_dtype_size=lambda dtype: dtype.itemsize)
    for name, tree, keep in (
        (ATN, trees[ATN], ["create_cache_component_views"]),
        (replay.base.ATTENTION, None, ["_rearrange_decode_qkv"]),
        (REQUEST / "packed/run.py", None, ["samples", "check_conv"]),
    ):
        if tree is None:
            tree = ast.parse((root / name).read_bytes(), str(name))
        fixture.req.extract(name, fixture.dispatch._select(tree, *keep), env)
    return NS(views=env["create_cache_component_views"], split=env["_rearrange_decode_qkv"],
              samples=env["samples"], check_conv=env["check_conv"])


def allocate(api, pitch, i, page):
    raw = torch.full((PAGES, pitch), 37, dtype=torch.uint8)
    conv, state = api.views(raw.flatten(), [(PAGES, 3, 8192), (PAGES, *rec.PAGE)],
                            [torch.bfloat16, torch.float32], pitch)
    assert conv.stride(0) * 2 == state.stride(0) * 4 == pitch
    assert state.data_ptr() == conv.data_ptr() + conv[page].nbytes
    conv[page].copy_(api.samples((3, 8192), 93 + i))
    state[page].copy_(api.samples(rec.PAGE, 1729 + i).float() / 32)
    return NS(raw=raw, conv=conv, state=state)


def consume(api, update, recurrent, common, backend, item, bank, page):
    x, w, g, beta = common
    decode = item.non_spec_decode_metadata
    conv = decode.causal_conv1d
    q, lengths = conv.query_start_loc, decode.actual_seq_lengths
    idx = backend._normalize_causal_cache_indices(conv.cache_indices)
    ids = backend._flatten_recurrent_state_indices(item.non_spec_state_indices_tensor, item.num_decode_tokens)
    assert idx.data_ptr() == ids.data_ptr() and ids.tolist() == [page]
    assert q.tolist() == lengths.tolist() == [0, 1]
    assert q.dtype == idx.dtype == lengths.dtype == torch.int32
    raw, history, state = bank.raw, bank.conv, bank.state
    old = history[page:page + 1].clone()
    initial = state[page].clone()
    before = raw.clone()
    y = torch.empty_like(x, memory_format=torch.contiguous_format)
    counters = (ct.c_uint64 * len(update.counters))()
    rc = update.call(*(t.data_ptr() for t in (x, w, history, y, q, idx)),
                     x.stride(0), history.stride(0), counters)
    assert rc == 0 and list(counters[:7]) == [16, x.nbytes, w.nbytes, old.nbytes, y.numel(), old.numel(), 0]
    conv_check = api.check_conv(x, w, old, history[page:page + 1], y)
    assert torch.equal(state[page], initial)
    assert torch.equal(raw[:page], before[:page]) and torch.equal(raw[page + 1:], before[page + 1:])
    saved = history[page].clone()
    query, key, value = api.split(y, 2048, 4096, 128, 128)
    result, updated = recurrent.fused_recurrent_gated_delta_rule_fwd(
        query, key, value, g[None], beta[None], rec.SCALE, state, inplace_final_state=True,
        cu_seqlens=lengths, ssm_state_indices=ids, use_qk_l2norm_in_kernel=True)
    assert updated.data_ptr() == state.data_ptr() and not torch.equal(updated[page], initial)
    assert torch.equal(history[page], saved)
    assert torch.equal(raw[:page], before[:page]) and torch.equal(raw[page + 1:], before[page + 1:])
    # Grouped query/key heads feed two adjacent value heads each.
    expected, final = rec._reference(query[0].repeat_interleave(2, 1), key[0].repeat_interleave(2, 1),
                                     value[0], g, beta, initial.double())
    read_check = rec._error(result[0], expected, 2 * torch.finfo(torch.bfloat16).eps)
    state_check = rec._error(updated[page:page + 1], final[None], (2 * 128 + 16) * torch.finfo(torch.float32).eps)
    return dict(page=page, conv=digest(y), readout=digest(result), history=digest(saved),
                state=digest(updated[page]), before=digest(before[page]), after=digest(raw[page]),
                conv_check=conv_check, readout_check=read_check, state_check=state_check,
                untouched_other_pages=True)


@torch.no_grad()
def main(root, out):
    assert __debug__ and os.environ["TRITON_INTERPRET"] == "1"
    torch.set_num_threads(1)
    layout = replay.plan.plan()
    pitch = layout["page_bytes"]
    trees, data, writer = fixture.sources(), fixture.restore(), replay.updater()
    sources = root / "sources"
    ops, align = replay.stage(sources)
    api = helpers(sources, trees)
    update, recurrent = build_update(root / "ring", pitch), rec.module(root, False)
    launches = {}
    for tag, mod, fn in (("gather", align, "_aligned_indices_kernel"), ("inputs", ops, "_single_gdn_graph_inputs"),
                         ("single", ops, "_aligned_single_gdn_graph"), ("three", ops, "_aligned_three_gdn_graph")):
        launches[tag] = fixture.Launch(getattr(mod, fn))
        setattr(mod, fn, launches[tag])
    common = (api.samples((1, 12288), 420)[:, :8192], api.samples((4, 8192), 35),
              torch.full((1, 32), -0.25), torch.full((1, 32), 0.5, dtype=torch.bfloat16))
    inputs = [digest(x) for x in common]
    records = {}
    verify = replay.verify
    for label, enabled in (("baseline", False), ("candidate", True)):
        case = replay.make_case(sources, ops, align, trees, data, layout, writer, enabled)
        banks = [allocate(api, pitch, i, p) for i, p in enumerate(STEPS[0][1])]
        assert len({bank.raw.data_ptr() for bank in banks}) == 3
        steps = []
        for pos, pages in STEPS:
            if steps:
                for bank, previous, new in zip(banks, steps[-1]["groups"], pages, strict=True):
                    bank.raw[new].copy_(bank.raw[previous["page"]])
                    assert digest(bank.raw[new]) == previous["after"]
            # Capture the real layer map before the next batch recycles its graph inputs.
            live = {}

            def observe(obj, meta, position, expected):
                live.update(meta)
                return verify(obj, meta, position, expected)

            with patch.object(replay, "verify", observe):
                replay.step(case, pos, pages, launches)
            groups = []
            for i, (bank, names, page) in enumerate(zip(banks, case.names, pages, strict=True)):
                result = consume(api, update, recurrent, common, case.backend, live[names[0]], bank, page)
                groups.append(dict(gid=case.ids[i], layer=names[0], **result))
            assert all(len({row[key] for row in groups}) == 3 for key in ("page", "conv", "readout", "history", "state"))
            assert inputs == [digest(x) for x in common]
            steps.append(dict(position=pos, groups=groups))
        records[label] = steps
    assert records["baseline"] == records["candidate"]
    report = dict(arch=platform.machine(), variants=records, model=layout["model_revision"],
                  gdn_ids=layout["gdn_ids"], page_bytes=pitch, inputs=inputs, prior=data.prior,
                  fla=update.revision, header_sha256=update.header, observer_sha256=update.observer,
                  recurrent_sha256=rec.ORIGINAL, vllm=rec.REV, ascend=replay.base.src.ASCEND,
                  all_steps_match=True, independent_groups=True, migration="fixture copy", npu=False)
    (out / "consume.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("verified three independent GDN consumers at positions 127 and 128", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        main(Path(work), Path(sys.argv[1]))
