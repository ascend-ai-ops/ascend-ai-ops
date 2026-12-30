# SPDX-License-Identifier: Apache-2.0
"""Consume live pages with the metadata views retained before the first decode."""
import ast
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import handoff
from handoff import ARCH, consume, fixture, replay, torch


def inputs(item):
    decode = item.non_spec_decode_metadata
    conv = decode.causal_conv1d
    return (conv.cache_indices, item.non_spec_state_indices_tensor,
            conv.query_start_loc, decode.actual_seq_lengths)


@torch.no_grad()
def main(root, out):
    create, verify, run = replay.make_case, replay.verify, consume.consume
    frozen, views, steps, seen = {}, {}, [], []
    source = replay.base.GDN

    def make_case(folder, *args):
        case = create(folder, *args)
        select = fixture.dispatch._select
        base, = select(ast.parse((folder / source).read_bytes()), "GDNAttentionMetadataBuilder")
        method, = select(base, "build_for_cudagraph_capture")
        ns = dict(torch=torch)
        fixture.req.extract(source, [method], ns)
        owner = case.backend.AscendGDNAttentionMetadataBuilder
        assert not hasattr(owner, method.name)
        setattr(owner, method.name, ns[method.name])
        for table in case.tables:
            table.zero_()
        frozen.update(case.state.prepare_attn(*case.args, for_capture=True))
        assert len(frozen) == 24
        for name, item in frozen.items():
            assert item.num_decode_tokens == 1 and not item.num_prefills
            state, rec, q, lengths = views[name] = inputs(item)
            assert state.data_ptr() == rec.data_ptr() and state.item() == 0
            assert q.tolist() == lengths.tolist() == [0, 1]
        assert len({v[0].data_ptr() for v in views.values()}) == 3
        return case

    def observe(case, fresh, pos, pages):
        result = verify(case, fresh, pos, pages)
        for names, page in zip(case.names, pages, strict=True):
            for name in names:
                old = views[name]
                current = inputs(fresh[name])
                for previous, recorded, live in zip(old, inputs(frozen[name]), current, strict=True):
                    assert previous.data_ptr() == recorded.data_ptr() == live.data_ptr()
                    assert previous.shape == live.shape and previous.stride() == live.stride()
                assert old[0].item() == old[1].item() == page
                assert old[2].tolist() == old[3].tolist() == [0, 1]
            seen.append((fresh[names[0]], frozen[names[0]], page))
        steps.append(dict(position=pos, pages=pages, layers=len(fresh), stable_views=4 * len(fresh)))
        return result

    def use_retained(api, update, recurrent, common, backend, item, bank, page):
        fresh, retained, expected = seen.pop(0)
        assert fresh is item and expected == page
        return run(api, update, recurrent, common, backend, retained, bank, page)

    with patch.object(replay, "make_case", make_case), patch.object(replay, "verify", observe), \
         patch.object(consume, "consume", use_retained):
        handoff.main(root, out)
    assert not seen and [s["position"] for s in steps] == [127, 128]
    report = dict(arch=ARCH, builder=source, sha256=replay.base.PIN["original"][source],
                  retained_consumers=6, initial_pages=[0, 0, 0], steps=steps,
                  matched_prior=True, device_capture=False, device_execution=False)
    (out / "capture.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        main(Path(temp), Path(sys.argv[1]))
