"""Attribute hits in the installed BF16 prefix plan without wrapping its calls."""
from contextlib import contextmanager
import dis
import hashlib
from pathlib import Path
import subprocess
import sys

from triton.backends.ascend import block_batching

from join import HERE, STREAMS, Target, main, prepared
from timing import measure


GRID = HERE / "vllm-gridprep.patch"


class HotQuery:
    def __init__(self, io, code=None):
        if code is None:
            factory = block_batching._make_warm_binding
            code, = (c for c in factory.__code__.co_consts if getattr(c, "co_name", None) == "lookup")
        self.code = code
        source = Path(self.code.co_filename)
        lines = source.read_text().splitlines()
        self.sites = dict(file=source.name, sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                          function=self.code.co_qualname, first_line=self.code.co_firstlineno)
        self.clock = io.FrontClock(sys.monitoring.DISABLE)
        self.clock.add(self.code, 0)
        for name, expr in (("native", "match(backend, args, prefix)"), ("cache", "kernels.get(memory_key)")):
            call, = (op for op in dis.get_instructions(self.code) if op.opname == "CALL"
                     and expr in lines[op.positions.lineno - 1])
            assert call.offset > 1
            self.sites[name] = dict(line=call.positions.lineno, offset=call.offset, expression=expr)
            self.clock.add(self.code, call.offset)
            self.clock.add(self.code, -call.offset)
        self.clock.add(self.code, -1)

    @contextmanager
    def probe(self):
        m = sys.monitoring
        tool, e = m.PROFILER_ID, m.events
        callbacks = {e.PY_START: self.clock.entry, e.CALL: self.clock.call,
                     e.C_RETURN: self.clock.c_return, e.PY_RETURN: self.clock.hit}
        m.use_tool_id(tool, "gdn_lookup")
        try:
            for event, callback in callbacks.items():
                m.register_callback(tool, event, callback)
            # C_RETURN follows CALL automatically. The native callback disables
            # unrelated calls at their own offsets during the four-step warmup.
            m.set_local_events(tool, self.code, e.PY_START | e.CALL | e.PY_RETURN)
            yield
        finally:
            m.set_local_events(tool, self.code, 0)
            for event in callbacks:
                m.register_callback(tool, event, None)
            m.free_tool_id(tool)

    def split(self, begin, returned, done):
        entry, match, matched, get, got, hit = self.clock.read()
        assert begin <= entry < match < matched < get < got < hit <= returned <= done
        parts = dict(before_lookup=entry - begin, guards=match - entry, native=matched - match,
                     arguments=get - matched, cache=got - get, result=hit - got,
                     after_lookup=returned - hit, consume=done - returned)
        assert sum(parts[k] for k in ("guards", "native", "arguments", "cache", "result")) == hit - entry
        assert sum(parts.values()) == done - begin
        return parts


def profile(work, path, native, io, replay, cases):
    subprocess.run(["git", "apply", GRID], cwd=work / "vllm", check=True)
    stub = Target(io.unpack, replay)
    with prepared(work, path, native, stub, cases, True, profile_extra=("native_specialize_impl",)) as run:
        query = HotQuery(io)
        run.info["hot"] = measure(stub, io, run.invoke, cases, STREAMS, run.info["checks"],
                                  run.backend, run.binder, True, frontend=query)
        assert sys.monitoring.get_tool(sys.monitoring.PROFILER_ID) is None
        assert sys.monitoring.get_local_events(sys.monitoring.PROFILER_ID, query.code) == 0
        return dict(prefix=run.info, sites=query.sites, grid_sha256=hashlib.sha256(GRID.read_bytes()).hexdigest(),
                    prefix_sha256=hashlib.sha256((HERE.parent / "triton-prefix.patch").read_bytes()).hexdigest())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]), profile)
