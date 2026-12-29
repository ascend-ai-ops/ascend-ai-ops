"""Locate host costs on either side of the installed BF16 warm lookup."""
from contextlib import contextmanager
import hashlib
from inspect import getclosurevars
from pathlib import Path
import subprocess
import sys

from join import HERE, STREAMS, Target, main, prepared
from timing import measure


GRID = HERE / "vllm-gridprep.patch"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class JitPath:
    def __init__(self, io, backend):
        # Follow the bound continuations after installation. The release
        # dispatchers and patched lookup can have the same source basename.
        small = backend.jit_run
        bound = getclosurevars(small).nonlocals
        ordinary = bound["jit_tail"]
        lookup = getclosurevars(ordinary).nonlocals["lookup"]
        self.vector_cores = bound["vector_cores"]
        assert small.__qualname__ == "_bind_small_grid_launch.<locals>.launch"
        assert ordinary.__qualname__ == "_bind_ordinary_launch.<locals>.launch"
        assert lookup.__qualname__ == "_make_warm_binding.<locals>.lookup"
        # measure installs this target in both windows in place of Target.run.
        launch, = (c for c in measure.__code__.co_consts if getattr(c, "co_name", None) == "launch")
        self.clock = io.FrontClock(sys.monitoring.DISABLE)
        self.sites, self.events = {}, {}
        e = sys.monitoring.events
        for name, code, stop in (("small_grid", small.__code__, 0),
                                 ("ordinary", ordinary.__code__, 0),
                                 ("lookup", lookup.__code__, -1),
                                 ("mock_metadata", Target.launch_metadata.__code__, -2),
                                 ("target", launch, 0)):
            source = Path(code.co_filename)
            self.sites[name] = dict(file=source.name, sha256=sha(source), function=code.co_qualname,
                                    first_line=code.co_firstlineno)
            self.clock.add(code, 0)
            self.events[code] = e.PY_START
            if stop:
                self.clock.add(code, stop)
                self.events[code] |= e.PY_RETURN

    @contextmanager
    def probe(self):
        m = sys.monitoring
        tool, e = m.PROFILER_ID, m.events
        m.use_tool_id(tool, "gdn_jitpath")
        try:
            m.register_callback(tool, e.PY_START, self.clock.entry)
            m.register_callback(tool, e.PY_RETURN, self.clock.handoff)
            for code, events in self.events.items():
                m.set_local_events(tool, code, events)
            yield
        finally:
            for code in self.events:
                m.set_local_events(tool, code, 0)
            for event in (e.PY_START, e.PY_RETURN):
                m.register_callback(tool, event, None)
            m.free_tool_id(tool)

    def split(self, begin, returned, done):
        small, ordinary, lookup, hit, metadata, ready, launch = self.clock.read()
        assert begin <= small < ordinary < lookup < hit < metadata < ready < launch <= returned <= done
        parts = dict(frontend=small - begin, small_grid=ordinary - small, ordinary=lookup - ordinary,
                     lookup=hit - lookup, post_hit=metadata - hit, mock_metadata=ready - metadata,
                     submit=launch - ready, target_to_return=returned - launch, consume=done - returned)
        assert sum(parts.values()) == done - begin
        return parts


def profile(work, path, native, io, replay, cases):
    subprocess.run(["git", "apply", GRID], cwd=work / "vllm", check=True)
    stub = Target(io.unpack, replay)
    with prepared(work, path, native, stub, cases, True, profile_extra=("native_specialize_impl",)) as run:
        trace = JitPath(io, run.backend)
        run.info["hot"] = measure(stub, io, run.invoke, cases, STREAMS, run.info["checks"],
                                  run.backend, run.binder, True, frontend=trace)
        m = sys.monitoring
        assert m.get_tool(m.PROFILER_ID) is None
        assert all(m.get_local_events(m.PROFILER_ID, code) == 0 for code in trace.events)
        return dict(prefix=run.info, sites=trace.sites, vector_cores=trace.vector_cores,
                    grid_sha256=sha(GRID), prefix_sha256=sha(HERE.parent / "triton-prefix.patch"))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]), profile)
