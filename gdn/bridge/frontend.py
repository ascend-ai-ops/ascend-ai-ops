"""Split only the frontend of the retained BF16 prefix path on the two CPU runners."""
from contextlib import contextmanager
import inspect
from pathlib import Path
import sys

from join import STREAMS, Target, main, prepared
from timing import measure


class Frontend:
    def __init__(self, io, run=None):
        self.clock = io.FrontClock(sys.monitoring.DISABLE)
        self.events = {}
        self.sites = {}
        if run is None:
            return
        # Each site ends one interval. Resolve lines in the actual installed
        # release rather than replacing torch.empty, the driver or the JIT.
        self.add("invoke", run.wrapper)
        self.add("shape", run.wrapper, "g = torch.empty(")
        self.add("alloc_g", run.wrapper, "beta_output = torch.empty(")
        self.add("alloc_beta", run.wrapper, "grid = (")
        self.add("grid", run.kernel.__getitem__)
        self.add("dispatch", run.kernel.run)
        self.add("debug", run.kernel.run, 'kwargs["instrumentation_mode"] =')
        self.add("instrumentation", run.kernel.run, "device = driver.active.get_current_device(")
        self.add("device", run.kernel.run, "stream = driver.active.get_current_stream(")
        self.add("stream", run.kernel.run, "for hook in self.pre_run_hooks:")
        self.add("hooks_and_cache", run.backend.jit_run)

    def add(self, name, fn, anchor=None):
        code = fn.__code__
        line = 0
        if anchor:
            lines, first = inspect.getsourcelines(fn)
            line, = (n for n, text in enumerate(lines, first) if text.strip().startswith(anchor))
        event = sys.monitoring.events.LINE if line else sys.monitoring.events.PY_START
        self.events[code] = self.events.get(code, 0) | event
        self.clock.add(code, line)
        self.sites[name] = [Path(code.co_filename).name, code.co_qualname, line or code.co_firstlineno]

    @contextmanager
    def probe(self):
        m = sys.monitoring
        tool = m.PROFILER_ID
        m.use_tool_id(tool, "gdn_frontend")
        try:
            m.register_callback(tool, m.events.PY_START, self.clock.entry)
            m.register_callback(tool, m.events.LINE, self.clock.line)
            for code, events in self.events.items():
                m.set_local_events(tool, code, events)
            yield
        finally:
            for code in self.events:
                m.set_local_events(tool, code, 0)
            for event in (m.events.PY_START, m.events.LINE):
                m.register_callback(tool, event, None)
            m.free_tool_id(tool)

    def split(self, begin, returned, done):
        stamps = self.clock.read()
        parts = {name: b - a for name, a, b in zip(self.sites, (begin, *stamps[:-1]), stamps, strict=True)}
        parts["backend_to_return"] = returned - stamps[-1]
        parts["consume"] = done - returned
        assert min(parts.values()) >= 0 and sum(parts.values()) == done - begin
        return parts


def profile(work, path, native, io, replay, cases):
    stub = Target(io.unpack, replay)
    with prepared(work, path, native, stub, cases, True) as run:
        frontend = Frontend(io, run)
        run.info["hot"] = measure(stub, io, run.invoke, cases, STREAMS, run.info["checks"],
                                  run.backend, run.binder, True, frontend=frontend)
        assert sys.monitoring.get_tool(sys.monitoring.PROFILER_ID) is None
        return dict(prefix=run.info, sites=frontend.sites)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]), profile)
