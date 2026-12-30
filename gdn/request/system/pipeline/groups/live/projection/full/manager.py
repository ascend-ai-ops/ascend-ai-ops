# SPDX-License-Identifier: Apache-2.0
"""Run the pinned FULL replay chain for one descriptor and a CPU observation buffer."""
from dataclasses import dataclass
from types import SimpleNamespace as NS
from unittest.mock import patch


def build(fixture, callback, hidden):
    """Keep upstream super() dispatch and return the last-rank hidden-state slice."""
    assert hidden.device.type == "cpu" and hidden.ndim == 2 and hidden.shape[0] >= 1 and hidden.shape[1] == 2560
    dispatch, req = fixture.dispatch, fixture.req
    # fixture.sources() has already loaded the pinned CUDAGraphMode for V2.
    mode = fixture.CUDAGraphMode
    pins = {path: dispatch.BLOBS[path] for path in (dispatch.GRAPH, dispatch.ACL)}
    with patch.dict(dispatch.BLOBS, pins, clear=True):
        trees = dict(dispatch._sources(req))
    report = dict(vllm=req.VLLM, ascend=req.ASCEND["rev"], sources={dispatch.CONFIG: dispatch.BLOBS[dispatch.CONFIG],
                                                                  **pins},
                  replays=0, sync_prev_onload=0, returned_views=0, update_tasks=0,
                  device_capture=False, device_execution=False, replay_boundary="synchronous CPU callback")

    def sync():
        assert report["sync_prev_onload"] == report["replays"]
        report["sync_prev_onload"] += 1

    def invoke():
        assert report["sync_prev_onload"] == report["replays"] + 1
        callback()
        report["replays"] += 1

    offloader = NS(sync_prev_onload=sync)
    env = dict(__name__=__name__, dataclass=dataclass, CUDAGraphMode=mode,
               get_offloader=lambda: offloader, logger=NS(info_once=lambda message: None))
    # Extract whole class definitions with their original bases and just the
    # replay methods. Zero-argument super() keeps the original class cells.
    for path, names in ((dispatch.GRAPH, ("BatchExecutionDescriptor", "CudaGraphManager", "ModelCudaGraphManager")),
                        (dispatch.ACL, ("AscendGraphManagerMixin", "ModelAclGraphManager"))):
        classes = dispatch._select(trees[path], *names)
        for cls in classes:
            if cls.name.endswith("GraphManager"):
                cls.body = dispatch._select(cls, "run_fullgraph")
        req.extract(path, classes, env)

    desc = env["BatchExecutionDescriptor"](mode.FULL, num_tokens=1, num_reqs=1, uniform_token_count=1)
    report["descriptor"] = dispatch._descriptor(desc)
    cls = env["ModelAclGraphManager"]
    manager = cls.__new__(cls)
    # No update tasks, engram lookup, auxiliary outputs, PP transfer or recovery.
    manager.update_stream = object()
    manager.model_runner = NS(model_state=NS(attn_metadata=None))
    manager.graphs = {desc: NS(tasks=(), replay=invoke)}
    manager.recovery_replayed_graphs = None
    manager.is_last_pp_rank = True
    manager.use_aux_hidden_state_outputs = False
    manager.graph_outputs = {}
    manager.hidden_states = hidden
    address = hidden.data_ptr()

    def replay():
        before = report["returned_views"]
        result = manager.run_fullgraph(desc)
        assert report["replays"] == report["sync_prev_onload"] == before + 1
        assert result.shape == (1, 2560) and result.data_ptr() == address and result is not hidden
        report["returned_views"] += 1
        return result

    return replay, report
