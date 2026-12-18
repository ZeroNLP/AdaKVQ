"""Whole-model CUDA graphs for decode steps without migration."""

from collections import OrderedDict
from contextlib import contextmanager

import torch

from .dispatch_config import cold_mask_enabled, cold_split_count, grouped_high_enabled

_raw_forward = False


def raw_forward_active():
    return _raw_forward


@contextmanager
def raw_forward():
    global _raw_forward
    assert not _raw_forward, "Concurrent or recursive raw model forward is unsupported"
    _raw_forward = True
    try:
        yield
    finally:
        _raw_forward = False


def tensor_key(t):
    if t is None:
        return None
    return (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype, t.device)


class RunnerGraphModel(torch.nn.Module):
    def __init__(self, inner, config, max_entries=8):
        super().__init__()
        self.inner = inner
        self.vllm_config = config
        self.training = inner.training
        self.max_entries = max_entries
        self.graphs = OrderedDict()
        self.seen = OrderedDict()
        self.stream = None
        self.pool = None
        self.consumer_stream = None
        self.broken = None

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("inner"), name)

    def key(self, meta, kwargs):
        if self.pool is None:
            from vllm.attention.layer import Attention
            from vllm.config import get_layers_from_vllm_config

            layers = get_layers_from_vllm_config(self.vllm_config, Attention)
            for layer in layers.values():
                layer.impl.pool.runner_graph_locked = True
            self.pool = next(iter(layers.values())).impl.pool
        pool = self.pool
        ns = cold_split_count(meta, pool)
        return (
            meta.num_reqs,
            ns,
            cold_mask_enabled(meta, pool, ns),
            grouped_high_enabled(meta, pool),
            meta.cold_job_bucket,
            tensor_key(meta.cold_jobs),
            tensor_key(meta.slots),
            tensor_key(meta.prompt_lens),
            tensor_key(meta.is_prefill),
            tensor_key(meta.seq_lens),
            tensor_key(meta.query_start_loc),
            tensor_key(meta.block_table),
            tuple((name, tensor_key(value)) for name, value in sorted(kwargs.items())),
        )

    def forward(self, **kwargs):
        from vllm.forward_context import get_forward_context

        if self.broken is not None:
            raise RuntimeError("Recreate the worker after a graph failure") from self.broken
        meta = get_forward_context().attn_metadata
        if (
            meta is None
            or meta.has_prefill
            or meta.has_migration
            or not meta.has_decode
            or kwargs.get("intermediate_tensors") is not None
            or kwargs.get("inputs_embeds") is not None
        ):
            return self.inner(**kwargs)
        current = torch.cuda.current_stream()
        if self.consumer_stream is None:
            if torch.cuda.memory.get_allocator_backend() != "native":
                raise RuntimeError("Runner graph pool reuse requires the native allocator")
            self.consumer_stream = current
            self.stream = torch.cuda.Stream()
        elif current != self.consumer_stream:
            raise RuntimeError("Runner graphs require the bound consumer stream")
        try:
            return self._decode(self.key(meta, kwargs), kwargs, current)
        except BaseException as exc:
            # A retry could update the same token's recurrent state twice.
            self.broken = exc
            raise

    def _decode(self, key, kwargs, current):
        if key in self.graphs:
            self.graphs.move_to_end(key)
            graph, output = self.graphs[key]
        elif key in self.seen:
            graph, output = self._capture(kwargs, current)
            self.graphs[key] = graph, output
            del self.seen[key]
        else:
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream), raw_forward():
                output = self.inner(**kwargs)
            current.wait_stream(self.stream)
            output.record_stream(current)
            self.seen[key] = None
            if len(self.seen) > self.max_entries:
                self.seen.popitem(last=False)
            return output
        graph.replay()
        return output

    def _capture(self, kwargs, current):
        retired = None
        if len(self.graphs) >= self.max_entries:
            # Hold both the old graph and its output until the new graph owns the pool.
            current.synchronize()
            _, retired = self.graphs.popitem(last=False)
        graph = torch.cuda.CUDAGraph()
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream), raw_forward():
            graph.capture_begin(pool=retired[0].pool() if retired else None)
            try:
                output = self.inner(**kwargs)
            finally:
                graph.capture_end()
        current.wait_stream(self.stream)
        if retired:
            retired[0].reset()
        return graph, output


def install_runner_graphs(runner_cls):
    from vllm.compilation.backends import PiecewiseBackend

    original_call = PiecewiseBackend.__call__

    def call(self, *args):
        if not raw_forward_active():
            return original_call(self, *args)
        capturing = torch.cuda.is_current_stream_capturing()
        if not self.first_run_finished:
            assert not capturing, "Compile initialization inside model graph capture"
            return original_call(self, *args)
        shape = args[self.sym_shape_indices[0]]
        entry = self.concrete_size_entries.get(shape)
        if entry is None:
            return self.compiled_graph_for_general_shape(*args)
        if capturing:
            assert entry.runnable is not None and (not entry.need_to_compile or entry.compiled), (
                "A concrete compiled function must be warmed before model capture"
            )
        previous = entry.use_cudagraph
        entry.use_cudagraph = False
        try:
            return original_call(self, *args)
        finally:
            entry.use_cudagraph = previous

    PiecewiseBackend.__call__ = call
    original_load = runner_cls.load_model

    def load(self, *args, **kwargs):
        result = original_load(self, *args, **kwargs)
        assert self.vllm_config.lora_config is None, "Runner graphs do not support LoRA changes"
        assert not self.vllm_config.model_config.is_multimodal_model, (
            "Runner graphs support text models only"
        )
        assert not self.vllm_config.model_config.enable_sleep_mode, (
            "Runner graph storage must remain resident"
        )
        self.model = RunnerGraphModel(self.model, self.vllm_config)
        return result

    runner_cls.load_model = load
