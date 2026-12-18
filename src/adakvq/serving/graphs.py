"""Run the first decode step eagerly and capture on the next matching step."""

from collections import OrderedDict

import torch

from .dispatch_config import cold_mask_enabled, cold_split_count, grouped_high_enabled


class DecodeGraphs:
    def __init__(self, max_entries=64):
        self.max_entries = max_entries
        assert max_entries > 0
        self.graphs = OrderedDict()
        self.seen = OrderedDict()
        self.replays = 0
        self.stream = None

    def run(self, key, operation):
        graph = self.graphs.get(key)
        if graph is not None:
            self.graphs.move_to_end(key)
            graph.replay()
            self.replays += 1
        elif key in self.seen:
            if len(self.graphs) >= self.max_entries:
                _, expired = self.graphs.popitem(last=False)
                expired.reset()
            graph = torch.cuda.CUDAGraph()
            if self.stream is None:
                self.stream = torch.cuda.Stream()
            current = torch.cuda.current_stream()
            self.stream.wait_stream(current)
            # Direct capture avoids a device-wide synchronization per layer.
            with torch.cuda.stream(self.stream):
                graph.capture_begin()
                try:
                    operation()
                finally:
                    graph.capture_end()
            current.wait_stream(self.stream)
            self.graphs[key] = graph
            del self.seen[key]
            graph.replay()
            self.replays += 1
        else:
            operation()
            if len(self.seen) >= self.max_entries:
                self.seen.popitem(last=False)
            self.seen[key] = None


def decode_key(query, key, value, output, meta, pool):
    ns = cold_split_count(meta, pool)
    tensors = (
        query,
        key,
        value,
        output,
        meta.slots,
        meta.prompt_lens,
        meta.is_prefill,
        meta.seq_lens,
        meta.query_start_loc,
        meta.block_table,
    )
    jobs = meta.cold_jobs
    ragged_key = (
        (meta.cold_job_bucket, jobs.data_ptr(), tuple(jobs.stride())) if jobs is not None else None
    )
    rows = getattr(meta, "migration_rows", None)
    cold_mask = cold_mask_enabled(meta, pool, ns)
    return (
        ragged_key,
        cold_mask,
        meta.num_reqs,
        ns,
        meta.has_migration,
        (rows.data_ptr(), rows.numel()) if rows is not None else None,
        pool.split_pages,
        pool.hot_splits,
        tuple((t.data_ptr(), tuple(t.stride())) for t in tensors),
        grouped_high_enabled(meta, pool),
    )
