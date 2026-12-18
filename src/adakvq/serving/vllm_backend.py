"""Integration with the vLLM 0.8.5.post1 V1 in-process runner."""

import heapq
import math
import os
from dataclasses import dataclass

import numpy as np
import torch
from vllm.attention.backends.abstract import AttentionType
from vllm.config import get_current_vllm_config, get_layers_from_vllm_config
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionImpl,
    flash_attn_varlen_func,
)
from vllm.v1.kv_cache_interface import FullAttentionSpec

from ..config import DEFAULT_POLICY, MAX_PREFILL_TOKENS
from .attention import decode
from .graphs import DecodeGraphs, decode_key
from .layout import PageLayout
from .pool import LayerPool
from .runner_graphs import install_runner_graphs, raw_forward_active


def prompt_limit(config):
    s = config.scheduler_config
    if _max_prompt_tokens is None:
        return min(MAX_PREFILL_TOKENS, s.max_num_batched_tokens // s.max_num_seqs)
    return _max_prompt_tokens


def check_config(config):
    assert config.cache_config.block_size == 32, "AdaKVQ page size must be 32"
    assert not config.cache_config.enable_prefix_caching, "Prefix sharing unsupported"
    assert config.scheduler_config.long_prefill_token_threshold == 0, (
        "Long-prefill truncation unsupported"
    )
    s = config.scheduler_config
    if (
        not 1
        <= prompt_limit(config)
        <= min(MAX_PREFILL_TOKENS, s.max_num_batched_tokens - s.max_num_seqs + 1)
    ):
        raise ValueError("One complete prompt must fit alongside the active decode requests")
    assert config.speculative_config is None, "Speculative decode unsupported"
    assert config.parallel_config.tensor_parallel_size == 1
    assert config.parallel_config.pipeline_parallel_size == 1
    assert config.model_config.dtype == torch.bfloat16
    assert config.model_config.get_head_size() == 128
    assert config.kv_transfer_config is None


@dataclass
class AdaKVQSpec(FullAttentionSpec):
    @property
    def page_size_bytes(self):
        return PageLayout(self.num_kv_heads, self.head_size).base_bytes

    @property
    def type_id(self):
        return f"adakvq_mma_k2v2_{self.block_size}_{self.page_size_bytes}"


@dataclass
class Metadata:
    num_reqs: int
    num_actual_tokens: int
    max_query_len: int
    max_seq_len: int
    slots: torch.Tensor
    prompt_lens: torch.Tensor
    is_prefill: torch.Tensor
    seq_lens: torch.Tensor
    query_start_loc: torch.Tensor
    block_table: torch.Tensor
    has_prefill: bool
    has_decode: bool
    has_migration: bool
    num_input_tokens: int = 0
    cold_jobs: torch.Tensor | None = None
    cold_job_bucket: int = 0
    migration_rows: torch.Tensor | None = None


class MetadataBuilder:
    def __init__(self, runner):
        self.runner = runner
        n = runner.scheduler_config.max_num_seqs
        self.cpu = torch.empty((6, n + 1), dtype=torch.int32, pin_memory=True)
        self.gpu = torch.empty((6, n + 1), dtype=torch.int32, device=runner.device)
        self.array = self.cpu.numpy()
        self.views = tuple(self.gpu[i] for i in range(6))
        self.mapping = {}
        self.free = list(range(n))
        self.cold_signature = None
        max_splits = (runner.vllm_config.model_config.max_model_len + 1023) // 1024
        assert n < 32768 and max_splits < 65536
        size = (n * max_splits + 63) // 64 * 64
        self.cold_cpu = torch.full((size,), -1, dtype=torch.int32, pin_memory=True)
        self.cold_gpu = torch.empty_like(self.cold_cpu, device=runner.device)
        self.cold_array = self.cold_cpu.numpy()
        self.cold_range = np.arange(max_splits, dtype=np.int32)

    def finished(self, ids):
        for rid in ids:
            slot = self.mapping.pop(rid, None)
            if slot is not None:
                heapq.heappush(self.free, slot)

    def reorder_batch(self, *args):
        return False

    def use_cascade_attention(self, *args, **kwargs):
        return False

    def build(self, num_reqs, num_actual_tokens, max_query_len, common_prefix_len):
        r = self.runner
        a = self.array
        a[0].fill(-1)
        a[2].fill(1)
        a[3, :num_reqs] = r.seq_lens_np[:num_reqs]
        a[4, : num_reqs + 1] = r.query_start_loc_np[: num_reqs + 1]
        has_pre = has_decode = False
        migrations = 0
        cold_counts = []
        for row, rid in enumerate(r.input_batch.req_ids[:num_reqs]):
            request = r.requests[rid]
            prompt = len(request.prompt_token_ids)
            qlen = int(a[4, row + 1] - a[4, row])
            seq = int(a[3, row])
            new = rid not in self.mapping
            if new:
                assert self.free, "Stable request slots exhausted"
                self.mapping[rid] = heapq.heappop(self.free)
            pre = request.num_computed_tokens == 0
            pb = prompt // 32 * 32
            if pre:
                assert new, "Recompute would reset AdaKVQ state"
                assert seq == qlen == prompt, "Chunked/prefix prefill unsupported"
                has_pre = True
            else:
                assert not new, "Decode without preserved request state"
                assert qlen == 1, "Only single-token decode is supported"
                has_decode = True
                pos = seq - 1
                if pos > pb and (pos - pb) % 128 == 0:
                    a[5, migrations] = row
                    migrations += 1
            a[0, row] = self.mapping[rid]
            a[1, row] = prompt
            a[2, row] = int(pre)
            hist = 0 if pre else pb + (seq - 1 - pb) // 128 * 128
            cold_counts.append((hist // 32 + 31) // 32)
        max_seq_len = int(r.seq_lens_np[:num_reqs].max())
        cold_jobs = None
        bucket = 0
        if num_reqs >= 8 and max_seq_len > 8192:
            total = sum(cold_counts)
            proposed = max(64, (total + 63) // 64 * 64)
            rectangular = num_reqs * max(1, (max_seq_len // 32 + 31) // 32)
            if proposed * 5 <= rectangular * 4:
                signature = tuple(cold_counts)
                if signature != self.cold_signature:
                    self.cold_array.fill(-1)
                    offset = 0
                    for row, count in enumerate(cold_counts):
                        self.cold_array[offset : offset + count] = (row << 16) | self.cold_range[
                            :count
                        ]
                        offset += count
                    assert offset == total and proposed <= self.cold_array.size
                    self.cold_gpu.copy_(self.cold_cpu, non_blocking=True)
                    self.cold_signature = signature
                cold_jobs = self.cold_gpu
                bucket = proposed
        migration_rows = None
        if migrations:
            size = 1 << (migrations - 1).bit_length()
            if size < num_reqs:
                a[5, migrations:size] = -1
                migration_rows = self.views[5][:size]
        self.gpu.copy_(self.cpu, non_blocking=True)
        slot, prompt, pre, seq, qstart, _ = self.views
        return Metadata(
            num_reqs,
            num_actual_tokens,
            max_query_len,
            max_seq_len,
            slot,
            prompt,
            pre,
            seq,
            qstart[: num_reqs + 1],
            r.input_batch.block_table.get_device_tensor(),
            has_pre,
            has_decode,
            migrations > 0,
            migration_rows=migration_rows,
            cold_jobs=cold_jobs,
            cold_job_bucket=bucket,
        )


class AdaKVQImpl(FlashAttentionImpl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        config = get_current_vllm_config()
        assert self.alibi_slopes is None and self.sliding_window == (-1, -1)
        assert self.logits_soft_cap == 0 and not self.use_irope
        # Allocate L1 and L2 before vLLM sizes the L3 pool.
        self.pool = LayerPool(
            config.scheduler_config.max_num_seqs,
            config.model_config.max_model_len,
            self.num_heads,
            self.num_kv_heads,
            self.head_size,
            self.scale,
            policy=_policy,
            max_prompt_tokens=prompt_limit(config),
        )
        self.decode_graphs = DecodeGraphs()

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output=None):
        if attn_metadata is None:
            return output
        meta = attn_metadata
        if meta.has_prefill:
            n = meta.num_actual_tokens
            # In mixed batches, decode() overwrites the decode rows below.
            flash_attn_varlen_func(
                q=query[:n],
                k=key[:n],
                v=value[:n],
                out=output[:n],
                cu_seqlens_q=meta.query_start_loc,
                cu_seqlens_k=meta.query_start_loc,
                max_seqlen_q=meta.max_query_len,
                max_seqlen_k=meta.max_query_len,
                softmax_scale=self.scale,
                causal=True,
                fa_version=self.vllm_flash_attn_version,
            )

        def update_and_attend():
            self.pool.append(key, value, meta)
            if meta.has_decode:
                decode(query, output, meta, self.pool)

        if not raw_forward_active() and not meta.has_prefill:
            self.decode_graphs.run(
                decode_key(query, key, value, output, meta, self.pool), update_and_attend
            )
        else:
            update_and_attend()
        return output


class AdaKVQBackend(FlashAttentionBackend):
    @staticmethod
    def get_name():
        return "ADAKVQ_VLLM_V1"

    @staticmethod
    def get_impl_cls():
        return AdaKVQImpl

    @staticmethod
    def get_metadata_cls():
        return Metadata

    @staticmethod
    def get_builder_cls():
        return MetadataBuilder

    @staticmethod
    def get_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size):
        assert block_size == 32
        return (num_blocks, PageLayout(num_kv_heads, head_size).base_bytes)


_installed = False
_policy = DEFAULT_POLICY
_max_prompt_tokens = None


def install(policy=DEFAULT_POLICY, max_prompt_tokens=None):
    global _installed, _policy, _max_prompt_tokens
    if _installed:
        if (policy, max_prompt_tokens) != (_policy, _max_prompt_tokens):
            raise RuntimeError("AdaKVQ is already installed with different settings")
        return
    import vllm

    assert vllm.__version__ == "0.8.5.post1", vllm.__version__
    assert os.getenv("VLLM_USE_V1") == "1"
    assert os.getenv("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
    _policy, _max_prompt_tokens = policy, max_prompt_tokens
    import vllm.attention as attention_package
    import vllm.attention.layer as layer_module
    import vllm.attention.selector as selector
    import vllm.v1.worker.gpu_model_runner as runner_module
    from vllm.attention.layer import Attention
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.specialized_manager import FullAttentionManager, spec_manager_map

    from .admission import running_limit

    Runner = runner_module.GPUModelRunner

    def select(*args, **kwargs):
        return AdaKVQBackend

    selector.get_attn_backend = select
    attention_package.get_attn_backend = select
    layer_module.get_attn_backend = select
    runner_module.get_attn_backend = select
    spec_manager_map[AdaKVQSpec] = FullAttentionManager

    def specs(runner):
        check_config(runner.vllm_config)
        layers = get_layers_from_vllm_config(runner.vllm_config, Attention)
        result = {}
        for name, layer in layers.items():
            assert isinstance(layer.impl, AdaKVQImpl), name
            assert layer.attn_type == AttentionType.DECODER and layer.sliding_window is None
            result[name] = AdaKVQSpec(32, layer.num_kv_heads, layer.head_size, torch.uint8, False)
        return result

    Runner.get_kv_cache_spec = specs
    original_init = Runner.initialize_kv_cache

    def initialize(runner, cache_config):
        credits = runner.max_num_reqs * math.ceil(runner.max_model_len / 32) + 1
        assert cache_config.num_blocks >= credits, (
            f"No-preemption contract needs {credits} cold pages; available "
            f"{cache_config.num_blocks}. Reduce max_num_seqs."
        )
        original_init(runner, cache_config)
        for layer in get_layers_from_vllm_config(runner.vllm_config, Attention).values():
            layer.impl.pool.bind_base(layer.kv_cache[0])
        print(
            f"ADAKVQ backend bound: cold_pages={cache_config.num_blocks}, "
            f"active_slots={runner.max_num_reqs}, prompt_limit={prompt_limit(runner.vllm_config)}",
            flush=True,
        )

    Runner.initialize_kv_cache = initialize
    original_update = Runner._update_states

    def update(runner, output):
        runner.attn_metadata_builder.finished(output.finished_req_ids)
        assert not any(req.resumed_from_preemption for req in output.scheduled_cached_reqs), (
            "AdaKVQ cannot resume recomputed state"
        )
        return original_update(runner, output)

    Runner._update_states = update
    original_add = Scheduler.add_request

    def add(scheduler, request):
        n = len(request.prompt_token_ids)
        limit = prompt_limit(scheduler.vllm_config)
        if not 1 <= n <= limit:
            raise ValueError(f"AdaKVQ full-prompt admission supports 1..{limit} tokens; got {n}")
        return original_add(scheduler, request)

    original_schedule = Scheduler.schedule

    def schedule(scheduler):
        # V1 can split the last waiting prompt even with chunked prefill disabled.
        active = len(scheduler.running)
        capacity = scheduler.max_num_running_reqs
        if active == capacity or not scheduler.waiting:
            return original_schedule(scheduler)
        scheduler.max_num_running_reqs = running_limit(
            active, capacity, scheduler.max_num_scheduled_tokens, scheduler.waiting
        )
        try:
            return original_schedule(scheduler)
        finally:
            scheduler.max_num_running_reqs = capacity

    Scheduler.add_request = add
    Scheduler.schedule = schedule
    install_runner_graphs(Runner)
    _installed = True
