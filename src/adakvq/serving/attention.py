"""Split high/cold attention, shared softmax statistics and FP64 EMA."""

import triton
import triton.language as tl

from .dispatch_config import cold_mask_enabled, cold_split_count, grouped_high_enabled
from .gluon_bridge import partial_gluon_aot


@triton.jit
def _merge(
    Partial,
    Stats,
    Output,
    Distances,
    Slots,
    QueryStarts,
    IsPrefill,
    SeqLens,
    PromptLens,
    HQ: tl.constexpr,
    D: tl.constexpr,
    NSPLIT,
    STRIDE: tl.constexpr,
    PAD: tl.constexpr,
    OS0: tl.constexpr,
    OS1: tl.constexpr,
    RAGGED: tl.constexpr = False,
    NHOT: tl.constexpr = 0,
    SP: tl.constexpr = 32,
    ACTIVE: tl.constexpr = 0,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    if tl.load(Slots + row) >= 0 and tl.load(IsPrefill + row) == 0:
        s = tl.arange(0, PAD)
        d = tl.arange(0, D)
        ix = (row * HQ + head) * STRIDE + s
        valid = s < NSPLIT
        if ACTIVE + 1 < NHOT:
            valid = valid & ((s < ACTIVE) | (s >= NHOT - 1))
        if RAGGED:
            seq = tl.load(SeqLens + row)
            pb = tl.load(PromptLens + row) // 32 * 32
            hist = pb + (seq - 1 - pb) // 128 * 128
            valid = valid & ((s < NHOT) | ((s - NHOT) * SP < hist // 32))
        m = tl.load(Stats + ix * 3, valid, -float("inf"))
        mass = tl.load(Stats + ix * 3 + 1, valid, 0.0)
        ds = tl.load(Stats + ix * 3 + 2, valid, 0.0)
        weights = tl.exp(m - tl.max(m, 0))
        den = tl.sum(mass * weights, 0)
        v = tl.load(Partial + ix[:, None] * D + d[None, :], valid[:, None], 0.0)
        result = tl.sum(v * weights[:, None], 0) / den
        qrow = tl.load(QueryStarts + row)
        tl.store(Output + qrow * OS0 + head * OS1 + d, result)
        tl.store(Distances + row * HQ + head, tl.sum(ds * weights, 0) / den)


@triton.jit
def _ema(
    Distances,
    EMA,
    Initialized,
    Slots,
    IsPrefill,
    HQ: tl.constexpr,
    PADH: tl.constexpr,
    ALPHA: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(Slots + row)
    if slot >= 0 and tl.load(IsPrefill + row) == 0:
        h = tl.arange(0, PADH)
        mean = tl.sum(tl.load(Distances + row * HQ + h, h < HQ, 0.0), 0) / HQ
        prev = tl.load(EMA + slot)
        current = mean.to(tl.float64)
        initialized = tl.load(Initialized + slot) != 0
        tl.store(EMA + slot, tl.where(initialized, prev * (1.0 - ALPHA) + current * ALPHA, current))
        tl.store(Initialized + slot, 1)


def decode(query, output, meta, pool):
    cold_splits = cold_split_count(meta, pool)
    total = cold_splits + pool.hot_splits
    ragged = meta.cold_jobs is not None
    jobs = meta.cold_jobs if ragged else pool.hot_table
    common = (
        query,
        meta.slots,
        meta.query_start_loc,
        meta.seq_lens,
        meta.prompt_lens,
        meta.is_prefill,
        meta.block_table,
        pool.hot_table,
        pool.owners,
        *pool.views,
        pool.l1k,
        pool.l1v,
        pool.scores,
        pool.partial,
        pool.stats,
        jobs,
        *query.stride()[:2],
        meta.block_table.stride(0),
        pool.max_pages,
        pool.layout.base_bytes,
        pool.layout.high_bytes,
        pool.hot_capacity,
        pool.query_heads,
        pool.kv_heads,
        pool.layout.dim,
        pool.query_heads // pool.kv_heads,
        pool.max_splits,
        pool.hot_splits,
        pool.split_pages,
        pool.scale,
    )
    grouped = grouped_high_enabled(meta, pool)
    active = triton.cdiv(pool.hot_capacity, pool.split_pages)
    grid_splits = min(active + 1, pool.hot_splits)
    high_grid = (
        (pool.kv_heads, grid_splits, meta.num_reqs)
        if grouped
        else (meta.num_reqs, pool.kv_heads, grid_splits)
    )
    partial_gluon_aot[high_grid](*common, True, HIGH_ORDER=grouped)
    low_grid = (
        (pool.kv_heads, meta.cold_job_bucket, 1)
        if ragged
        else (meta.num_reqs, pool.kv_heads, cold_splits)
    )
    mask = cold_mask_enabled(meta, pool, cold_splits)
    prefetch = cold_splits > 8 or (pool.hot_capacity == 128 and mask and cold_splits >= 5)
    partial_gluon_aot[low_grid](
        *common,
        False,
        RAGGED=ragged,
        COLD_MASK=mask,
        COLD_PREFETCH=prefetch,
    )
    _merge[(meta.num_reqs, pool.query_heads)](
        pool.partial,
        pool.stats,
        output,
        pool.distances,
        meta.slots,
        meta.query_start_loc,
        meta.is_prefill,
        meta.seq_lens,
        meta.prompt_lens,
        pool.query_heads,
        pool.layout.dim,
        total,
        pool.max_splits,
        triton.next_power_of_2(total),
        *output.stride()[:2],
        RAGGED=ragged,
        NHOT=pool.hot_splits,
        SP=pool.split_pages,
        ACTIVE=active,
        num_warps=4,
        enable_fp_fusion=False,
    )
    _ema[(meta.num_reqs,)](
        pool.distances,
        pool.ema,
        pool.ema_initialized,
        meta.slots,
        meta.is_prefill,
        pool.query_heads,
        triton.next_power_of_2(pool.query_heads),
        pool.policy.ema_alpha,
        num_warps=4,
        enable_fp_fusion=False,
    )
