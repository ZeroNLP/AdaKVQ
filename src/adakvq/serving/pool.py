"""Per-layer packed page pool and device-side migration state."""

import math
import torch
import triton
import triton.language as tl
from .layout import PageLayout
from .quantize import dual_quantize
from ..config import DEFAULT_POLICY


@triton.jit
def _prefill_state(
    Slots,
    PromptLens,
    IsPrefill,
    HotTable,
    Owners,
    Scores,
    EMA,
    EMAInitialized,
    MP: tl.constexpr,
    HC: tl.constexpr,
    HK: tl.constexpr,
    PAD: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(Slots + row)
    if slot >= 0 and tl.load(IsPrefill + row) != 0:
        p = tl.arange(0, PAD)
        n = tl.load(PromptLens + row) // 32
        tl.store(HotTable + slot * MP + p, tl.where(p < n, slot * HC + p, -1), p < MP)
        tl.store(Owners + slot * HC + p, tl.where(p < n, p, -1), p < HC)
        for h in range(HK):
            tl.store(
                Scores + (slot * HK + h) * HC + p,
                tl.where(p < n, float("inf"), -float("inf")),
                p < HC,
            )
        tl.store(EMA + slot, 0.0)
        tl.store(EMAInitialized + slot, 0)


@triton.jit
def _prefill_descriptors(
    Slots,
    PromptLens,
    IsPrefill,
    QueryStarts,
    Table,
    Starts,
    Lengths,
    BaseIds,
    HighIds,
    TS: tl.constexpr,
    HC: tl.constexpr,
    NP: tl.constexpr,
):
    row = tl.program_id(0)
    p = tl.program_id(1)
    ix = row * NP + p
    slot = tl.load(Slots + row)
    n = tl.load(PromptLens + row)
    valid = (slot >= 0) & (tl.load(IsPrefill + row) != 0) & (p < n // 32)
    base = tl.load(Table + row * TS + p, valid, -1)
    tl.store(Starts + ix, tl.load(QueryStarts + row) + p * 32)
    tl.store(Lengths + ix, 32)
    tl.store(BaseIds + ix, base)
    tl.store(HighIds + ix, tl.where(valid, slot * HC + p, -1))


@triton.jit
def _copy_input(
    K,
    V,
    L1K,
    L1V,
    Slots,
    PromptLens,
    SeqLens,
    IsPrefill,
    QueryStarts,
    KS0: tl.constexpr,
    KS1: tl.constexpr,
    VS0: tl.constexpr,
    VS1: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
):
    row = tl.program_id(0)
    h = tl.program_id(1)
    slot = tl.load(Slots + row)
    if slot >= 0:
        prompt = tl.load(PromptLens + row)
        pre = tl.load(IsPrefill + row)
        seq = tl.load(SeqLens + row)
        start = tl.load(QueryStarts + row)
        t = tl.arange(0, 32)
        d = tl.arange(0, D)
        count = tl.where(pre != 0, prompt % 32, 1)
        src = start + tl.where(pre != 0, prompt // 32 * 32, 0) + t
        dest = tl.where(pre != 0, t, (seq - 1 - prompt // 32 * 32) % 128 + t)
        k = tl.load(K + src[:, None] * KS0 + h * KS1 + d[None, :], t[:, None] < count, 0)
        v = tl.load(V + src[:, None] * VS0 + h * VS1 + d[None, :], t[:, None] < count, 0)
        ix = ((slot * 128 + dest[:, None]) * HK + h) * D + d[None, :]
        tl.store(L1K + ix, k, t[:, None] < count)
        tl.store(L1V + ix, v, t[:, None] < count)


@triton.jit
def _plan_migration(
    Slots,
    PromptLens,
    SeqLens,
    IsPrefill,
    Table,
    HotTable,
    Owners,
    Scores,
    EMA,
    Starts,
    Lengths,
    BaseIds,
    HighIds,
    Error,
    TS: tl.constexpr,
    MP: tl.constexpr,
    HC: tl.constexpr,
    HK: tl.constexpr,
    PAD: tl.constexpr,
    CMIN: tl.constexpr,
    CMAX: tl.constexpr,
    BETA: tl.constexpr,
    Rows=None,
):
    task = tl.program_id(0)
    row = task
    if Rows is not None:
        row = tl.load(Rows + task)
    j = tl.arange(0, 4)
    tl.store(BaseIds + task * 4 + j, -1)
    tl.store(HighIds + task * 4 + j, -1)
    if row < 0:
        return
    slot = tl.load(Slots + row)
    pos = tl.load(SeqLens + row) - 1
    pp = tl.load(PromptLens + row) // 32
    active = (slot >= 0) & (tl.load(IsPrefill + row) == 0)
    migrate = active & (pos > pp * 32) & ((pos - pp * 32) % 128 == 0)
    if migrate:
        i = tl.arange(0, PAD)
        owner = tl.load(Owners + slot * HC + i, i < HC, -1)
        score = tl.full((PAD,), -float("inf"), tl.float32)
        for h in range(HK):
            score = tl.maximum(
                score, tl.load(Scores + (slot * HK + h) * HC + i, i < HC, -float("inf"))
            )
        occupied = (owner >= 0) & (i < HC)
        resident = tl.sum(occupied.to(tl.int32), 0)
        potential = resident + 4
        capacity = tl.minimum(CMAX, tl.maximum(CMIN, tl.load(EMA + slot) * BETA)).to(tl.int32)
        eligible = occupied & (score < float("inf"))
        protected = resident - tl.sum(eligible.to(tl.int32), 0)
        # Reserve four incoming pages alongside the protected prompt.
        floor = protected + 4
        hard_limit = tl.maximum(CMAX // 32, floor)
        soft_limit = tl.maximum(capacity // 32, floor)
        hard_needed = tl.maximum(0, potential - hard_limit)
        victim = tl.full((PAD,), False, tl.int1)
        if hard_needed > 0:
            bits = score.to(tl.int32, bitcast=True)
            ordered = tl.where(bits < 0, ~bits, bits ^ (-2147483648)).to(tl.uint32)
            key = ordered.to(tl.uint64) * PAD + i.to(tl.uint64)
            key = tl.where(eligible, key, tl.full((PAD,), 0xFFFFFFFFFFFFFFFF, tl.uint64))
            sorted_keys = tl.sort(key, descending=False)
            threshold = tl.sum(tl.where(i == hard_needed - 1, sorted_keys, 0), 0)
            victim = eligible & (key <= threshold)
        elif potential > soft_limit:
            # FIFO follows logical page age across physical slot reuse.
            soft_needed = potential - soft_limit
            key = owner.to(tl.uint64) * PAD + i.to(tl.uint64)
            key = tl.where(eligible, key, tl.full((PAD,), 0xFFFFFFFFFFFFFFFF, tl.uint64))
            sorted_keys = tl.sort(key, descending=False)
            threshold = tl.sum(tl.where(i == soft_needed - 1, sorted_keys, 0), 0)
            victim = eligible & (key <= threshold)
        remaining = tl.where(victim, -1, owner)
        free = (remaining < 0) & (i < HC)
        available = tl.sum(free.to(tl.int32), 0)
        if available >= 4:
            tl.store(HotTable + slot * MP + owner, -1, victim)
            rank = tl.cumsum(free.to(tl.int32), 0)
            allocate = free & (rank <= 4)
            startpage = pos // 32 - 4
            newlogical = startpage + rank - 1
            tl.store(HotTable + slot * MP + newlogical, slot * HC + i, allocate)
            tl.store(Owners + slot * HC + i, tl.where(allocate, newlogical, remaining), i < HC)
            for h in range(HK):
                tl.store(
                    Scores + (slot * HK + h) * HC + i,
                    tl.where(
                        (newlogical == pp) & (tl.load(PromptLens + row) % 32 != 0),
                        float("inf"),
                        -float("inf"),
                    ),
                    allocate,
                )
            for p in tl.static_range(4):
                high = tl.sum(tl.where(allocate & (rank == p + 1), slot * HC + i, 0), 0)
                base = tl.load(Table + row * TS + startpage + p)
                tl.store(Starts + task * 4 + p, slot * 128 + p * 32)
                tl.store(Lengths + task * 4 + p, 32)
                tl.store(BaseIds + task * 4 + p, base)
                tl.store(HighIds + task * 4 + p, high)
        else:
            tl.store(Error + slot, 1)
            tl.device_assert(available >= 4, "AdaKVQ protected pages exhausted hot capacity")


class LayerPool:
    """Persistent L1/L2 and scratch storage; vLLM allocates the L3 backing pages."""

    def __init__(
        self,
        slots,
        max_length,
        query_heads,
        kv_heads,
        dim=128,
        scale=None,
        device="cuda",
        policy=DEFAULT_POLICY,
        max_prompt_tokens=8191,
    ):
        if slots < 1 or max_length < 1 or query_heads % kv_heads:
            raise ValueError("Invalid cache capacity or grouped-query head count")
        if query_heads // kv_heads > 8:
            raise ValueError("AdaKVQ supports at most eight query heads per KV head")
        self.layout = PageLayout(kv_heads, dim)
        self.policy = policy
        self.slots = slots
        self.max_pages = math.ceil(max_length / 32)
        self.max_prompt_tokens = min(max_length, max_prompt_tokens)
        self.hot_capacity = policy.hot_pages(self.max_prompt_tokens)
        self.attention_capacity = policy.attention_pages(self.max_prompt_tokens)
        self.kv_heads = kv_heads
        self.query_heads = query_heads
        self.split_pages = 32
        self.scale = scale if scale is not None else dim**-0.5
        # Keep the reduction order fixed across physical pool sizes.
        self.hot_splits = math.ceil(self.attention_capacity / self.split_pages)
        self.max_splits = math.ceil(self.max_pages / self.split_pages) + self.hot_splits
        self.high = torch.empty(
            (slots * self.hot_capacity, self.layout.high_bytes),
            dtype=torch.uint8,
            device=device,
        )
        self.hot_table = torch.full(
            (slots, self.max_pages),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self.owners = torch.full(
            (slots, self.hot_capacity),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self.scores = torch.full(
            (slots, kv_heads, self.hot_capacity),
            -torch.inf,
            dtype=torch.float32,
            device=device,
        )
        self.ema = torch.zeros(slots, dtype=torch.float64, device=device)
        self.ema_initialized = torch.zeros(slots, dtype=torch.int32, device=device)
        self.error = torch.zeros(slots, dtype=torch.int32, device=device)
        self.l1k = torch.empty(
            (slots * 128, kv_heads, dim),
            dtype=torch.bfloat16,
            device=device,
        )
        self.l1v = torch.empty_like(self.l1k)
        self.partial = torch.empty(
            (slots, query_heads, self.max_splits, dim),
            dtype=torch.float32,
            device=device,
        )
        self.stats = torch.empty(
            (slots, query_heads, self.max_splits, 3),
            dtype=torch.float32,
            device=device,
        )
        self.distances = torch.empty(
            (slots, query_heads),
            dtype=torch.float32,
            device=device,
        )
        self.descriptors = [
            torch.empty(
                slots * max(4, self.max_prompt_tokens // 32), dtype=torch.int32, device=device
            )
            for _ in range(4)
        ]
        self.migration_descriptors = [x[: slots * 4] for x in self.descriptors]
        self.views = None
        self.runner_graph_locked = False

    def bind_base(self, base):
        if self.runner_graph_locked:
            raise RuntimeError("Cannot replace KV storage referenced by CUDA Graphs")
        self.base = base
        self.views = self.layout.views(base, self.high)

    def append(self, keys, values, meta):
        if meta.has_prefill:
            _prefill_state[(meta.num_reqs,)](
                meta.slots,
                meta.prompt_lens,
                meta.is_prefill,
                self.hot_table,
                self.owners,
                self.scores,
                self.ema,
                self.ema_initialized,
                self.max_pages,
                self.hot_capacity,
                self.kv_heads,
                triton.next_power_of_2(max(self.max_pages, self.hot_capacity)),
                num_warps=4,
            )
            n = meta.max_query_len // 32
            if n:
                desc = [x[: meta.num_reqs * n] for x in self.descriptors]
                _prefill_descriptors[(meta.num_reqs, n)](
                    meta.slots,
                    meta.prompt_lens,
                    meta.is_prefill,
                    meta.query_start_loc,
                    meta.block_table,
                    *desc,
                    meta.block_table.stride(0),
                    self.hot_capacity,
                    n,
                )
                dual_quantize(keys, values, *desc, self.views, self.layout)
        if meta.has_migration:
            rows = getattr(meta, "migration_rows", None)
            size = meta.num_reqs if rows is None else rows.numel()
            desc = [x[: size * 4] for x in self.migration_descriptors]
            _plan_migration[(size,)](
                meta.slots,
                meta.prompt_lens,
                meta.seq_lens,
                meta.is_prefill,
                meta.block_table,
                self.hot_table,
                self.owners,
                self.scores,
                self.ema,
                *desc,
                self.error,
                meta.block_table.stride(0),
                self.max_pages,
                self.hot_capacity,
                self.kv_heads,
                triton.next_power_of_2(self.hot_capacity),
                self.policy.min_tokens,
                self.policy.max_tokens,
                self.policy.capacity_beta,
                rows,
                num_warps=4,
                enable_fp_fusion=False,
                debug=True,
            )
            dual_quantize(self.l1k, self.l1v, *desc, self.views, self.layout)
        _copy_input[(meta.num_reqs, self.kv_heads)](
            keys,
            values,
            self.l1k,
            self.l1v,
            meta.slots,
            meta.prompt_lens,
            meta.seq_lens,
            meta.is_prefill,
            meta.query_start_loc,
            *keys.stride()[:2],
            *values.stride()[:2],
            self.kv_heads,
            self.layout.dim,
            num_warps=4,
        )
