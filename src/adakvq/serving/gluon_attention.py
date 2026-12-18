"""One-warp packed KV attention; compile with isolated Triton 3.6.

K @ Q.T and V.T @ P place GQA query heads on MMA N=8.
"""

from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import mma_v2, async_copy


@g.jit
def _fragment_index(m, n, TILES: gl.constexpr):
    return (
        (m // 16 * TILES + n // 16) * 256
        + (m % 8 * 4 + n % 8 // 2) * 8
        + (n // 8 % 2 * 4 + m // 8 % 2 * 2 + n % 2)
    )


@g.jit
def _cold_key(K2, KM, base, head, BB: gl.constexpr, D: gl.constexpr, A: gl.constexpr):
    t = gl.arange(0, 32, layout=gl.SliceLayout(1, A))
    d = gl.arange(0, D, layout=gl.SliceLayout(0, A))
    km = gl.load(KM + base * (BB // 4) + head * D * 2 + d * 2)
    kr = gl.load(KM + base * (BB // 4) + head * D * 2 + d * 2 + 1)
    idx = _fragment_index(t[:, None], d[None, :], 8)
    packed = gl.load(K2 + base.to(gl.int64) * BB + head * 1024 + idx // 4)
    code = ((packed >> ((idx % 4) * 2)) & 3).to(gl.float32)
    return (code * (kr[None, :] / 3.0 + 1.0e-6) + km[None, :]).to(gl.bfloat16)


@g.jit
def _cold_value(V2, VM, base, head, BB: gl.constexpr, D: gl.constexpr, A: gl.constexpr):
    d = gl.arange(0, D, layout=gl.SliceLayout(1, A))
    t = gl.arange(0, 32, layout=gl.SliceLayout(0, A))
    vm = gl.load(VM + base * (BB // 4) + head * 32 * 2 + t * 2)
    vr = gl.load(VM + base * (BB // 4) + head * 32 * 2 + t * 2 + 1)
    idx = _fragment_index(d[:, None], t[None, :], 2)
    packed = gl.load(V2 + base.to(gl.int64) * BB + head * 1024 + idx // 4)
    code = ((packed >> ((idx % 4) * 2)) & 3).to(gl.float32)
    return (code * (vr[None, :] / 3.0 + 1.0e-6) + vm[None, :]).to(gl.bfloat16)


@g.jit
def _prefetch_high(
    K8,
    V4,
    KM,
    VM,
    Table,
    Owners,
    ks,
    vs,
    kms,
    vms,
    row,
    slot,
    head,
    p,
    end,
    pages,
    TS: gl.constexpr,
    HC: gl.constexpr,
    HB: gl.constexpr,
    D: gl.constexpr,
    BB: gl.constexpr,
):
    logical = gl.load(Owners + slot * HC + p, p < end, -1)
    valid = (p < end) & (logical >= 0) & (logical < pages)
    base = gl.load(Table + row * TS + logical, valid, 0)
    hot = slot * HC + p
    offset_k = gl.arange(0, 1024, layout=gl.BlockedLayout([4], [32], [1], [0]))
    offset_v = gl.arange(0, 512, layout=gl.BlockedLayout([4], [32], [1], [0]))
    async_copy.async_copy_global_to_shared(
        ks, K8.to(gl.pointer_type(gl.uint32)) + hot * (HB // 4) + head * 1024 + offset_k, valid
    )
    async_copy.async_copy_global_to_shared(
        vs, V4.to(gl.pointer_type(gl.uint32)) + hot * (HB // 4) + head * 512 + offset_v, valid
    )
    offset_km = gl.arange(0, 256, layout=gl.BlockedLayout([4], [32], [1], [0]))
    offset_vm = gl.arange(0, 64, layout=gl.BlockedLayout([4], [32], [1], [0]))
    async_copy.async_copy_global_to_shared(
        kms, KM + base * (BB // 4) + head * 256 + offset_km, valid
    )
    async_copy.async_copy_global_to_shared(
        vms, VM + base * (BB // 4) + head * 64 + offset_vm, valid
    )
    async_copy.commit_group()
    return logical, valid


@g.jit
def _shared_key(ks, kms, A: gl.constexpr):
    packed_layout: gl.constexpr = gl.BlockedLayout([2, 4], [32, 1], [1, 1], [1, 0])
    packed = ks.load(gl.SliceLayout(1, packed_layout))
    shift = gl.arange(0, 4, layout=gl.SliceLayout(0, packed_layout)) * 8
    code = (packed[:, None] >> shift[None, :]) & 255
    code = code.reshape((2, 8, 8, 4, 2, 2, 2)).permute((0, 5, 2, 1, 4, 3, 6)).reshape((32, 128))
    code = gl.convert_layout(code, A).to(gl.float32)
    kvmeta = kms.load(gl.BlockedLayout([2], [32], [1], [0])).reshape((128, 2))
    km, kr = gl.split(kvmeta)
    km = gl.convert_layout(km, gl.SliceLayout(0, A))
    kr = gl.convert_layout(kr, gl.SliceLayout(0, A))
    return (code * (kr[None, :] / 255.0 + 1.0e-6) + km[None, :]).to(gl.bfloat16)


@g.jit
def _shared_value(vs, vms, A: gl.constexpr):
    packed_layout: gl.constexpr = gl.BlockedLayout([1, 8], [32, 1], [1, 1], [1, 0])
    packed = vs.load(gl.SliceLayout(1, packed_layout))
    shift = gl.arange(0, 8, layout=gl.SliceLayout(0, packed_layout)) * 4
    code = (packed[:, None] >> shift[None, :]) & 15
    code = code.reshape((8, 2, 8, 4, 2, 2, 2)).permute((0, 5, 2, 1, 4, 3, 6)).reshape((128, 32))
    code = gl.convert_layout(code, A).to(gl.float32)
    vvmeta = vms.load(gl.BlockedLayout([2], [32], [1], [0])).reshape((32, 2))
    vm, vr = gl.split(vvmeta)
    vm = gl.convert_layout(vm, gl.SliceLayout(0, A))
    vr = gl.convert_layout(vr, gl.SliceLayout(0, A))
    return (code * (vr[None, :] / 15.0 + 1.0e-6) + vm[None, :]).to(gl.bfloat16)


@g.jit
def _prefetch_cold(
    K2,
    V2,
    KM,
    VM,
    Table,
    HotTable,
    ks,
    vs,
    kms,
    vms,
    row,
    slot,
    head,
    p,
    begin,
    end,
    cold_mask,
    TS: gl.constexpr,
    MP: gl.constexpr,
    BB: gl.constexpr,
    COLD_MASK: gl.constexpr,
):
    valid = p < end
    if COLD_MASK:
        # The final masked prefetch can point one page past a full split.
        valid = valid & (((cold_mask >> ((p - begin) & 31)) & 1) != 0)
    else:
        hot = gl.load(HotTable + slot * MP + p, valid, 0)
        valid = valid & (hot < 0)
    base = gl.load(Table + row * TS + p, valid, 0)
    packed = gl.arange(0, 512, layout=gl.BlockedLayout([8], [32], [1], [0]))
    meta_v = gl.arange(0, 64, layout=gl.BlockedLayout([4], [32], [1], [0]))
    async_copy.async_copy_global_to_shared(
        ks, K2.to(gl.pointer_type(gl.uint16)) + base * (BB // 2) + head * 512 + packed, valid
    )
    async_copy.async_copy_global_to_shared(
        vs, V2.to(gl.pointer_type(gl.uint16)) + base * (BB // 2) + head * 512 + packed, valid
    )
    meta_k = gl.arange(0, 256, layout=gl.BlockedLayout([4], [32], [1], [0]))
    async_copy.async_copy_global_to_shared(kms, KM + base * (BB // 4) + head * 256 + meta_k, valid)
    async_copy.async_copy_global_to_shared(vms, VM + base * (BB // 4) + head * 64 + meta_v, valid)
    async_copy.commit_group()
    return valid


@g.jit
def _shared_cold_key(ks, kms, A: gl.constexpr):
    packed_layout: gl.constexpr = gl.BlockedLayout([1, 8], [32, 1], [1, 1], [1, 0])
    packed = ks.load(gl.SliceLayout(1, packed_layout))
    shift = gl.arange(0, 8, layout=gl.SliceLayout(0, packed_layout)) * 2
    code = (packed[:, None].to(gl.uint32) >> shift[None, :]) & 3
    code = code.reshape((2, 8, 8, 4, 2, 2, 2)).permute((0, 5, 2, 1, 4, 3, 6)).reshape((32, 128))
    code = gl.convert_layout(code, A).to(gl.float32)
    meta_layout: gl.constexpr = gl.SliceLayout(0, gl.BlockedLayout([1, 4], [8, 4], [1, 1], [1, 0]))
    metadata = kms.load(meta_layout).reshape((128, 2))
    km, kr = gl.split(metadata)
    km = gl.convert_layout(km, gl.SliceLayout(0, A))
    kr = gl.convert_layout(kr, gl.SliceLayout(0, A))
    return (code * (kr[None, :] / 3.0 + 1.0e-6) + km[None, :]).to(gl.bfloat16)


@g.jit
def _shared_cold_value(vs, vms, A: gl.constexpr):
    packed_layout: gl.constexpr = gl.BlockedLayout([1, 8], [32, 1], [1, 1], [1, 0])
    packed = vs.load(gl.SliceLayout(1, packed_layout))
    shift = gl.arange(0, 8, layout=gl.SliceLayout(0, packed_layout)) * 2
    code = (packed[:, None].to(gl.uint32) >> shift[None, :]) & 3
    code = code.reshape((8, 2, 8, 4, 2, 2, 2)).permute((0, 5, 2, 1, 4, 3, 6)).reshape((128, 32))
    code = gl.convert_layout(code, A).to(gl.float32)
    meta_layout: gl.constexpr = gl.SliceLayout(0, gl.BlockedLayout([1, 4], [8, 4], [1, 1], [1, 0]))
    metadata = vms.load(meta_layout).reshape((32, 2))
    vm, vr = gl.split(metadata)
    vm = gl.convert_layout(vm, gl.SliceLayout(0, A))
    vr = gl.convert_layout(vr, gl.SliceLayout(0, A))
    return (code * (vr[None, :] / 3.0 + 1.0e-6) + vm[None, :]).to(gl.bfloat16)


@g.jit
def partial_gluon(
    Q,
    Slots,
    QueryStarts,
    SeqLens,
    PromptLens,
    IsPrefill,
    Table,
    HotTable,
    Owners,
    K2,
    V2,
    KM,
    VM,
    K8,
    V4,
    L1K,
    L1V,
    Scores,
    Partial,
    Stats,
    ColdJobs,
    QS0: gl.constexpr,
    QS1: gl.constexpr,
    TS: gl.constexpr,
    MP: gl.constexpr,
    BB: gl.constexpr,
    HB: gl.constexpr,
    HC: gl.constexpr,
    HQ: gl.constexpr,
    HK: gl.constexpr,
    D: gl.constexpr,
    GROUP: gl.constexpr,
    STRIDE: gl.constexpr,
    NHOT: gl.constexpr,
    SP: gl.constexpr,
    SCALE: gl.constexpr,
    HIGH: gl.constexpr,
    RAGGED: gl.constexpr = False,
    COLD_MASK: gl.constexpr = False,
    HIGH_ORDER: gl.constexpr = False,
    COLD_PREFETCH: gl.constexpr = False,
):
    gl.static_assert(GROUP <= 8)
    gl.static_assert(D == 128)
    gl.static_assert(not HIGH_ORDER or HIGH == 1)
    head = gl.program_id(0) if RAGGED or HIGH_ORDER else gl.program_id(1)
    if RAGGED:
        gl.static_assert(HIGH == 0)
        job = gl.load(ColdJobs + gl.program_id(1))
        row = job >> 16
        split = job & 65535
        slot = gl.load(Slots + row, job >= 0, -1)
    else:
        row = gl.program_id(2) if HIGH_ORDER else gl.program_id(0)
        split = gl.program_id(1) if HIGH_ORDER else gl.program_id(2)
        slot = gl.load(Slots + row)
    if HIGH and (HC + SP - 1) // SP + 1 < NHOT:
        # Map the final program to the original L1 split. Empty slots remain masked.
        split = gl.where(split == (HC + SP - 1) // SP, NHOT - 1, split)
    pre = gl.load(IsPrefill + row, slot >= 0, 1)
    if slot >= 0 and pre == 0:
        mma: gl.constexpr = gl.NVMMADistributedLayout(
            version=[2, 0], warps_per_cta=[1, 1], instr_shape=[16, 8]
        )
        a: gl.constexpr = gl.DotOperandLayout(0, mma, 2)
        b: gl.constexpr = gl.DotOperandLayout(1, mma, 2)
        seq = gl.load(SeqLens + row)
        pb = gl.load(PromptLens + row) // 32 * 32
        hist = pb + (seq - 1 - pb) // 128 * 128
        pages = hist // 32
        nl1 = seq - hist
        qrow = gl.load(QueryStarts + row)
        qd = gl.arange(0, D, layout=gl.SliceLayout(1, b))
        qg = gl.arange(0, 8, layout=gl.SliceLayout(0, b))
        q = gl.load(
            Q + qrow * QS0 + (head * GROUP + qg[None, :]) * QS1 + qd[:, None],
            qg[None, :] < GROUP,
            0,
        )
        t = gl.arange(0, 32, layout=gl.SliceLayout(1, mma))
        heads = gl.arange(0, 8, layout=gl.SliceLayout(0, mma))
        m = gl.full((8,), -float("inf"), gl.float32, gl.SliceLayout(0, mma))
        mass = gl.zeros((8,), gl.float32, gl.SliceLayout(0, mma))
        distance = gl.zeros((8,), gl.float32, gl.SliceLayout(0, mma))
        acc = gl.zeros((D, 8), gl.float32, mma)
        end = gl.minimum((split + 1) * SP, HC if HIGH else pages)
        begin = split * SP
        if not HIGH and COLD_MASK:
            gl.static_assert(SP == 32)
            bit = gl.arange(0, 32, layout=gl.BlockedLayout([1], [32], [1], [0]))
            is_cold = gl.load(HotTable + slot * MP + begin + bit, begin + bit < end, 0) < 0
            one = gl.full((32,), 1, gl.uint32, gl.BlockedLayout([1], [32], [1], [0]))
            cold_mask = gl.sum(gl.where(is_cold, one << bit, 0), 0)
            end = gl.where(cold_mask == 0, begin, end)
        if HIGH:
            ks = gl.allocate_shared_memory(
                gl.uint32, (2, 1024), gl.SwizzledSharedLayout(1, 1, 1, [0])
            )
            vs = gl.allocate_shared_memory(
                gl.uint32, (2, 512), gl.SwizzledSharedLayout(1, 1, 1, [0])
            )
            kms = gl.allocate_shared_memory(
                gl.float32, (2, 256), gl.SwizzledSharedLayout(1, 1, 1, [0])
            )
            vms = gl.allocate_shared_memory(
                gl.float32, (2, 64), gl.SwizzledSharedLayout(1, 1, 1, [0])
            )
            logical, valid = _prefetch_high(
                K8,
                V4,
                KM,
                VM,
                Table,
                Owners,
                ks.index(0),
                vs.index(0),
                kms.index(0),
                vms.index(0),
                row,
                slot,
                head,
                begin,
                end,
                pages,
                TS,
                HC,
                HB,
                D,
                BB,
            )
        elif COLD_PREFETCH:
            ks = gl.allocate_shared_memory(
                gl.uint16, (2, 512), gl.SwizzledSharedLayout(1, 1, 1, [0])
            )
            vs = gl.allocate_shared_memory(
                gl.uint16, (2, 512), gl.SwizzledSharedLayout(1, 1, 1, [0])
            )
            kms = gl.allocate_shared_memory(
                gl.float32, (2, 256), gl.SwizzledSharedLayout(1, 1, 1, [0])
            )
            vms = gl.allocate_shared_memory(
                gl.float32, (2, 64), gl.SwizzledSharedLayout(1, 1, 1, [0])
            )
            if not COLD_MASK:
                cold_mask = 0
            valid = _prefetch_cold(
                K2,
                V2,
                KM,
                VM,
                Table,
                HotTable,
                ks.index(0),
                vs.index(0),
                kms.index(0),
                vms.index(0),
                row,
                slot,
                head,
                begin,
                begin,
                end,
                cold_mask,
                TS,
                MP,
                BB,
                COLD_MASK,
            )
        for p in range(begin, end):
            if HIGH:
                stage = (p - begin) % 2
                async_copy.wait_group(0)
                gl.inline_asm_elementwise(
                    "bar.warp.sync 0xffffffff; mov.u32 $0, $1;",
                    constraints="=r,r",
                    args=[gl.arange(0, 32, layout=gl.BlockedLayout([1], [32], [1], [0]))],
                    dtype=gl.int32,
                    is_pure=False,
                    pack=1,
                )
                next_logical, next_valid = _prefetch_high(
                    K8,
                    V4,
                    KM,
                    VM,
                    Table,
                    Owners,
                    ks.index(1 - stage),
                    vs.index(1 - stage),
                    kms.index(1 - stage),
                    vms.index(1 - stage),
                    row,
                    slot,
                    head,
                    p + 1,
                    end,
                    pages,
                    TS,
                    HC,
                    HB,
                    D,
                    BB,
                )
            elif COLD_PREFETCH:
                stage = (p - begin) % 2
                async_copy.wait_group(0)
                gl.inline_asm_elementwise(
                    "bar.warp.sync 0xffffffff; mov.u32 $0, $1;",
                    constraints="=r,r",
                    args=[gl.arange(0, 32, layout=gl.BlockedLayout([1], [32], [1], [0]))],
                    dtype=gl.int32,
                    is_pure=False,
                    pack=1,
                )
                next_valid = _prefetch_cold(
                    K2,
                    V2,
                    KM,
                    VM,
                    Table,
                    HotTable,
                    ks.index(1 - stage),
                    vs.index(1 - stage),
                    kms.index(1 - stage),
                    vms.index(1 - stage),
                    row,
                    slot,
                    head,
                    p + 1,
                    begin,
                    end,
                    cold_mask,
                    TS,
                    MP,
                    BB,
                    COLD_MASK,
                )
                logical = p
            else:
                logical = p
                if COLD_MASK:
                    valid = ((cold_mask >> (p - begin)) & 1) != 0
                else:
                    valid = gl.load(HotTable + slot * MP + p) < 0
            if valid:
                if not HIGH and not COLD_PREFETCH:
                    base = gl.load(Table + row * TS + logical)
                if HIGH:
                    key = _shared_key(ks.index(stage), kms.index(stage), a)
                    logits = mma_v2(key, q, gl.zeros((32, 8), gl.float32, mma)) * SCALE
                elif COLD_PREFETCH:
                    key = _shared_cold_key(ks.index(stage), kms.index(stage), a)
                    logits = mma_v2(key, q, gl.zeros((32, 8), gl.float32, mma)) * SCALE
                else:
                    key = _cold_key(K2, KM, base, head, BB, D, a)
                    logits = mma_v2(key, q, gl.zeros((32, 8), gl.float32, mma)) * SCALE
                newm = gl.maximum(m, gl.max(logits, 0))
                alpha = gl.exp(m - newm)
                prob = gl.exp(logits - newm[None, :])
                mass = mass * alpha + gl.sum(prob, 0)
                distance = distance * alpha + gl.sum(
                    prob * (seq - 1 - logical * 32 - t[:, None]), 0
                )
                if HIGH:
                    value = _shared_value(vs.index(stage), vms.index(stage), a)
                elif COLD_PREFETCH:
                    value = _shared_cold_value(vs.index(stage), vms.index(stage), a)
                else:
                    value = _cold_value(V2, VM, base, head, BB, D, a)
                prob_b = gl.convert_layout(prob.to(gl.bfloat16), b)
                # Preserve the separate FP32 PV accumulation order.
                pv = mma_v2(value, prob_b, gl.zeros((D, 8), gl.float32, mma))
                acc = acc * alpha[None, :] + pv
                m = newm
                if HIGH:
                    page_score = gl.max(
                        gl.max(gl.where(heads[None, :] < GROUP, logits, -float("inf")), 0), 0
                    )
                    sptr = Scores + (slot * HK + head) * HC + p
                    old = gl.load(sptr)
                    gl.store(sptr, gl.maximum(old - 0.5, page_score))
            if HIGH:
                logical = next_logical
                valid = next_valid
            elif COLD_PREFETCH:
                valid = next_valid
        if HIGH or COLD_PREFETCH:
            async_copy.wait_group(0)
            gl.inline_asm_elementwise(
                "bar.warp.sync 0xffffffff; mov.u32 $0, $1;",
                constraints="=r,r",
                args=[gl.arange(0, 32, layout=gl.BlockedLayout([1], [32], [1], [0]))],
                dtype=gl.int32,
                is_pure=False,
                pack=1,
            )
        if HIGH and split == NHOT - 1:
            kt = gl.arange(0, 32, layout=gl.SliceLayout(1, a))
            kd = gl.arange(0, D, layout=gl.SliceLayout(0, a))
            vd = gl.arange(0, D, layout=gl.SliceLayout(1, a))
            vt = gl.arange(0, 32, layout=gl.SliceLayout(0, a))
            for start in range(0, nl1, 32):
                ki = (slot * 128 * HK + head) * D + (start + kt[:, None]) * HK * D + kd[None, :]
                key = gl.load(L1K + ki, (start + kt[:, None]) < nl1, 0)
                logits = mma_v2(key, q, gl.zeros((32, 8), gl.float32, mma)) * SCALE
                logits = gl.where((start + t[:, None]) < nl1, logits, -float("inf"))
                newm = gl.maximum(m, gl.max(logits, 0))
                alpha = gl.exp(m - newm)
                prob = gl.exp(logits - newm[None, :])
                mass = mass * alpha + gl.sum(prob, 0)
                distance = distance * alpha + gl.sum(
                    prob * (seq - 1 - hist - start - t[:, None]), 0
                )
                vi = (slot * 128 * HK + head) * D + (start + vt[None, :]) * HK * D + vd[:, None]
                value = gl.load(L1V + vi, (start + vt[None, :]) < nl1, 0)
                pv = mma_v2(
                    value,
                    gl.convert_layout(prob.to(gl.bfloat16), b),
                    gl.zeros((D, 8), gl.float32, mma),
                )
                acc = acc * alpha[None, :] + pv
                m = newm
        target = split if HIGH else NHOT + split
        ix = (row * HQ + head * GROUP + heads) * STRIDE + target
        od = gl.arange(0, D, layout=gl.SliceLayout(1, mma))
        gl.store(Partial + ix[None, :] * D + od[:, None], acc, heads[None, :] < GROUP)
        gl.store(Stats + ix * 3, m, heads < GROUP)
        gl.store(Stats + ix * 3 + 1, mass, heads < GROUP)
        gl.store(Stats + ix * 3 + 2, distance, heads < GROUP)
