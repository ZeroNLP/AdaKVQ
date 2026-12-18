"""Fused BF16 -> K8/V4 and K2/V2 page construction; no demotion transcode."""

import triton
import triton.language as tl


@triton.jit
def _dual_page(
    K,
    V,
    Starts,
    Lengths,
    BaseIds,
    HighIds,
    K2,
    V2,
    KM,
    VM,
    K8,
    V4,
    KST: tl.constexpr,
    KSH: tl.constexpr,
    KSD: tl.constexpr,
    VST: tl.constexpr,
    VSH: tl.constexpr,
    VSD: tl.constexpr,
    BASE_BYTES: tl.constexpr,
    HIGH_BYTES: tl.constexpr,
    D: tl.constexpr,
):
    page = tl.program_id(0)
    head = tl.program_id(1)
    # Physical pools can exceed 2 GiB. Widen before multiplying byte strides;
    # an int32 product would wrap even though the page ID itself fits int32.
    dest = tl.load(BaseIds + page).to(tl.int64)
    if dest >= 0:
        high = tl.load(HighIds + page)
        start = tl.load(Starts + page)
        length = tl.load(Lengths + page)
        t = tl.arange(0, 32)
        d = tl.arange(0, D)
        k = tl.load(
            K + (start + t[:, None]) * KST + head * KSH + d[None, :] * KSD,
            mask=t[:, None] < length,
            other=0,
        ).to(tl.float32)
        v = tl.load(
            V + (start + t[:, None]) * VST + head * VSH + d[None, :] * VSD,
            mask=t[:, None] < length,
            other=0,
        ).to(tl.float32)
        kmin = tl.min(tl.where(t[:, None] < length, k, float("inf")), axis=0)
        kmax = tl.max(tl.where(t[:, None] < length, k, -float("inf")), axis=0)
        krange = kmax - kmin
        vmin = tl.min(v, axis=1)
        vrange = tl.max(v, axis=1) - vmin
        tl.store(KM + dest * (BASE_BYTES // 4) + head * D * 2 + d * 2, kmin)
        tl.store(KM + dest * (BASE_BYTES // 4) + head * D * 2 + d * 2 + 1, krange)
        tl.store(VM + dest * (BASE_BYTES // 4) + head * 32 * 2 + t * 2, vmin)
        tl.store(VM + dest * (BASE_BYTES // 4) + head * 32 * 2 + t * 2 + 1, vrange)
        k2 = (
            tl.minimum(
                tl.maximum(tl.div_rn(k - kmin[None, :], krange[None, :] / 3 + 1.0e-6), 0.0), 3.0
            )
            + 0.5
        ).to(tl.int32)
        v2 = (
            tl.minimum(
                tl.maximum(tl.div_rn(v - vmin[:, None], vrange[:, None] / 3 + 1.0e-6), 0.0), 3.0
            )
            + 0.5
        ).to(tl.int32)
        # A 16x16 MMA fragment has eight codes per lane, stored in a single halfword.
        shifts = tl.arange(0, 4) * 2
        kfrag = tl.permute(tl.reshape(k2, (2, 2, 8, 8, 2, 4, 2)), (0, 3, 2, 5, 4, 1, 6))
        vfrag = tl.permute(tl.reshape(tl.trans(v2), (8, 2, 8, 2, 2, 4, 2)), (0, 3, 2, 5, 4, 1, 6))
        pk2 = tl.sum(tl.reshape(kfrag, (1024, 4)) << shifts[None, :], 1)
        pv2 = tl.sum(tl.reshape(vfrag, (1024, 4)) << shifts[None, :], 1)
        offset = dest * BASE_BYTES + head * 1024 + tl.arange(0, 1024)
        tl.store(K2 + offset, pk2.to(tl.uint8))
        tl.store(V2 + offset, pv2.to(tl.uint8))
        if high >= 0:
            k8 = (
                tl.minimum(
                    tl.maximum(tl.div_rn(k - kmin[None, :], krange[None, :] / 255 + 1.0e-6), 0.0),
                    255.0,
                )
                + 0.5
            ).to(tl.int32)
            v4 = (
                tl.minimum(
                    tl.maximum(tl.div_rn(v - vmin[:, None], vrange[:, None] / 15 + 1.0e-6), 0.0),
                    15.0,
                )
                + 0.5
            ).to(tl.int32)
            # Pack each 16x16 MMA A fragment as [lane32, values8]. K is
            # [token, channel], V is [channel, token]; codes are unchanged.
            m = t[:, None]
            n = d[None, :]
            ki = (
                (m // 16 * (D // 16) + n // 16) * 256
                + (m % 8 * 4 + n % 8 // 2) * 8
                + (n // 8 % 2 * 4 + m // 8 % 2 * 2 + n % 2)
            )
            tl.store(K8 + high * HIGH_BYTES + head * 32 * D + ki, k8.to(tl.uint8))
            vt = tl.trans(v4)
            pv4 = tl.sum(tl.reshape(vt, (D, 16, 2)) << (tl.arange(0, 2)[None, None, :] * 4), 2)
            m = d[:, None]
            n = tl.arange(0, 16)[None, :] * 2
            vi = (
                (m // 16 * 2 + n // 16) * 256
                + (m % 8 * 4 + n % 8 // 2) * 8
                + (n // 8 % 2 * 4 + m // 8 % 2 * 2)
            )
            tl.store(V4 + high * HIGH_BYTES + head * 32 * (D // 2) + vi // 2, pv4.to(tl.uint8))


def dual_quantize(keys, values, starts, lengths, base_ids, high_ids, views, layout):
    """Keys/values [tokens, kv_heads, dim]; page descriptors are GPU tensors."""
    if starts.numel() == 0:
        return
    _dual_page[(starts.numel(), layout.heads)](
        keys,
        values,
        starts,
        lengths,
        base_ids,
        high_ids,
        *views,
        *keys.stride(),
        *values.stride(),
        layout.base_bytes,
        layout.high_bytes,
        layout.dim,
        num_warps=4,
        enable_fp_fusion=False,
    )
