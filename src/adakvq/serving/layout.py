"""Packed page sizes; K uses per-channel and V uses per-token min/range."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PageLayout:
    heads: int
    dim: int = 128
    page: int = 32

    def __post_init__(self):
        if self.heads < 1 or self.dim != 128 or self.page != 32:
            raise ValueError("AdaKVQ requires head_dim=128 and 32-token pages")

    @property
    def low_bytes(self):
        return self.heads * self.page * self.dim // 4

    @property
    def key_meta_bytes(self):
        return self.heads * self.dim * 8

    @property
    def value_meta_bytes(self):
        return self.heads * self.page * 8

    @property
    def base_bytes(self):
        return 2 * self.low_bytes + self.key_meta_bytes + self.value_meta_bytes

    @property
    def high_k_bytes(self):
        return self.heads * self.page * self.dim

    @property
    def high_bytes(self):
        return self.high_k_bytes * 3 // 2

    def views(self, base, high):
        lo = self.low_bytes
        mk = 2 * lo
        mv = mk + self.key_meta_bytes
        return (
            base[:, :lo],
            base[:, lo : 2 * lo],
            base[:, mk:mv].view(torch.float32),
            base[:, mv:].view(torch.float32),
            high[:, : self.high_k_bytes],
            high[:, self.high_k_bytes :],
        )
