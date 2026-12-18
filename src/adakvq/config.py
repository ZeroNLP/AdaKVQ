"""Shared method parameters and protected-prompt capacity accounting."""

from dataclasses import dataclass
import math


MAX_PREFILL_TOKENS = 8191


@dataclass(frozen=True)
class CachePolicy:
    ema_alpha: float = 0.5
    capacity_beta: float = 2.0
    min_tokens: int = 512
    max_tokens: int = 4096

    def __post_init__(self):
        if not math.isfinite(self.ema_alpha) or not 0 < self.ema_alpha <= 1:
            raise ValueError("ema_alpha must be finite and in (0, 1]")
        if not math.isfinite(self.capacity_beta) or self.capacity_beta <= 0:
            raise ValueError("capacity_beta must be finite and positive")
        if any(type(n) is not int or n < 128 or n % 32 for n in (self.min_tokens, self.max_tokens)):
            raise ValueError("Capacities must be integer multiples of 32 and at least 128")
        if self.min_tokens > self.max_tokens:
            raise ValueError("min_tokens cannot exceed max_tokens")

    @property
    def hard_pages(self):
        return self.max_tokens // 32

    def hot_pages(self, max_prompt_tokens):
        if max_prompt_tokens < 1:
            raise ValueError("max_prompt_tokens must be positive")
        return max(self.hard_pages, math.ceil(max_prompt_tokens / 32) + 4)

    def attention_pages(self, max_prompt_tokens):
        """Fixed partition count for all admitted prompt lengths."""
        return self.hot_pages(max(MAX_PREFILL_TOKENS, max_prompt_tokens))


DEFAULT_POLICY = CachePolicy()
