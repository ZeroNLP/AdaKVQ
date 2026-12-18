"""AdaKVQ: compressed, dynamically tiered KV cache for Hopper GPUs."""

__version__ = "0.1.0"
from .config import CachePolicy, DEFAULT_POLICY

__all__ = ["CachePolicy", "DEFAULT_POLICY", "install"]


def install(policy=DEFAULT_POLICY, *, max_prompt_tokens=None):
    """Select AdaKVQ before constructing a vLLM engine in this process."""
    import os

    os.environ["VLLM_USE_V1"] = "1"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from .serving.vllm_backend import install as install_backend

    install_backend(policy, max_prompt_tokens)
