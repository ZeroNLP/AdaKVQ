"""vLLM engine setup and runtime checks."""

import os
from dataclasses import asdict

from adakvq.config import DEFAULT_POLICY, CachePolicy

PRESETS = {
    "r1-qwen-14b": {"batch": 16, "top_k": -1, "stop_token_ids": [151643]},
    "r1-llama-8b": {"batch": 32, "top_k": -1, "stop_token_ids": [128001]},
    "qwen3-8b": {"batch": 32, "top_k": 20, "stop_token_ids": [151645, 151643]},
}


def add_engine_arguments(parser):
    parser.add_argument("--model", required=True, help="Local model directory")
    parser.add_argument("--preset", choices=PRESETS, required=True)
    parser.add_argument("--method", choices=("adakvq", "bf16"), default="adakvq")
    parser.add_argument("--batch-size", type=int, help="Maximum concurrent requests")
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--max-num-batched-tokens", type=int, default=24576)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--ema-alpha", type=float, default=DEFAULT_POLICY.ema_alpha)
    parser.add_argument("--capacity-beta", type=float, default=DEFAULT_POLICY.capacity_beta)
    parser.add_argument("--capacity-min", type=int, default=DEFAULT_POLICY.min_tokens)
    parser.add_argument("--capacity-max", type=int, default=DEFAULT_POLICY.max_tokens)


def policy_for(args):
    return CachePolicy(args.ema_alpha, args.capacity_beta, args.capacity_min, args.capacity_max)


def make_engine(args, max_prompt_tokens):
    # Set before importing vLLM: this backend attaches to the in-process V1 runner.
    os.environ["VLLM_USE_V1"] = "1"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch

    torch.set_num_threads(4)
    if args.method == "adakvq":
        from adakvq import install

        install(policy_for(args), max_prompt_tokens=max_prompt_tokens)
    from vllm import EngineArgs, LLMEngine

    return LLMEngine.from_engine_args(
        EngineArgs(
            model=args.model,
            tokenizer=args.model,
            dtype="bfloat16",
            kv_cache_dtype="auto",
            quantization=None,
            tensor_parallel_size=1,
            seed=args.seed,
            block_size=32,
            generation_config="vllm",
            max_model_len=args.max_model_len,
            max_num_seqs=args.batch_size or PRESETS[args.preset]["batch"],
            max_num_batched_tokens=args.max_num_batched_tokens,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
            disable_log_stats=True,
        )
    )


def scheduler_of(engine):
    return engine.engine_core.engine_core.scheduler


def audit_engine(engine, args):
    """Verify that the actual backend, KV format and request limit match the run."""
    import torch
    from vllm.attention.layer import Attention
    from vllm.config import get_layers_from_vllm_config

    runner = engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
    layers = get_layers_from_vllm_config(runner.vllm_config, Attention).values()
    implementations = {type(layer.impl) for layer in layers}
    dtypes = {cache.dtype for layer in layers for cache in layer.kv_cache}
    compressed = args.method == "adakvq"
    namespace = "adakvq." if compressed else "vllm."
    assert engine.model_config.dtype == torch.bfloat16 and engine.model_config.quantization is None
    assert dtypes == {torch.uint8 if compressed else torch.bfloat16}
    assert all(cls.__module__.startswith(namespace) for cls in implementations)
    assert runner.scheduler_config.max_num_seqs == args.batch_size
    info = dict(
        method=args.method,
        model=args.preset,
        gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
        gpu_name=torch.cuda.get_device_name(),
        weight_dtype=str(engine.model_config.dtype),
        kv_dtype=str(next(iter(dtypes))),
        attention=sorted(f"{cls.__module__}.{cls.__name__}" for cls in implementations),
        attention_layers=len(layers),
        kv_capacity_tokens=runner.cache_config.num_gpu_blocks * runner.cache_config.block_size,
        max_model_len=engine.model_config.max_model_len,
        max_num_seqs=runner.scheduler_config.max_num_seqs,
        max_num_batched_tokens=runner.scheduler_config.max_num_batched_tokens,
    )
    if compressed:
        policy = policy_for(args)
        assert all(layer.impl.pool.policy == policy for layer in layers)
        pool = next(iter(layers)).impl.pool
        info.update(
            policy=asdict(policy),
            hot_capacity_pages=pool.hot_capacity,
            max_prompt_tokens=pool.max_prompt_tokens,
        )
    return info
