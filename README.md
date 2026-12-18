# AdaKVQ

This repository provides the implementation of **AdaKVQ: Adaptive Mixed-Precision KV Cache Quantization For Efficient Reasoning Models** (NeurIPS 2026).

AdaKVQ runs on NVIDIA Hopper GPUs and uses three KV cache tiers (BF16, K8/V4, and K2/V2).

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -e '.[eval]'
uv pip install --no-deps --target .deps/triton-3.6.0 'triton==3.6.0'
MODEL=/path/to/Qwen3-8B
python example.py "$MODEL"
```

## Evaluation

```bash
python -m eval --model "$MODEL" --preset qwen3-8b --task aime --method adakvq
python -m eval --model "$MODEL" --preset qwen3-8b --task aime --method bf16
```

Supported tasks: `aime`, `math500`, and `gpqa`.

### LiveCodeBench data preparation

Extract questions from local LiveCodeBench v6 shards:

```bash
python eval/extract_lcb.py /path/to/v6 > data.jsonl
```

## License

Released under the [MIT License](LICENSE).
