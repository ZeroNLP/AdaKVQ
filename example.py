import sys

import adakvq


def main():
    adakvq.install()
    from vllm import LLM, SamplingParams
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

    model = LLM(
        model=sys.argv[1],
        dtype="bfloat16",
        block_size=32,
        max_model_len=8192,
        max_num_batched_tokens=8192,
        max_num_seqs=1,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
    )
    messages = [{"role": "user", "content": "What is the sum of the first 100 positive integers?"}]
    result = model.chat(messages, SamplingParams(temperature=0, max_tokens=1024))
    print(result[0].outputs[0].text)
    cleanup_dist_env_and_memory()


if __name__ == "__main__":
    main()
