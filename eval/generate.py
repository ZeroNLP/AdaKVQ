"""One independent vLLM V1 engine per GPU, with resumable single-sample requests."""

import importlib.metadata
import multiprocessing as mp
import os
import time
from contextlib import ExitStack
from multiprocessing.connection import wait
from pathlib import Path

from adakvq.config import MAX_PREFILL_TOKENS
from .engine import PRESETS, audit_engine, make_engine, scheduler_of

from .storage import ROOT, atomic_json, bind_json, digest, file_hash, load_run, lock, read_json


def encode(tokenizer, messages, preset):
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if preset.startswith("r1-") and not prompt.rstrip().endswith("<think>"):
        prompt += "<think>\n"
    return tokenizer.encode(prompt, add_special_tokens=False)


def shard(samples, repeats, dp, rank):
    return [
        s
        for s in sorted(samples, key=lambda s: s["repeat_id"])
        if (s["repeat_id"] if repeats % dp == 0 else s["index"]) % dp == rank
    ]


def seed_for(s, base):
    index = s["year"] * 100 + s["index_in_year"] if "year" in s else s["question_index"]
    return base + index + 1_000_000 * s["repeat_id"]


def fit(args, longest):
    if args.batch_size is None:
        args.batch_size = PRESETS[args.preset]["batch"]
    if args.batch_size < 1 or longest > min(
        MAX_PREFILL_TOKENS, args.max_num_batched_tokens - args.batch_size + 1
    ):
        raise ValueError("The longest prompt must fit alongside one decode token per other slot")
    args.max_prompt_tokens = longest
    required = longest + max(args.max_tokens, args.warmup_tokens)
    if args.max_model_len is None:
        args.max_model_len = max(33419, required)
    if args.max_model_len < required:
        raise ValueError(f"Need --max-model-len >= {required}")


def commit(run, sample, result, prompt, tokenizer, seed, started, model):
    answer = result.outputs[0]
    if list(result.prompt_token_ids) != prompt or answer.finish_reason not in ("stop", "length"):
        raise ValueError(f"Invalid generation for {result.request_id}")
    ids = list(answer.token_ids)
    text = tokenizer.decode(ids, skip_special_tokens=True)
    reasoning, _, final = text.partition("</think>")
    record = dict(
        sample_id=sample["sample_id"],
        question_id=sample["question_id"],
        request_id=result.request_id,
        started_at=started,
        finished_at=time.time(),
        model=model,
        seed=seed,
        question_sha256=sample["question_sha256"],
        finish_reason=answer.finish_reason,
        stop_reason=answer.stop_reason,
        prompt_token_ids=prompt,
        output_token_ids=ids,
        native_text=answer.text,
        reasoning_content=reasoning,
        content=final,
        usage=dict(
            prompt_tokens=len(prompt),
            completion_tokens=len(ids),
            total_tokens=len(prompt) + len(ids),
        ),
    )
    atomic_json(run / "generations" / f"{sample['sample_id']}.json.gz", record)


def pending(run, sample, ids, seed):
    path = run / "generations" / f"{sample['sample_id']}.json.gz"
    if not path.exists():
        return True
    record = read_json(path)
    if (
        record["seed"] != seed
        or record["prompt_token_ids"] != ids
        or record["question_sha256"] != sample["question_sha256"]
    ):
        raise ValueError(f"Input changed for {path}")
    return False


def worker(args, runs, devices, rank):
    gpu = devices[rank]
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu, TORCHINDUCTOR_COMPILE_THREADS="2")
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "adakvq" / gpu
    for key in ("TRITON_CACHE_DIR", "VLLM_CACHE_ROOT", "TORCHINDUCTOR_CACHE_DIR"):
        os.environ[key] = str(cache / key.lower())
    with (args.output / f"dp{rank}.log").open("a") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    engine = None
    preset = PRESETS[args.preset]
    for run in runs:
        manifest, samples = load_run(run)
        work = shard(samples, manifest["repeats"], len(devices), rank)
        tokens = read_json(run / "inputs.json")
        config = read_json(run / "generation.json")
        if (
            digest(tokens) != config["input_sha256"]
            or digest(manifest) != config["manifest_sha256"]
        ):
            raise ValueError(f"Frozen inputs changed for {run}")
        requests = []
        for s in work:
            ids = tokens[s["question_index"]]
            seed = seed_for(s, args.seed)
            if pending(run, s, ids, seed):
                requests.append((s, ids, seed))
        if not requests:
            continue
        out = run / f"dp{rank}"
        out.mkdir(exist_ok=True)
        first_task = engine is None
        if first_task:
            engine = make_engine(args, max_prompt_tokens=args.max_prompt_tokens)
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        atomic_json(out / "runtime.json", dict(audit_engine(engine, args), replica=rank))
        params = dict(
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=preset["top_k"],
            n=1,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        if args.warmup_tokens and first_task:
            for i, prompt in enumerate(tokens[: args.batch_size]):
                engine.add_request(
                    f"warm-{run.name}-{i}",
                    dict(prompt_token_ids=prompt),
                    SamplingParams(
                        **params,
                        seed=10_000_000 + i,
                        ignore_eos=True,
                        max_tokens=args.warmup_tokens,
                        min_tokens=args.warmup_tokens,
                    ),
                )
            while engine.has_unfinished_requests():
                engine.step()
        started = time.time()
        live = {}
        for s, ids, seed in requests:
            rid = run.name + "-" + s["sample_id"]
            live[rid] = (s, ids, seed)
            engine.add_request(
                rid,
                dict(prompt_token_ids=ids),
                SamplingParams(
                    **params,
                    seed=seed,
                    max_tokens=args.max_tokens,
                    stop_token_ids=preset["stop_token_ids"],
                ),
            )
        scheduler = scheduler_of(engine)
        peak = completed_tokens = 0
        last = started
        while engine.has_unfinished_requests():
            results = engine.step()
            peak = max(peak, len(scheduler.running) + len(results))
            for result in results:
                if result.finished:
                    s, ids, seed = live.pop(result.request_id)
                    commit(run, s, result, ids, tokenizer, seed, started, args.preset)
                    completed_tokens += len(result.outputs[0].token_ids)
            now = time.time()
            if not live or now - last >= 10:
                last = now
                generated = completed_tokens + sum(
                    r.num_output_tokens for r in scheduler.requests.values()
                )
                atomic_json(
                    out / "progress.json",
                    dict(
                        completed=len(work) - len(live),
                        expected=len(work),
                        running=len(scheduler.running),
                        waiting=len(scheduler.waiting),
                        peak_running=peak,
                        generated_tokens=generated,
                        elapsed_seconds=now - started,
                        tokens_per_second=generated / (now - started),
                    ),
                )
        if live:
            raise RuntimeError(f"{len(live)} unfinished requests")
    if engine is not None:
        from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

        cleanup_dist_env_and_memory()


def launch(args, runs):
    devices = [g.strip() for g in args.gpus.split(",")]
    if not all(devices) or len(set(devices)) != len(devices):
        raise ValueError("Specify distinct GPU IDs")
    dp = len(devices)
    if args.max_tokens < 1 or args.warmup_tokens < 0:
        raise ValueError("Invalid token count")
    from transformers import AutoTokenizer

    model = Path(args.model).resolve()
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    with ExitStack() as stack:
        longest = 0
        inputs = {}
        for run in runs:
            stack.enter_context(lock(run))
            manifest, _ = load_run(run)
            if manifest["preset"] != args.preset:
                raise ValueError("Prepare with the same preset as generation")
            tokens = [
                encode(tokenizer, q["messages"], args.preset)
                for q in read_json(run / "questions.json")
            ]
            longest = max(longest, max(map(len, tokens)))
            inputs[run] = tokens
        fit(args, longest)
        versions = {
            p: importlib.metadata.version(p) for p in ("torch", "transformers", "triton", "vllm")
        }
        paths = [
            *(ROOT / "src/adakvq").rglob("*.py"),
            ROOT / "eval/engine.py",
            Path(__file__),
            ROOT / "eval/storage.py",
            ROOT / "eval/__main__.py",
        ]
        sources = {str(p.relative_to(ROOT)): file_hash(p) for p in paths}
        config = {
            k: v
            for k, v in vars(args).items()
            if k not in ("output", "command", "gpus", "tasks", "model")
        }
        config.update(
            dp=dp,
            model=str(model),
            preset_config=PRESETS[args.preset],
            versions=versions,
            sources=sources,
            weights={p.name: p.stat().st_size for p in model.glob("*.safetensors")},
            model_config_sha256=file_hash(model / "config.json"),
        )
        for run, tokens in inputs.items():
            bind_json(
                run / "generation.json",
                dict(
                    config,
                    input_sha256=digest(tokens),
                    manifest_sha256=digest(read_json(run / "manifest.json")),
                ),
            )
            bind_json(run / "inputs.json", tokens)
        print(
            f"DP{dp}, batch={args.batch_size}, longest={longest}, max_model_len={args.max_model_len}",
            flush=True,
        )
        ctx = mp.get_context("spawn")
        children = {}
        try:
            for rank in range(dp):
                child = ctx.Process(target=worker, args=(args, runs, devices, rank))
                child.start()
                children[child.sentinel] = (rank, child)
            while children:
                for handle in wait(children):
                    rank, child = children.pop(handle)
                    child.join()
                    if child.exitcode:
                        raise RuntimeError(f"Replica {rank} failed. See {args.output}/dp{rank}.log")
        finally:
            for _, child in children.values():
                child.terminate()
                child.join()
