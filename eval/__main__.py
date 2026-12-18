"""Run one benchmark and report rule-based accuracy."""

import argparse
from pathlib import Path

from .data import COUNTS, prepare
from .engine import add_engine_arguments
from .generate import launch
from .score import report, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_engine_arguments(parser)
    parser.add_argument("--task", choices=COUNTS, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.set_defaults(max_model_len=None, warmup_tokens=128)
    args = parser.parse_args()
    args.output = args.output.resolve() / args.preset / args.method / args.task
    run = args.output
    prepare(run, args.task, args.preset, args.repeats)
    launch(args, [run])
    score(run)
    report([run])


if __name__ == "__main__":
    main()
