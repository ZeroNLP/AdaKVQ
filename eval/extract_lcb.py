"""Extract the 2025-01-01 to 2025-04-06 subset from LiveCodeBench Lite v6."""

import argparse
import json
from datetime import datetime
from pathlib import Path


def extract(directory):
    fields = ("question_id", "contest_date", "difficulty", "question_content", "starter_code")
    for suffix in ("", "2", "3", "4", "5", "6"):
        with (directory / f"test{suffix}.jsonl").open(encoding="utf-8") as shard:
            for line in shard:
                if not line.strip():
                    continue
                row = json.loads(line)
                date = datetime.fromisoformat(row["contest_date"]).replace(tzinfo=None)
                if datetime(2025, 1, 1) <= date <= datetime(2025, 4, 6):
                    yield {key: row[key] for key in fields}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for question in sorted(extract(args.directory), key=lambda q: str(q["question_id"])):
        print(json.dumps(question, ensure_ascii=False))
