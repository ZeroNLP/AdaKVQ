"""Pinned Hugging Face sources for the three text benchmarks."""

import csv
import hashlib
import random
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from .storage import bind_json, digest, lock

COUNTS = {"aime": 60, "math500": 500, "gpqa": 198}
INSTRUCTION = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."

SOURCES = {
    "2024": (
        "Maxwell-Jia/AIME_2024",
        "8d88b2876a82a080e2f172cc9b25d0d9d2cb4792",
        "aime_2024_problems.parquet",
    ),
    "2025": (
        "FVU/AIME_2025",
        "436abfbe6585855c75cf97fa3eb31cb6a0fb5883",
        "data/train-00000-of-00001.parquet",
    ),
    "math500": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", "test.jsonl"),
    "gpqa": ("Idavidrein/gpqa", "83022cefff930aea54f654c0b282e74b9eeda5c6", "gpqa_diamond.csv"),
}


def fetch(key):
    repo, revision, filename = SOURCES[key]
    return Path(hf_hub_download(repo, filename, revision=revision, repo_type="dataset"))


def rows(task):
    if task == "aime":
        import pyarrow.parquet as pq

        result = []
        for year in ("2024", "2025"):
            table = pq.ParquetFile(fetch(year)).read(columns=["ID", "Problem", "Answer"])
            for i, row in enumerate(table.to_pylist()):
                result.append(
                    dict(
                        id=row["ID"],
                        year=int(year),
                        index=i,
                        question=row["Problem"].strip(),
                        answer=str(row["Answer"]),
                    )
                )
        return sorted(result, key=lambda row: (row["index"], row["year"]))
    with fetch(task).open(encoding="utf-8-sig", newline="") as stream:
        if task == "gpqa":
            return list(csv.DictReader(stream))
        return [json.loads(line) for line in stream if line.strip()]


def repair_fractions(text):
    return (
        text.replace("\\\x0crac{", r"\frac{")
        .replace("\x0crac{", r"\frac{")
        .replace("\tfrac{", r"\tfrac{")
    )


def gpqa_question(i, row):
    def clean(key):
        text = row[key]
        return " " if text is None else text.strip().replace(" [title]", ". ").replace("  ", " ")

    question, correct = clean("Question"), clean("Correct Answer")
    values = [clean(f"Incorrect Answer {j}") for j in (1, 2, 3)] + [correct]
    # Preserve the original deterministic choice mapping for every model.
    random.Random(int(hashlib.md5(correct.encode()).hexdigest(), 16) % 2**32).shuffle(values)
    options = dict(zip("ABCD", values))
    prompt = "What is the correct answer to this question:" + question + "\nChoices:\n"
    prompt += "".join(f"({k}) {v}\n" for k, v in options.items()) + "Let's think step by step: "
    return dict(
        question_id=str(i),
        question=question,
        reference="ABCD"[values.index(correct)],
        category="gpqa_diamond",
        options=options,
        messages=[dict(role="user", content=prompt)],
    )


def prepare(run, task, preset, repeats=None):
    data = rows(task)
    if len(data) != COUNTS[task]:
        raise ValueError(f"Expected {COUNTS[task]} questions for {task}, got {len(data)}")
    if repeats is None:
        repeats = 8 if task == "aime" else 1
    if repeats < 1:
        raise ValueError("Use positive repeats")
    questions = []
    for i, row in enumerate(data):
        if task == "gpqa":
            questions.append(gpqa_question(i, row))
            continue
        text = repair_fractions(row["question"]) if task == "aime" else row["problem"]
        q = dict(
            question=text,
            reference=str(row["answer"]),
            options={},
            messages=[dict(role="user", content=text + INSTRUCTION)],
        )
        if task == "aime":
            year, index = int(row["year"]), int(row["index"])
            q.update(
                question_id=f"{year}-{index:02d}",
                year=year,
                index_in_year=index,
                category=str(year),
            )
            q.update({k: row[k] for k in ("id", "source_corrections") if k in row})
            if text != row["question"]:
                q["source_corrections"] = ["Restored escaped LaTeX fraction"]
        else:
            q.update(question_id=str(row.get("unique_id", i)), category=row.get("subject", "math"))
        questions.append(q)
    for i, q in enumerate(questions):
        q.update(question_index=i, task=task)
        q["question_sha256"] = digest(q)
    manifest = dict(
        task=task,
        preset=preset,
        protocol="rules-v1",
        questions=len(questions),
        repeats=repeats,
        expected=len(questions) * repeats,
        questions_sha256=digest(questions),
        sources={k: SOURCES[k][1] for k in (["2024", "2025"] if task == "aime" else [task])},
    )
    with lock(run):
        bind_json(run / "manifest.json", manifest)
        bind_json(run / "questions.json", questions)
