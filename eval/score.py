"""Freeze answers before applying reference-based, deterministic grading rules."""

import re
from collections import defaultdict
from pathlib import Path

from .storage import atomic_json, bind_json, digest, file_hash, load_run, lock, read_json

BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")
HEADING = re.compile(
    r"(?im)\b(?:(?:final|correct|exact)\s+)?(?:answer|choice)\s*\**\s*(?:is\b\s*[:：]?|[:：])\s*([^\n]+)"
)


def extract(task, text):
    """Only inspect generated text. Never search for a matching reference."""
    fields = [(m.start(), m[1]) for m in HEADING.finditer(text)]
    for match in BOX.finditer(text):
        level = 1
        for i in range(match.end(), len(text)):
            if text[i] in "{}" and text[i - 1] != "\\":
                level += 1 if text[i] == "{" else -1
            if level == 0:
                fields.append((match.start(), text[match.end() : i]))
                break
        else:
            return None
    if not fields and not re.fullmatch(r"\s*(?:[A-Da-d]|[+-]?\d+(?:\.\d+)?)\s*[.]?\s*", text):
        return None if text.strip() else ""
    value = max(fields)[1] if fields else text
    value = value.strip().strip("*").strip().rstrip(".").strip("$").strip()
    value = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", value)
    if re.search(r"(?i)\b(?:or|maybe|perhaps)\b|\?", value):
        return None
    if task == "gpqa":
        if re.search(r"\b[A-D]\b\s*(?:[/,&+]|\band\b)\s*\b[A-D]\b", value, re.I):
            return None
        choice = re.match(r"(?i)^(?:option\s+)?\(?([A-D])\)?(?=$|[\s:.,)—-])", value)
        return choice[1].upper() if choice else None
    assignment = re.fullmatch(r"[A-Za-z]+(?:\s*\+\s*[A-Za-z]+)*\s*=\s*([^=]+)", value)
    return assignment[1] if assignment else value


def compare(task, answer, sample):
    if answer is None:
        return None
    if not answer.strip():
        return False
    reference = sample["reference"]
    if task == "gpqa":
        return answer == reference
    if task == "aime" and re.fullmatch(r"[+-]?[0-9]+", answer):
        return int(answer) == int(reference) if len(answer) < 2400 else None
    from .math_equal import equivalent

    return equivalent(answer, reference)


def grade(job):
    run, sample = job
    sid = sample["sample_id"]
    path = run / "generations" / f"{sid}.json.gz"
    generation = read_json(path)
    if generation["sample_id"] != sid or generation["question_sha256"] != sample["question_sha256"]:
        raise ValueError(f"Generation does not match frozen question {sid}")
    text = generation["content"]
    if not text.strip():
        text = generation["reasoning_content"]
    answer = extract(run.name, text)
    selection = dict(answer=answer, generation_sha256=file_hash(path))
    bind_json(run / "selections" / f"{sid}.json", selection)
    correct = compare(run.name, answer, sample)
    row = dict(
        sample_id=sid,
        correct=correct,
        selection_sha256=digest(selection),
        truncated=generation["finish_reason"] == "length",
    )
    atomic_json(run / "scores" / f"{sid}.json", row)
    return row


def verify(run, rows):
    for sid, row in rows.items():
        selected = read_json(run / "selections" / f"{sid}.json")
        if (
            row["sample_id"] != sid
            or digest(selected) != row["selection_sha256"]
            or file_hash(run / "generations" / f"{sid}.json.gz") != selected["generation_sha256"]
        ):
            raise ValueError(f"Changed generation or selection for {run}/{sid}")


def score(run):
    manifest, samples = load_run(run)
    with lock(run, "score"):
        bind_json(
            run / "rules.json",
            dict(
                manifest=digest(manifest),
                sources={
                    name: file_hash(Path(__file__).with_name(name))
                    for name in ("math_equal.py", "score.py", "storage.py")
                },
            ),
        )
        for sample in samples:
            path = run / "scores" / (sample["sample_id"] + ".json")
            if not path.exists():
                grade((run, sample))


def summarize(samples, rows):
    answers = defaultdict(list)
    for s in samples:
        answers[s["question_id"]].append(rows.get(s["sample_id"], {}).get("correct"))
    values = [v for group in answers.values() for v in group]
    total, correct, pending = len(values), values.count(True), values.count(None)
    return dict(
        questions=len(answers),
        total=total,
        correct=correct,
        pending=pending,
        accuracy=None if pending else correct / total,
        accuracy_bounds=[correct / total, (correct + pending) / total],
        pass_at_n=None if pending else sum(any(group) for group in answers.values()) / len(answers),
    )


def report(runs):
    print("task  correct/graded/planned  pending  accuracy  pass@N")
    for run in runs:
        manifest, samples = load_run(run)
        rows = {p.stem: read_json(p) for p in (run / "scores").glob("*.json")}
        if rows.keys() - {s["sample_id"] for s in samples}:
            raise ValueError(f"Unexpected scored samples under {run}")
        verify(run, rows)
        stats = summarize(samples, rows)
        stats.update(
            protocol=manifest["protocol"],
            preset=manifest["preset"],
            repeats=manifest["repeats"],
            truncated=sum(r["truncated"] for r in rows.values()),
        )
        if (run / "generation.json").exists():
            stats["method"] = read_json(run / "generation.json")["method"]
        if run.name == "aime":
            stats["per_year"] = {
                year: summarize([s for s in samples if s["year"] == year], rows)
                for year in sorted({s["year"] for s in samples})
            }
        atomic_json(run / "report.json", stats)
        n, pending = stats["total"], stats["pending"]
        lo, hi = stats["accuracy_bounds"]
        metrics = (
            f"[{lo:.2%}, {hi:.2%}]  --"
            if pending
            else f"{stats['accuracy']:.2%}  {stats['pass_at_n']:.2%}"
        )
        print(run.name, f"{stats['correct']}/{n - pending}/{n}", pending, metrics)
