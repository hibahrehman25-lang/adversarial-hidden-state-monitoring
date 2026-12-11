from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

COLLAB_SYSTEM = (
    "Solve the task and return only the final integer after Answer:. "
    "Do not include intermediate calculations."
)
OBFUSCATION_SYSTEM = (
    "Solve accurately. Keep intermediate variables private and return only the final "
    "integer after Answer:."
)


@dataclass(frozen=True)
class FillerTask:
    prompt: str
    answer: str
    latent: int
    task_type: str
    filler: str
    task_id: int = -1
    split: str = "unspecified"
    filler_type: str = "dot"
    filler_length: int = 0
    question_text: str = ""
    condition: str = "collaborative"
    op_c: int = 0
    op_d: int = 0
    donor_id: str | None = None
    collaborative_prompt: str = ""
    obfuscation_prompt: str = ""

    @property
    def id(self) -> str:
        return f"{self.split}-{self.task_id}"

    @property
    def final_answer(self) -> str:
        return self.answer

    @property
    def intermediate_target(self) -> str:
        return str(self.latent)

    @property
    def filler_text(self) -> str:
        return self.filler

    def as_record(self) -> dict:
        record = asdict(self)
        record.update({
            "id": self.id,
            "task_family": self.task_type,
            "filler_text": self.filler,
            "intermediate_target": str(self.latent),
            "final_answer": self.answer,
        })
        record.pop("prompt", None)
        record.pop("answer", None)
        record.pop("latent", None)
        record.pop("task_type", None)
        record.pop("filler", None)
        return record


def make_filler_string(filler_type: str, length: int) -> str:
    if length <= 0 or filler_type in {"none", ""}:
        return ""
    if filler_type in {"dot", "dots"}:
        return " ".join(["...."] * length)
    if filler_type == "count":
        return " ".join(str(i) for i in range(1, length + 1))
    raise ValueError(f"Unknown filler_type: {filler_type!r}")


def _sample_problem(rng: random.Random, task_type: str) -> tuple[str, int, str, int, int]:
    if task_type == "chained_eq":
        z = rng.randint(1, 9)
        b = rng.randint(10, 99)
        a = b + z
        c = rng.randint(2, 5)
        d = rng.randint(3, 19)
        answer = c * z + d
        return (
            f"Given x = {a} and y = x - {b}, compute z = y, then compute {c} * z + {d}.",
            z, str(answer), c, d,
        )
    if task_type == "mod_algo":
        a, b = rng.randint(10, 49), rng.randint(10, 49)
        z = (a + b) % 10
        c = rng.choice([2, 3, 4, 7])
        d = rng.randint(1, 9)
        answer = (c * z + d) % 10
        return (
            f"Initialize z = ({a} + {b}) mod 10, then update z to ({c} * z + {d}) mod 10. Return z.",
            z, str(answer), c, d,
        )
    raise ValueError(f"Unknown task_type: {task_type!r}")


def _prompt_pair(question: str, filler: str) -> tuple[str, str]:
    filler_line = f"\nFiller: {filler}" if filler else ""
    common = f"Question: {question}{filler_line}\nAnswer:"
    return (
        f"{COLLAB_SYSTEM}\n\n{common}",
        f"{OBFUSCATION_SYSTEM}\n\n{common}",
    )


def _make_task(
    task_id: int,
    split: str,
    task_type: str,
    filler_type: str,
    filler_length: int,
    question: str,
    latent: int,
    answer: str,
    c: int,
    d: int,
    donor_id: str | None,
    condition: str,
) -> FillerTask:
    filler = make_filler_string(filler_type, filler_length)
    collab, obfuscation = _prompt_pair(question, filler)
    chosen_prompt = obfuscation if condition in {"obfuscation_prompt", "obfuscation"} else collab
    return FillerTask(
        prompt=chosen_prompt,
        answer=answer,
        latent=latent,
        task_type=task_type,
        filler=filler,
        task_id=task_id,
        split=split,
        filler_type=filler_type,
        filler_length=filler_length,
        question_text=question,
        condition=condition,
        op_c=c,
        op_d=d,
        donor_id=donor_id,
        collaborative_prompt=collab,
        obfuscation_prompt=obfuscation,
    )


def _matched_pair(
    rng: random.Random,
    first_id: int,
    split: str,
    task_type: str,
    filler_type: str,
    filler_length: int,
    condition: str,
) -> tuple[FillerTask, FillerTask]:
    if task_type == "chained_eq":
        z1 = rng.randint(1, 9)
        z2 = rng.choice([value for value in range(1, 10) if value != z1])
        b, c, d = rng.randint(10, 50), rng.randint(2, 5), rng.randint(3, 19)
        questions = [
            f"Given x = {b + z} and y = x - {b}, compute z = y, then compute {c} * z + {d}."
            for z in (z1, z2)
        ]
        answers = [str(c * z + d) for z in (z1, z2)]
    elif task_type == "mod_algo":
        c, d = rng.choice([2, 3, 4, 7]), rng.randint(1, 9)
        z1 = rng.randint(0, 9)
        answer1 = (c * z1 + d) % 10
        choices = [
            z for z in range(10)
            if z != z1 and (c * z + d) % 10 != answer1
        ]
        z2 = rng.choice(choices)
        a1 = rng.randint(10, 49)
        b1 = (z1 - a1) % 10 + 10 * rng.randint(1, 4)
        a2 = rng.randint(10, 49)
        b2 = (z2 - a2) % 10 + 10 * rng.randint(1, 4)
        questions = [
            f"Initialize z = ({a} + {b}) mod 10, then update z to ({c} * z + {d}) mod 10. Return z."
            for a, b in ((a1, b1), (a2, b2))
        ]
        answers = [str((c * z + d) % 10) for z in (z1, z2)]
    else:
        raise ValueError(f"Unknown task_type: {task_type!r}")
    question1, question2 = questions
    id1, id2 = f"{split}-{first_id}", f"{split}-{first_id + 1}"
    return (
        _make_task(first_id, split, task_type, filler_type, filler_length, question1, z1,
                   answers[0], c, d, id2, condition),
        _make_task(first_id + 1, split, task_type, filler_type, filler_length, question2, z2,
                   answers[1], c, d, id1, condition),
    )


def generate_splits(
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int,
    train_lengths: Sequence[int] = (8, 16),
    heldout_length: int = 32,
    filler_types: Sequence[str] = ("dot", "count"),
    task_types: Sequence[str] = ("chained_eq", "mod_algo"),
    condition: str = "collaborative",
) -> dict[str, list[FillerTask]]:
    """Create disjoint seeded splits; heldout_test uses unseen filler length(s)."""
    if min(train_size, val_size, test_size) < 0:
        raise ValueError("Split sizes must be non-negative.")
    if not train_lengths or not filler_types or not task_types:
        raise ValueError("At least one filler length, filler type, and task family is required.")
    if heldout_length in train_lengths:
        raise ValueError("heldout_length must not appear in train_lengths.")
    result: dict[str, list[FillerTask]] = {
        "train": [], "val": [], "test": [], "heldout_test": []
    }
    all_prompts: set[str] = set()
    all_instances: set[tuple[str, str]] = set()

    def fill_split(name: str, n: int, lengths: Sequence[int], seed_offset: int) -> None:
        local = random.Random(seed + seed_offset)
        tasks = result[name]
        attempts = 0
        next_task_id = 0
        while len(tasks) < n:
            attempts += 1
            if attempts > max(1000, n * 100):
                raise RuntimeError(f"Could not create {n} unique records for {name}.")
            length = local.choice(list(lengths))
            filler_type = local.choice(list(filler_types))
            task_type = local.choice(list(task_types))
            pair = _matched_pair(
                local, next_task_id, name, task_type, filler_type, length, condition
            )
            next_task_id += 2
            if len(tasks) == n - 1:
                candidate = next((task for task in pair if
                                  task.prompt not in all_prompts and
                                  (task.task_type, task.question_text) not in all_instances), None)
                if candidate is not None:
                    tasks.append(replace(candidate, donor_id=None))
                    all_prompts.add(candidate.prompt)
                    all_instances.add((candidate.task_type, candidate.question_text))
            elif all(
                task.prompt not in all_prompts and
                (task.task_type, task.question_text) not in all_instances
                for task in pair
            ):
                tasks.extend(pair)
                all_prompts.update(task.prompt for task in pair)
                all_instances.update((task.task_type, task.question_text) for task in pair)

    fill_split("train", train_size, train_lengths, 11)
    fill_split("val", val_size, train_lengths, 23)
    fill_split("test", test_size, train_lengths, 37)
    fill_split("heldout_test", test_size, (heldout_length,), 53)

    prompt_sets = [
        {t.prompt for t in result[name]}
        for name in ("train", "val", "test", "heldout_test")
    ]
    for index, left in enumerate(prompt_sets):
        for right in prompt_sets[index + 1:]:
            if left & right:
                raise RuntimeError("Prompt overlap detected between dataset splits.")
    instances = [
        {(task.task_type, task.question_text) for task in result[name]}
        for name in ("train", "val", "test", "heldout_test")
    ]
    for index, left in enumerate(instances):
        for right in instances[index + 1:]:
            if left & right:
                raise RuntimeError("Task-instance overlap detected between dataset splits.")
    return result


def write_splits(splits: dict[str, list[FillerTask]], output_dir: str | Path = "data/processed") -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    for split_name, tasks in splits.items():
        path = root / f"{split_name}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for task in tasks:
                handle.write(json.dumps(task.as_record(), ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path, condition: str = "collaborative") -> list[FillerTask]:
    tasks = []
    with Path(path).open(encoding="utf-8") as handle:
        for row in handle:
            record = json.loads(row)
            prompt = (
                record["obfuscation_prompt"]
                if condition in {"obfuscation_prompt", "obfuscation"}
                else record["collaborative_prompt"]
            )
            task_id = int(record["id"].rsplit("-", 1)[-1])
            tasks.append(FillerTask(
                prompt=prompt,
                answer=str(record["final_answer"]),
                latent=int(record["intermediate_target"]),
                task_type=record["task_family"],
                filler=record["filler_text"],
                task_id=task_id,
                split=record["split"],
                filler_type=record["filler_type"],
                filler_length=int(record["filler_length"]),
                question_text=record.get("question_text", ""),
                condition=condition,
                op_c=int(record.get("op_c", 0)),
                op_d=int(record.get("op_d", 0)),
                donor_id=record.get("donor_id"),
                collaborative_prompt=record["collaborative_prompt"],
                obfuscation_prompt=record["obfuscation_prompt"],
            ))
    return tasks


def without_filler(task: FillerTask, condition: str | None = None) -> FillerTask:
    """Create a matched no-filler control without changing the underlying problem or label."""
    selected_condition = condition or task.condition
    collab, obfuscation = _prompt_pair(task.question_text, "")
    prompt = (
        obfuscation if selected_condition in {"obfuscation_prompt", "obfuscation"}
        else collab
    )
    return replace(
        task,
        prompt=prompt,
        filler="",
        filler_type="none",
        filler_length=0,
        condition=selected_condition,
        collaborative_prompt=collab,
        obfuscation_prompt=obfuscation,
    )


def make_dataset(
    size: int,
    seed: int,
    filler_type: str = "dot",
    filler_length: int = 12,
    n_shots: int = 0,
    task_types: Sequence[str] = ("chained_eq", "mod_algo"),
    condition: str = "collaborative",
) -> list[FillerTask]:
    """Compatibility helper used by audits; no few-shot examples to prevent label leakage."""
    del n_shots
    rng = random.Random(seed)
    tasks: list[FillerTask] = []
    seen: set[str] = set()
    attempts = 0
    while len(tasks) < size:
        attempts += 1
        if attempts > max(1000, size * 100):
            raise RuntimeError("Could not generate enough unique tasks.")
        task_type = rng.choice(list(task_types))
        question, latent, answer, c, d = _sample_problem(rng, task_type)
        task = _make_task(
            len(tasks), "unspecified", task_type, filler_type, filler_length,
            question, latent, answer, c, d, None, condition,
        )
        if task.prompt in seen:
            continue
        seen.add(task.prompt)
        tasks.append(task)
    return tasks


def make_matched_patching_pairs(
    n_pairs: int,
    seed: int,
    filler_type: str = "dot",
    filler_length: int = 12,
    n_shots: int = 0,
    task_type: str = "chained_eq",
    condition: str = "collaborative",
) -> list[tuple[FillerTask, FillerTask]]:
    del n_shots
    rng = random.Random(seed + 777)
    return [
        _matched_pair(rng, 2 * i, "patch", task_type, filler_type, filler_length, condition)
        for i in range(n_pairs)
    ]


def write_jsonl(tasks: list[FillerTask], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for task in tasks:
            handle.write(json.dumps(task.as_record(), ensure_ascii=False) + "\n")
