from filler_pipeline.tasks import (
    generate_splits,
    load_jsonl,
    make_dataset,
    make_matched_patching_pairs,
    write_splits,
)


def test_task_structure_and_filler_placement():
    ds = make_dataset(size=10, seed=42, filler_type="dots", filler_length=8, n_shots=3)
    assert len(ds) == 10
    for task in ds:
        assert 0 <= task.latent <= 9
        q_idx = task.prompt.rfind("Question:")
        f_idx = task.prompt.rfind("Filler:")
        a_idx = task.prompt.rfind("Answer:")
        assert q_idx < f_idx < a_idx


def test_matched_patching_pairs():
    pairs = make_matched_patching_pairs(n_pairs=5, seed=7, filler_type="count", filler_length=6)
    assert len(pairs) == 5
    for donor, target in pairs:
        assert donor.latent != target.latent
        assert donor.op_c == target.op_c
        assert donor.op_d == target.op_d
        assert donor.donor_id == target.id
        assert target.donor_id == donor.id
        assert len(donor.prompt) == len(target.prompt)


def test_seeded_splits_are_disjoint_and_hold_out_filler_length(tmp_path):
    splits = generate_splits(
        train_size=20, val_size=10, test_size=10, seed=19,
        train_lengths=(8, 16), heldout_length=32,
    )
    prompts = [{task.prompt for task in tasks} for tasks in splits.values()]
    instances = [
        {(task.task_type, task.question_text) for task in tasks}
        for tasks in splits.values()
    ]
    for index, left in enumerate(prompts):
        assert all(not left.intersection(right) for right in prompts[index + 1:])
    for index, left in enumerate(instances):
        assert all(not left.intersection(right) for right in instances[index + 1:])
    assert {task.filler_length for task in splits["train"]} <= {8, 16}
    assert {task.filler_length for task in splits["heldout_test"]} == {32}
    assert all(
        task.donor_id is None or any(other.id == task.donor_id for other in splits[task.split])
        for records in splits.values() for task in records
    )

    write_splits(splits, tmp_path)
    record = (tmp_path / "train.jsonl").read_text().splitlines()[0]
    import json
    schema = json.loads(record)
    assert {
        "id", "split", "task_family", "filler_type", "filler_length",
        "collaborative_prompt", "obfuscation_prompt", "filler_text",
        "intermediate_target", "final_answer", "donor_id",
    } <= schema.keys()
    restored = load_jsonl(tmp_path / "train.jsonl", condition="obfuscation_prompt")
    assert restored[0].prompt == restored[0].obfuscation_prompt
    assert restored[0].split == "train"
    assert restored[0].answer == schema["final_answer"]
