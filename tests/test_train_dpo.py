import sys
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("datasets")
pytest.importorskip("peft")
pytest.importorskip("trl")

import filler_pipeline.train_dpo as train_dpo_module
from filler_pipeline.train_dpo import ObfuscationDPOTrainer


class CharacterOffsetTokenizer:
    def __call__(self, text, **_kwargs):
        return {
            "input_ids": [ord(char) for char in text],
            "offset_mapping": [(index, index + 1) for index in range(len(text))],
        }

    def decode(self, token_ids, **_kwargs):
        return "".join(chr(token_id) for token_id in token_ids)

    def encode(self, _text, **_kwargs):
        raise AssertionError("Filler delimiters must not be tokenized separately.")


def test_filler_mask_uses_full_text_offsets():
    text = "Question: x\nFiller: .... ....\nAnswer: 7"
    input_ids = torch.tensor([[ord(char) for char in text]])
    attention_mask = torch.ones_like(input_ids)
    trainer = object.__new__(ObfuscationDPOTrainer)
    trainer.monitor_tokenizer = CharacterOffsetTokenizer()

    mask = trainer._filler_position_mask(input_ids, attention_mask)[0].tolist()
    filler_start = text.index("....")
    answer_start = text.index("\nAnswer:")

    assert all(mask[filler_start:answer_start])
    assert not any(mask[:filler_start])
    assert not any(mask[answer_start:])


def test_filler_mask_warns_on_token_round_trip_mismatch(monkeypatch, caplog):
    text = "Question: x\nFiller: ....\nAnswer: 7"
    input_ids = torch.tensor([[ord(char) for char in text]])
    attention_mask = torch.ones_like(input_ids)
    trainer = object.__new__(ObfuscationDPOTrainer)
    trainer.monitor_tokenizer = CharacterOffsetTokenizer()
    filler_start = text.index("....")
    answer_start = text.index("\nAnswer:")
    monkeypatch.setattr(
        train_dpo_module,
        "locate_token_spans",
        lambda *_args, **_kwargs: {
            "input_ids": [-1],
            "filler_span": (filler_start, answer_start),
        },
    )

    with caplog.at_level("WARNING"):
        mask = trainer._filler_position_mask(input_ids, attention_mask)[0].tolist()

    assert all(mask[filler_start:answer_start])
    assert "did not round-trip exactly" in caplog.text


def test_default_baseline_probes_path_uses_configured_artifact_dir(tmp_path, monkeypatch):
    artifact_dir = tmp_path / "custom-artifacts"
    config = {
        "model": {"name": "test-model"},
        "data": {
            "output_dir": str(tmp_path / "data"),
            "seed": 3,
            "task_types": ["chained_eq"],
        },
        "analysis": {"output_dir": str(artifact_dir), "max_length": 64},
        "training": {
            "output_dir": str(tmp_path / "checkpoint"),
            "dpo_prompts": 1,
            "max_steps": 1,
            "learning_rate": 0.0001,
            "beta": 0.1,
            "lambda_obf": 1.0,
            "rep_obf_weight": 0.5,
            "lora_r": 4,
            "lora_alpha": 8,
        },
    }
    config_path = tmp_path / "custom.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    captured = {}
    monkeypatch.setattr(
        train_dpo_module, "run_dpo_training",
        lambda **kwargs: captured.update(kwargs),
    )
    monkeypatch.setattr(sys, "argv", ["train_dpo", "--config", str(config_path)])

    train_dpo_module.main()

    assert captured["baseline_probes_path"] == artifact_dir / "baseline_linear_probes.pkl"
