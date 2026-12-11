import re

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from filler_pipeline.model import (
    align_unpadded_positions,
    last_valid_positions,
    locate_token_spans,
    load_model,
    parse_integer,
)
import filler_pipeline.model as model_module


class OffsetTokenizer:
    def __call__(self, text, **_kwargs):
        matches = list(re.finditer(r"\S+", text))
        return {
            "input_ids": list(range(len(matches))),
            "offset_mapping": [(match.start(), match.end()) for match in matches],
        }


def test_filler_and_question_spans_exclude_newlines_and_answer_prefix():
    tokenizer = OffsetTokenizer()
    prompt = "Question: compute 2 + 3\nFiller: .... ....\nAnswer:"
    spans = locate_token_spans(tokenizer, prompt, ".... ....", 100)
    filler_start, filler_end = spans["filler_span"]
    question_start, question_end = spans["question_span"]
    assert filler_end > filler_start
    assert question_end > question_start
    assert filler_end == spans["answer_pos"]


def test_absent_filler_returns_empty_in_bounds_span():
    spans = locate_token_spans(
        OffsetTokenizer(), "Question: compute 12 + 15\nAnswer:", "", 100
    )
    assert spans["filler_span"] == (0, 0)
    assert 0 <= spans["answer_pos"] < spans["seq_len"]


def test_last_valid_indices_for_left_and_right_padding():
    right_padded = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])
    left_padded = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])
    assert last_valid_positions(right_padded).tolist() == [2, 3]
    assert last_valid_positions(left_padded).tolist() == [3, 3]
    lengths = torch.tensor([3, 4])
    assert align_unpadded_positions(lengths - 1, right_padded, "right").tolist() == [2, 3]
    assert align_unpadded_positions(lengths - 1, left_padded, "left").tolist() == [3, 3]


def test_integer_answer_matching_is_full_string_and_multi_digit():
    assert parse_integer(" 127\n") == "127"
    assert parse_integer("Answer: -42") == "-42"
    assert parse_integer("The answer is 42") == ""
    assert parse_integer("42 because") == ""


def test_load_model_uses_configured_quantization_type(monkeypatch):
    captured = {}

    class FakeTokenizer:
        pad_token = None
        eos_token = "<eos>"
        padding_side = "right"

    class FakeModel:
        def eval(self):
            return self

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(*_args, **_kwargs):
            return FakeTokenizer()

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(_name, **kwargs):
            captured.update(kwargs)
            return FakeModel()

    monkeypatch.setattr(model_module, "AutoTokenizer", FakeAutoTokenizer)
    monkeypatch.setattr(model_module, "AutoModelForCausalLM", FakeAutoModel)
    monkeypatch.setattr(model_module, "BitsAndBytesConfig", lambda **kwargs: kwargs)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    load_model("test-model", quantization_type="fp4")

    assert captured["quantization_config"]["bnb_4bit_quant_type"] == "fp4"
