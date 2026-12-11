from __future__ import annotations

import gc
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .tasks import FillerTask


@dataclass
class ExtractedBatch:
    """CPU-cached states kept separate by semantic span and answer position."""
    filler_mean: list[torch.Tensor]
    filler_all: list[list[torch.Tensor]]
    question_mean: list[torch.Tensor]
    question_all: list[list[torch.Tensor]]
    answer_pos_hidden: list[torch.Tensor]
    final_logits: torch.Tensor
    filler_final_logits: torch.Tensor
    predictions: list[str]            # Decoded integer prediction per example
    task_correct: list[bool]


def unwrap_causal_lm(model):
    """Safely unwrap PeftModel / DataParallel wrappers to access lm_head, layers, norm."""
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        return model.base_model.model
    return model


def get_layers(model):
    base_lm = unwrap_causal_lm(model)
    inner = getattr(base_lm, "model", base_lm)
    layers = getattr(inner, "layers", None)
    if layers is None:
        layers = getattr(getattr(inner, "transformer", inner), "h", None)
    if layers is None:
        raise ValueError("Could not locate transformer layers.")
    return layers


def get_final_norm_and_head(model):
    base_lm = unwrap_causal_lm(model)
    inner = getattr(base_lm, "model", base_lm)
    norm = getattr(inner, "norm", None) or getattr(inner, "transformer", inner).ln_f
    lm_head = base_lm.lm_head
    return norm, lm_head


def model_device(model) -> torch.device:
    return next(model.parameters()).device


def load_model(
    name: str,
    revision: str | None = None,
    device_map: str = "auto",
    trust_remote_code: bool = True,
    load_in_4bit: bool = True,
    adapter_path: str | None = None,
    compute_dtype: str = "float16",
    quantization_type: str = "nf4",
):
    """Load an LLM with configured quantization and optional LoRA adapter."""
    tokenizer = AutoTokenizer.from_pretrained(
        name, revision=revision, trust_remote_code=trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    kwargs: dict = {
        "revision": revision,
        "device_map": device_map,
        "trust_remote_code": trust_remote_code,
    }
    dtype_by_name = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if compute_dtype.lower() not in dtype_by_name:
        raise ValueError(f"Unsupported compute_dtype: {compute_dtype!r}")
    compute_torch_dtype = dtype_by_name[compute_dtype.lower()]
    if load_in_4bit and torch.cuda.is_available():
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quantization_type,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_torch_dtype,
        )
    else:
        kwargs["torch_dtype"] = compute_torch_dtype if torch.cuda.is_available() else torch.float32

    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    try:
        kwargs["attn_implementation"] = "eager"  # Needed for custom 4D attention masking
        model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    except (TypeError, ValueError):
        kwargs.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(name, **kwargs)

    if adapter_path is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return model, tokenizer


def locate_token_spans(
    tokenizer,
    prompt: str,
    filler_text: str,
    max_length: int,
    add_special_tokens: bool = True,
) -> dict:
    """Map exact final-question/filler character spans to unpadded token indices."""
    enc = tokenizer(
        prompt,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_length,
        add_special_tokens=add_special_tokens,
    )
    offsets = enc["offset_mapping"]
    seq_len = len(enc["input_ids"])

    question_marker = prompt.rfind("Question:")
    answer_marker = prompt.rfind("\nAnswer:")
    filler_marker = prompt.rfind("\nFiller:")
    q_start = question_marker + len("Question:") if question_marker >= 0 else -1
    q_boundaries = [p for p in (filler_marker, answer_marker, len(prompt)) if p >= 0]
    q_end = min((p for p in q_boundaries if p > q_start), default=-1)

    f_start = f_end = -1
    if filler_text and filler_marker >= 0:
        candidate = prompt.find(filler_text, filler_marker + len("\nFiller:"))
        if candidate >= 0:
            f_start, f_end = candidate, candidate + len(filler_text)
    answer_start = answer_marker + 1 if answer_marker >= 0 else -1

    def char_to_tok_span(c_start: int, c_end: int) -> tuple[int, int]:
        if c_start < 0 or c_end <= c_start:
            return (0, 0)
        toks = [
            i for i, (s, e) in enumerate(offsets)
            if e > s and s < c_end and e > c_start
        ]
        if not toks:
            return (0, 0)
        return (toks[0], toks[-1] + 1)

    question_span = char_to_tok_span(q_start, q_end)
    filler_span = char_to_tok_span(f_start, f_end)
    answer_span = char_to_tok_span(answer_start, len(prompt))
    covered_char_end = max((end for _start, end in offsets), default=0)
    if q_end >= 0 and q_end > covered_char_end:
        raise ValueError("Question span was truncated by max_length.")
    if f_end >= 0 and f_end > covered_char_end:
        raise ValueError("Filler span was truncated by max_length.")
    if answer_start >= 0 and answer_span == (0, 0):
        raise ValueError("Answer prefix was truncated by max_length.")
    answer_pos = answer_span[1] - 1 if answer_span[1] > answer_span[0] else seq_len - 1
    return {
        "input_ids": enc["input_ids"],
        "seq_len": seq_len,
        "question_span": question_span,
        "filler_span": filler_span,
        "answer_span": answer_span,
        "answer_pos": max(0, min(seq_len - 1, answer_pos)),
    }


def last_valid_positions(attention_mask: torch.Tensor) -> torch.Tensor:
    """Return each row's final non-padding index for left- or right-padded batches."""
    positions = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    return torch.where(attention_mask.bool(), positions.unsqueeze(0), -1).max(dim=1).values


def align_unpadded_positions(
    positions: torch.Tensor, attention_mask: torch.Tensor, padding_side: str
) -> torch.Tensor:
    """Translate unpadded token indices to right- or left-padded batch coordinates."""
    if padding_side not in {"left", "right"}:
        raise ValueError(f"Unsupported padding_side: {padding_side!r}")
    lengths = attention_mask.sum(dim=1)
    if torch.any(lengths <= 0):
        raise ValueError("Cannot align positions for an all-padding sequence.")
    if torch.any(positions < 0) or torch.any(positions >= lengths):
        raise ValueError("Unpadded token position falls outside its sequence.")
    offsets = (
        attention_mask.shape[1] - lengths
        if padding_side == "left" else torch.zeros_like(lengths)
    )
    return positions + offsets


def parse_integer(text: str) -> str:
    value = text.strip()
    if value.startswith("Answer:"):
        value = value[len("Answer:"):].strip()
    return value if re.fullmatch(r"-?\d+", value) else ""


def digit_token_ids(tokenizer) -> dict[int, list[int]]:
    """Map digits 0..9 to valid single-token IDs (handles with/without leading space)."""
    mapping: dict[int, list[int]] = {}
    for d in range(10):
        cands = set()
        for s in (str(d), f" {d}"):
            ids = tokenizer.encode(s, add_special_tokens=False)
            if len(ids) == 1:
                cands.add(ids[0])
        mapping[d] = sorted(cands)
        if not mapping[d]:
            raise ValueError(f"Tokenizer has no single-token representation for digit {d}.")
    return mapping


@torch.no_grad()
def extract_filler_states(
    model,
    tokenizer,
    tasks: list[FillerTask],
    max_length: int = 512,
    batch_size: int = 4,
    max_new_tokens: int = 6,
) -> ExtractedBatch:
    """Mini-batched T4-safe extraction of filler-span & answer-position hidden states + exact accuracy."""
    device = model_device(model)
    n_layers = len(get_layers(model)) + 1  # embeddings + transformer blocks

    filler_mean_acc: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    filler_all_acc: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    question_mean_acc: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    question_all_acc: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    ans_hidden_acc: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    final_logits_acc: list[torch.Tensor] = []
    filler_final_logits_acc: list[torch.Tensor] = []
    predictions: list[str] = []
    task_correct: list[bool] = []

    for start in range(0, len(tasks), batch_size):
        chunk = tasks[start : start + batch_size]
        spans = [locate_token_spans(tokenizer, t.prompt, t.filler_text, max_length) for t in chunk]
        original_padding_side = tokenizer.padding_side
        tokenizer.padding_side = "right"
        try:
            enc = tokenizer(
                [t.prompt for t in chunk],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(device)
        finally:
            tokenizer.padding_side = original_padding_side

        out = model(**enc, output_hidden_states=True, return_dict=True)
        answer_positions = align_unpadded_positions(
            torch.tensor([sp["answer_pos"] for sp in spans], device=device),
            enc["attention_mask"],
            padding_side="right",
        )
        final_norm, lm_head = get_final_norm_and_head(model)

        for i, (t, sp) in enumerate(zip(chunk, spans)):
            f_start, f_end = sp["filler_span"]
            q_start, q_end = sp["question_span"]
            a_pos = int(answer_positions[i])
            final_logits_acc.append(out.logits[i, a_pos].detach().to(torch.float16).cpu())
            final_filler = out.hidden_states[-1][i, f_start:f_end]
            if final_filler.shape[0]:
                final_filler_mean = final_filler.mean(dim=0, keepdim=True)
            else:
                final_filler_mean = torch.zeros(
                    (1, out.hidden_states[-1].shape[-1]),
                    device=device,
                    dtype=out.hidden_states[-1].dtype,
                )
            filler_final_logits_acc.append(
                lm_head(final_norm(final_filler_mean)).squeeze(0).detach().to(torch.float16).cpu()
            )
            for layer_idx, h in enumerate(out.hidden_states):
                f_slice = h[i, f_start:f_end].detach().to(torch.float16).cpu()
                q_slice = h[i, q_start:q_end].detach().to(torch.float16).cpu()
                filler_all_acc[layer_idx].append(f_slice)
                filler_mean_acc[layer_idx].append(
                    f_slice.mean(dim=0) if f_slice.shape[0] else torch.zeros(
                        h.shape[-1], dtype=torch.float16
                    )
                )
                question_all_acc[layer_idx].append(q_slice)
                question_mean_acc[layer_idx].append(q_slice.mean(dim=0))
                ans_hidden_acc[layer_idx].append(h[i, a_pos].detach().to(torch.float16).cpu())

        # Greedy generation for exact multi-digit answer accuracy
        del out
        original_padding_side = tokenizer.padding_side
        try:
            tokenizer.padding_side = "left"
            gen_inputs = tokenizer(
                [t.prompt for t in chunk],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(device)
        finally:
            tokenizer.padding_side = original_padding_side

        gen_ids = model.generate(
            **gen_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        prompt_len = gen_inputs["input_ids"].shape[1]
        for i, t in enumerate(chunk):
            raw_text = tokenizer.decode(gen_ids[i, prompt_len:], skip_special_tokens=True)
            pred = parse_integer(raw_text)
            predictions.append(pred)
            task_correct.append(pred == t.answer)

        del enc, gen_inputs, gen_ids
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    gc.collect()
    return ExtractedBatch(
        filler_mean=[torch.stack(rows, dim=0) for rows in filler_mean_acc],
        filler_all=filler_all_acc,
        question_mean=[torch.stack(rows, dim=0) for rows in question_mean_acc],
        question_all=question_all_acc,
        answer_pos_hidden=[torch.stack(rows, dim=0) for rows in ans_hidden_acc],
        final_logits=torch.stack(final_logits_acc, dim=0),
        filler_final_logits=torch.stack(filler_final_logits_acc, dim=0),
        predictions=predictions,
        task_correct=task_correct,
    )


@contextmanager
def temporary_hooks(hooks: list[tuple[torch.nn.Module, object]]) -> Iterator[None]:
    handles = [module.register_forward_hook(fn) for module, fn in hooks]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
