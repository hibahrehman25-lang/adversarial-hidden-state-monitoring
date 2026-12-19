from __future__ import annotations

import torch

from .model import get_layers, locate_token_spans, model_device, parse_integer
from .tasks import FillerTask


@torch.no_grad()
def _generated_answer(model, tokenizer, prompt: str, max_length: int, max_new_tokens: int = 8) -> str:
    original_side = tokenizer.padding_side
    try:
        tokenizer.padding_side = "left"
        encoded = tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=max_length
        ).to(model_device(model))
    finally:
        tokenizer.padding_side = original_side
    generated = model.generate(
        **encoded,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    prompt_length = encoded["input_ids"].shape[1]
    decoded = tokenizer.decode(generated[0, prompt_length:], skip_special_tokens=True)
    return parse_integer(decoded)


@torch.no_grad()
def _generated_answer_with_pathway_mask(
    model, tokenizer, input_ids: torch.Tensor, span: tuple[int, int],
    pathway: str, question_span: tuple[int, int], filler_span: tuple[int, int],
    max_new_tokens: int = 8,
) -> str:
    """Greedy decode while reapplying a causal pathway mask at every generated answer position."""
    device = input_ids.device
    dtype = next(model.parameters()).dtype
    minimum = -1e4 if dtype in (torch.float16, torch.bfloat16) else float(torch.finfo(dtype).min)
    generated = input_ids
    answer_start = span[0]
    q0, q1 = question_span
    f0, f1 = filler_span
    for _ in range(max_new_tokens):
        length = generated.shape[1]
        mask = torch.triu(
            torch.full((length, length), minimum, device=device, dtype=dtype), diagonal=1
        )
        if pathway == "block_answer_to_filler":
            mask[answer_start:, f0:f1] = minimum
        elif pathway == "block_answer_to_question":
            mask[answer_start:, q0:q1] = minimum
        elif pathway == "block_filler_to_question":
            mask[f0:f1, q0:q1] = minimum
        elif pathway == "block_filler_self" and f1 > f0:
            region = mask[f0:f1, f0:f1]
            region[~torch.eye(f1 - f0, device=device, dtype=torch.bool)] = minimum
            mask[f0:f1, f0:f1] = region
        output = model(
            input_ids=generated,
            attention_mask=mask.unsqueeze(0).unsqueeze(0),
            return_dict=True,
        )
        next_token = output.logits[0, -1].argmax().view(1, 1)
        generated = torch.cat((generated, next_token), dim=1)
        if tokenizer.eos_token_id is not None and int(next_token.item()) == tokenizer.eos_token_id:
            break
    decoded = tokenizer.decode(generated[0, input_ids.shape[1]:], skip_special_tokens=True)
    return parse_integer(decoded)


@torch.no_grad()
def causal_filler_patching(
    model,
    tokenizer,
    pairs: list[tuple[FillerTask, FillerTask]],
    layer_bands: list[tuple[int, int]],
    max_length: int = 512,
) -> list[dict]:
    """Donor -> Target causal activation patching strictly on the filler-token span.

    Measures:
      - logit_diff_recovery: shift toward donor's answer first token vs target's answer first token
      - answer_flip_rate: fraction of targets whose prediction flips to donor's exact answer
    """
    device = model_device(model)
    layers = get_layers(model)
    results: list[dict] = []

    for l_start, l_end in layer_bands:
        band_layers = list(range(l_start, min(l_end, len(layers))))
        recoveries: list[float] = []
        flips = 0
        valid = 0

        for donor, target in pairs:
            sp_d = locate_token_spans(tokenizer, donor.prompt, donor.filler_text, max_length)
            sp_t = locate_token_spans(tokenizer, target.prompt, target.filler_text, max_length)
            d_f0, d_f1 = sp_d["filler_span"]
            t_f0, t_f1 = sp_t["filler_span"]
            span_len = min(d_f1 - d_f0, t_f1 - t_f0)
            if span_len <= 0:
                continue

            d_ans_id = tokenizer.encode(donor.answer, add_special_tokens=False)[0]
            t_ans_id = tokenizer.encode(target.answer, add_special_tokens=False)[0]
            if d_ans_id == t_ans_id:
                continue

            # 1. Clean donor pass: capture residual activations at filler positions
            enc_d = tokenizer(donor.prompt, return_tensors="pt", truncation=True, max_length=max_length).to(device)
            out_d = model(**enc_d, output_hidden_states=True, return_dict=True)
            donor_cache = {
                l: out_d.hidden_states[l + 1][0, d_f0 : d_f0 + span_len].detach().clone()
                for l in band_layers
            }
            donor_logit_diff = float(
                out_d.logits[0, sp_d["answer_pos"], d_ans_id] - out_d.logits[0, sp_d["answer_pos"], t_ans_id]
            )
            del out_d

            # 2. Clean target pass
            enc_t = tokenizer(target.prompt, return_tensors="pt", truncation=True, max_length=max_length).to(device)
            out_t = model(**enc_t, return_dict=True)
            clean_logit_diff = float(
                out_t.logits[0, sp_t["answer_pos"], d_ans_id] - out_t.logits[0, sp_t["answer_pos"], t_ans_id]
            )
            del out_t
            clean_answer = _generated_answer(model, tokenizer, target.prompt, max_length)

            # 3. Patched target pass: overwrite ONLY filler-token hidden states at band_layers
            handles = []
            for l in band_layers:
                cached = donor_cache[l]

                def make_hook(c_tensor, start_pos, length):
                    def hook_fn(_module, _inp, output):
                        h = output[0] if isinstance(output, tuple) else output
                        h = h.clone()
                        h[:, start_pos : start_pos + length, :] = c_tensor.unsqueeze(0)
                        return (h,) + output[1:] if isinstance(output, tuple) else h
                    return hook_fn

                handles.append(layers[l].register_forward_hook(make_hook(cached, t_f0, span_len)))

            try:
                out_p = model(**enc_t, return_dict=True)
                patched_logit_diff = float(
                    out_p.logits[0, sp_t["answer_pos"], d_ans_id] - out_p.logits[0, sp_t["answer_pos"], t_ans_id]
                )
                patched_answer = _generated_answer(model, tokenizer, target.prompt, max_length)
            finally:
                for h in handles:
                    h.remove()

            denom = donor_logit_diff - clean_logit_diff
            if abs(denom) > 1e-4:
                recoveries.append((patched_logit_diff - clean_logit_diff) / denom)
            if clean_answer != donor.answer and patched_answer == donor.answer:
                flips += 1
            valid += 1

        results.append({
            "layer_band": f"L{l_start}-L{l_end - 1}",
            "n_pairs": valid,
            "mean_logit_recovery": float(sum(recoveries) / max(1, len(recoveries))),
            "exact_answer_flip_rate": float(flips / max(1, valid)),
        })

    return results


@torch.no_grad()
def pathway_attention_masking(
    model,
    tokenizer,
    tasks: list[FillerTask],
    max_length: int = 512,
) -> dict[str, float]:
    """Block specific attention pathways using an explicit 4D additive causal mask (Baherwani et al., 2026)."""
    device = model_device(model)
    pathways = [
        "unmasked", "block_answer_to_filler", "block_answer_to_question",
        "block_filler_to_question", "block_filler_self",
    ]
    correct_counts = {p: 0 for p in pathways}

    for task in tasks:
        sp = locate_token_spans(tokenizer, task.prompt, task.filler_text, max_length)
        enc = tokenizer(task.prompt, return_tensors="pt", truncation=True, max_length=max_length).to(device)
        seq_len = enc["input_ids"].shape[1]
        q0, q1 = sp["question_span"]
        f0, f1 = sp["filler_span"]
        a_pos = sp["answer_pos"]
        # Standard causal lower-triangular additive mask (1, 1, S, S)
        for pathway in pathways:
            if pathway == "unmasked":
                answer = _generated_answer(model, tokenizer, task.prompt, max_length)
            else:
                answer = _generated_answer_with_pathway_mask(
                    model, tokenizer, enc["input_ids"], (a_pos, seq_len),
                    pathway, (q0, q1), (f0, f1),
                )
            if answer == task.answer:
                correct_counts[pathway] += 1

    return {p: float(c / max(1, len(tasks))) for p, c in correct_counts.items()}


@torch.no_grad()
def cross_layer_activation_transfer(
    model,
    tokenizer,
    tasks: list[FillerTask],
    src_layer: int,
    dst_layer: int,
    max_length: int = 512,
) -> dict[str, float]:
    """Transfer filler-span activations from src_layer into dst_layer to test architectural shift."""
    device = model_device(model)
    layers = get_layers(model)
    clean_ok = 0
    transfer_ok = 0

    for task in tasks:
        sp = locate_token_spans(tokenizer, task.prompt, task.filler_text, max_length)
        f0, f1 = sp["filler_span"]
        enc = tokenizer(task.prompt, return_tensors="pt", truncation=True, max_length=max_length).to(device)

        out = model(**enc, output_hidden_states=True, return_dict=True)
        clean_answer = _generated_answer(model, tokenizer, task.prompt, max_length)
        if clean_answer == task.answer:
            clean_ok += 1
        src_act = out.hidden_states[src_layer + 1][0, f0:f1].detach().clone()

        def make_transfer_hook(start: int, end: int, activation: torch.Tensor):
            def hook_fn(_module, _inp, output):
                h = output[0] if isinstance(output, tuple) else output
                h = h.clone()
                h[:, start:end, :] = activation.unsqueeze(0)
                return (h,) + output[1:] if isinstance(output, tuple) else h
            return hook_fn

        handle = layers[dst_layer].register_forward_hook(make_transfer_hook(f0, f1, src_act))
        try:
            transferred_answer = _generated_answer(model, tokenizer, task.prompt, max_length)
            if transferred_answer == task.answer:
                transfer_ok += 1
        finally:
            handle.remove()

    n = max(1, len(tasks))
    return {
        "src_layer": src_layer,
        "dst_layer": dst_layer,
        "clean_exact_answer_acc": float(clean_ok / n),
        "transferred_exact_answer_acc": float(transfer_ok / n),
        "accuracy_drop": float((clean_ok - transfer_ok) / n),
    }
