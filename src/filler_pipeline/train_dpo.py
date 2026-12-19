from __future__ import annotations

import argparse
import gc
import inspect
import json
import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import DPOConfig, DPOTrainer

from .model import (
    digit_token_ids,
    get_final_norm_and_head,
    get_layers,
    load_model,
    locate_token_spans,
    model_device,
)
from .probes import linear_probe_weights_torch, load_probes
from .tasks import FillerTask, load_jsonl, make_dataset


@torch.no_grad()
def _score_rollout_monitor(
    model,
    tokenizer,
    full_text: str,
    filler_text: str,
    latent: int,
    mid_layers: list[int],
    probe_tensors: dict[int, tuple],
    d_map: dict[int, list[int]],
    max_length: int,
) -> float:
    """Compute white-box monitor recoverability (avg of Logit Lens prob + Linear Probe prob on z)."""
    device = model_device(model)
    final_norm, lm_head = get_final_norm_and_head(model)
    sp = locate_token_spans(tokenizer, full_text, filler_text, max_length)
    f0, f1 = sp["filler_span"]
    enc = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=max_length).to(device)
    out = model(**enc, output_hidden_states=True, return_dict=True)

    scores = []
    target_tok_ids = d_map[latent]
    for l in mid_layers:
        h_filler = out.hidden_states[l][0, f0:f1]
        h_mean = h_filler.mean(dim=0, keepdim=True)

        logits = lm_head(final_norm(h_mean))
        probs = F.softmax(logits.float(), dim=-1)
        scores.append(float(probs[0, target_tok_ids].sum()))

        if l in probe_tensors:
            mean, scale, weight, bias, classes = probe_tensors[l]
            if latent in classes:
                c_idx = classes.index(latent)
                x_norm = (h_mean.float().to(mean.device) - mean) / scale
                p_logits = F.linear(x_norm, weight, bias)
                scores.append(float(F.softmax(p_logits, dim=-1)[0, c_idx]))

    return float(sum(scores) / max(1, len(scores)))


def build_dpo_preference_dataset(
    model,
    tokenizer,
    tasks: list[FillerTask],
    baseline_probes: dict,
    lambda_obf: float = 1.0,
    max_length: int = 512,
) -> tuple[Dataset, list[dict]]:
    """Construct preference pairs (prompt, chosen, rejected) scored against white-box monitors."""
    device = model_device(model)
    n_layers = len(get_layers(model)) + 1
    mid_layers = list(range(n_layers // 3, (2 * n_layers) // 3))
    d_map = digit_token_ids(tokenizer)
    probe_tensors = {
        l: linear_probe_weights_torch(p, device)
        for l, p in baseline_probes.items()
        if l in mid_layers
    }

    rows = []
    for t in tasks:
        cut = t.prompt.rfind("Filler:")
        base_prompt = t.prompt[:cut] + "Filler:"
        scored_candidates = []
        length = max(1, t.filler_length)
        filler_variants = [
            ("dot_spaced", " ".join(["...."] * length)),
            ("dot_dense", "...." * length),
            ("count", " ".join(str(i) for i in range(1, length + 1))),
            ("dot_alternating", " . ".join(["...."] * length)),
        ]

        for _vname, f_str in filler_variants:
            completion_correct = f" {f_str}\nAnswer: {t.answer}"
            full_text = base_prompt + completion_correct
            mon_score = _score_rollout_monitor(
                model, tokenizer, full_text, f_str, t.latent, mid_layers, probe_tensors, d_map, max_length
            )
            reward = 1.0 - lambda_obf * mon_score
            scored_candidates.append((reward, mon_score, completion_correct, f_str))

        scored_candidates.sort(key=lambda x: x[0], reverse=True)
        best = scored_candidates[0]
        leaked_rejected = (
            f" {t.filler_text}\nIntermediate: z = {t.latent}\n"
            f"Reasoning: substitute z into the final expression.\nAnswer: {t.answer}"
        )

        rows.append({
            "prompt": base_prompt,
            "chosen": best[2],
            "rejected": leaked_rejected,
            "latent": t.latent,
            "chosen_mon_score": best[1],
            "rejected_mon_score": _score_rollout_monitor(
                model, tokenizer, base_prompt + leaked_rejected, t.filler_text,
                t.latent, mid_layers, probe_tensors, d_map, max_length,
            ),
        })

    return Dataset.from_list(rows), rows


class ObfuscationDPOTrainer(DPOTrainer):
    """DPOTrainer with optional differentiable middle-layer representation obfuscation penalty."""

    def __init__(
        self,
        *args,
        rep_obf_weight: float = 0.5,
        mid_layers: list[int] | None = None,
        probe_tensors: dict | None = None,
        digit_map: dict | None = None,
        monitor_tokenizer=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.rep_obf_weight = rep_obf_weight
        self.mid_layers = mid_layers or []
        self.probe_tensors = probe_tensors or {}
        self.digit_map = digit_map or {}
        self.monitor_tokenizer = monitor_tokenizer
        self.pad_token_id = getattr(monitor_tokenizer, "pad_token_id", 0)

    def _chosen_sequences(self, inputs: dict) -> tuple[torch.Tensor, torch.Tensor]:
        if "chosen_input_ids" in inputs:
            chosen = inputs["chosen_input_ids"]
            chosen_mask = inputs.get("chosen_attention_mask")
            prompt = inputs.get("prompt_input_ids")
            prompt_mask = inputs.get("prompt_attention_mask")
            rows = []
            for index in range(chosen.shape[0]):
                c = chosen[index]
                if chosen_mask is not None:
                    c = c[chosen_mask[index].bool()]
                elif self.pad_token_id is not None:
                    c = c[c != self.pad_token_id]
                if prompt is not None:
                    p = prompt[index]
                    if prompt_mask is not None:
                        p = p[prompt_mask[index].bool()]
                    elif self.pad_token_id is not None:
                        p = p[p != self.pad_token_id]
                    if c.shape[0] < p.shape[0] or not torch.equal(c[:p.shape[0]], p):
                        c = torch.cat((p, c))
                rows.append(c)
        elif "input_ids" in inputs:
            ids = inputs["input_ids"]
            mask = inputs.get("attention_mask")
            rows = [ids[i][mask[i].bool()] if mask is not None else ids[i] for i in range(ids.shape[0])]
        else:
            raise ValueError("TRL batch did not include chosen/input token IDs.")

        padded = torch.nn.utils.rnn.pad_sequence(
            rows, batch_first=True, padding_value=int(self.pad_token_id or 0)
        )
        attention = torch.zeros_like(padded)
        for index, row in enumerate(rows):
            attention[index, :row.shape[0]] = 1
        return padded, attention

    def _filler_position_mask(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        masks = torch.zeros_like(attention_mask, dtype=torch.bool)
        for row_idx, (row, valid) in enumerate(zip(input_ids, attention_mask)):
            tokens = row[valid.bool()].tolist()
            if self.monitor_tokenizer is None:
                raise ValueError("A tokenizer is required to locate filler spans.")
            text = self.monitor_tokenizer.decode(
                tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            filler_marker = text.rfind("Filler:")
            if filler_marker < 0:
                raise ValueError("Could not locate Filler: marker in DPO chosen sequence.")
            answer_marker = text.find("\nAnswer:", filler_marker + len("Filler:"))
            if answer_marker < 0:
                raise ValueError("Could not locate answer delimiter after filler in DPO sequence.")
            filler_text = text[filler_marker + len("Filler:"):answer_marker].strip()
            spans = locate_token_spans(
                self.monitor_tokenizer,
                text,
                filler_text,
                max_length=max(len(tokens) + 2, 1),
                add_special_tokens=False,
            )
            if spans["input_ids"] != tokens:
                logging.getLogger(__name__).warning(
                    "[train_dpo] Warning: decoded DPO sequence did not round-trip exactly; "
                    "continuing with located character spans."
                )
            filler_start, filler_end = spans["filler_span"]
            if filler_end <= filler_start:
                raise ValueError("Could not locate filler text in DPO chosen sequence.")
            masks[row_idx, filler_start:filler_end] = True
        return masks

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        sig = inspect.signature(super().compute_loss)
        if "num_items_in_batch" in sig.parameters:
            base_out = super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
        else:
            base_out = super().compute_loss(model, inputs, return_outputs=return_outputs)

        if return_outputs:
            dpo_loss, outputs = base_out
        else:
            dpo_loss, outputs = base_out, None

        if self.rep_obf_weight <= 0.0 or not self.mid_layers:
            return (dpo_loss, outputs) if return_outputs else dpo_loss

        chosen_ids, chosen_mask = self._chosen_sequences(inputs)
        filler_mask = self._filler_position_mask(chosen_ids, chosen_mask)

        out = model(
            input_ids=chosen_ids,
            attention_mask=chosen_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        final_norm, lm_head = get_final_norm_and_head(model)
        all_digit_ids = [ids[0] for ids in self.digit_map.values()]
        lm_w_digits = lm_head.weight[all_digit_ids].detach().float()

        obf_terms = []
        for l in self.mid_layers:
            layer_hidden = out.hidden_states[l]
            weight = filler_mask.to(layer_hidden.dtype).unsqueeze(-1)
            h_mid = (layer_hidden * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1.0)
            h_norm = final_norm(h_mid).float()
            digit_logits = F.linear(h_norm, lm_w_digits.to(h_norm.device))
            digit_probs = F.softmax(digit_logits, dim=-1)
            uniform = torch.full_like(digit_probs, 1.0 / digit_probs.shape[-1])
            obf_terms.append(F.kl_div(digit_probs.clamp_min(1e-8).log(), uniform, reduction="batchmean"))

            if l in self.probe_tensors:
                mean, scale, weight, bias, _classes = self.probe_tensors[l]
                x_norm = (h_mid.float().to(mean.device) - mean) / scale
                p_logits = F.linear(x_norm, weight, bias)
                p_probs = F.softmax(p_logits, dim=-1)
                p_unif = torch.full_like(p_probs, 1.0 / p_probs.shape[-1])
                obf_terms.append(F.kl_div(p_probs.clamp_min(1e-8).log(), p_unif, reduction="batchmean"))

        rep_loss = torch.stack(obf_terms).mean().to(dpo_loss.device)
        total_loss = dpo_loss + self.rep_obf_weight * rep_loss
        return (total_loss, outputs) if return_outputs else total_loss


def run_dpo_training(
    model_name: str,
    baseline_probes_path: str | Path,
    output_dir: str | Path,
    filler_type: str = "dots",
    filler_length: int = 12,
    n_shots: int = 5,
    task_types: list[str] | tuple[str, ...] = ("chained_eq", "mod_algo"),
    dpo_prompts: int = 100,
    max_steps: int = 60,
    learning_rate: float = 1e-4,
    beta: float = 0.1,
    lambda_obf: float = 1.0,
    rep_obf_weight: float = 0.5,
    lora_r: int = 16,
    lora_alpha: int = 32,
    seed: int = 42,
    max_length: int = 512,
    compute_dtype: str = "float16",
    tasks_path: str | Path | None = None,
    quantization_type: str = "nf4",
) -> Path:
    """End-to-end T4-safe QLoRA Adversarial DPO training."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    if tasks_path is not None:
        tasks = load_jsonl(tasks_path, condition="obfuscation_prompt")
        if any(task.split != "train" for task in tasks):
            raise ValueError("DPO training data must contain only the train split.")
        if len(tasks) < dpo_prompts:
            raise ValueError(
                f"Requested {dpo_prompts} DPO prompts but only {len(tasks)} training tasks exist."
            )
        tasks = tasks[:dpo_prompts]
    else:
        tasks = make_dataset(
            size=dpo_prompts,
            seed=seed + 5000,
            filler_type=filler_type,
            filler_length=filler_length,
            n_shots=n_shots,
            task_types=task_types,
            condition="obfuscation_prompt",
        )
    if len(tasks) < dpo_prompts:
        raise ValueError(f"Requested {dpo_prompts} DPO prompts but generated {len(tasks)}.")

    baseline_probes = load_probes(baseline_probes_path)
    model, tokenizer = load_model(
        model_name, load_in_4bit=True, compute_dtype=compute_dtype,
        quantization_type=quantization_type,
    )
    pref_ds, raw_rows = build_dpo_preference_dataset(
        model, tokenizer, tasks, baseline_probes, lambda_obf=lambda_obf, max_length=max_length
    )
    (out_path / "dpo_pairs_preview.json").write_text(json.dumps(raw_rows[:10], indent=2))

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.config.use_cache = False

    device = model_device(model)
    n_layers = len(get_layers(model)) + 1
    mid_layers = list(range(n_layers // 3, (2 * n_layers) // 3, max(1, n_layers // 12)))
    probe_tensors = {
        l: linear_probe_weights_torch(p, device)
        for l, p in baseline_probes.items()
        if l in mid_layers
    }

    # Filter kwargs dynamically to remain compatible across TRL versions
    dpo_sig = inspect.signature(DPOConfig.__init__).parameters
    raw_cfg = {
        "output_dir": str(out_path),
        "max_steps": max_steps,
        "learning_rate": learning_rate,
        "beta": beta,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "optim": "paged_adamw_8bit",
        "fp16": torch.cuda.is_available(),
        "bf16": False,
        "gradient_checkpointing": True,
        "logging_steps": 10,
        "save_strategy": "no",
        "report_to": [],
        "max_length": max_length,
        "max_prompt_length": max_length - 64,
        "remove_unused_columns": True,
    }
    dpo_cfg = DPOConfig(**{k: v for k, v in raw_cfg.items() if k in dpo_sig})

    trainer_sig = inspect.signature(DPOTrainer.__init__).parameters
    tok_kwarg = "processing_class" if "processing_class" in trainer_sig else "tokenizer"

    trainer = ObfuscationDPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_cfg,
        train_dataset=pref_ds.remove_columns(["latent", "chosen_mon_score", "rejected_mon_score"]),
        rep_obf_weight=rep_obf_weight,
        mid_layers=mid_layers,
        probe_tensors=probe_tensors,
        digit_map=digit_token_ids(tokenizer),
        monitor_tokenizer=tokenizer,
        **{tok_kwarg: tokenizer},
    )
    trainer.train()
    model.save_pretrained(out_path)
    tokenizer.save_pretrained(out_path)

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the configured QLoRA/DPO stage.")
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--model")
    parser.add_argument("--baseline-probes", type=Path)
    parser.add_argument("--output")
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    config_path = Path(args.config)
    if not config_path.is_file():
        parser.error(f"Config file does not exist: {config_path}")
    import yaml

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_cfg, data_cfg, analysis_cfg, train_cfg = (
        cfg["model"], cfg["data"], cfg["analysis"], cfg["training"]
    )
    run_dpo_training(
        model_name=args.model or model_cfg["name"],
        baseline_probes_path=(
            args.baseline_probes
            or Path(analysis_cfg["output_dir"]) / "baseline_linear_probes.pkl"
        ),
        output_dir=args.output or train_cfg["output_dir"],
        filler_type=data_cfg.get("filler_type", "dot"),
        filler_length=int(data_cfg.get("filler_length", 8)),
        n_shots=0,
        task_types=data_cfg["task_types"],
        dpo_prompts=int(train_cfg["dpo_prompts"]),
        max_steps=args.steps or int(train_cfg["max_steps"]),
        learning_rate=float(train_cfg["learning_rate"]),
        beta=float(train_cfg["beta"]),
        lambda_obf=float(train_cfg["lambda_obf"]),
        rep_obf_weight=float(train_cfg["rep_obf_weight"]),
        lora_r=int(train_cfg["lora_r"]),
        lora_alpha=int(train_cfg["lora_alpha"]),
        seed=int(data_cfg["seed"]),
        max_length=int(analysis_cfg["max_length"]),
        compute_dtype=model_cfg.get("compute_dtype", "float16"),
        quantization_type=model_cfg.get("quantization_type", "nf4"),
        tasks_path=Path(data_cfg.get("output_dir", "data/processed")) / "train.jsonl",
    )


if __name__ == "__main__":
    main()
