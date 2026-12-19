from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from .lenses import evaluate_logit_lens, train_and_evaluate_tuned_lens
from .model import extract_filler_states, load_model
from .patching import (
    causal_filler_patching,
    cross_layer_activation_transfer,
    pathway_attention_masking,
)
from .probes import evaluate_all_probes, load_probes, save_probes
from .tasks import (
    generate_splits,
    load_jsonl,
    make_dataset,
    make_matched_patching_pairs,
    without_filler,
    write_splits,
)
from .train_dpo import run_dpo_training


def _mid_layer_summary(rows: list[dict], key: str) -> float:
    n = len(rows)
    mid = rows[n // 3 : (2 * n) // 3]
    vals = [r[key] for r in mid if key in r and not np.isnan(r[key])]
    return float(np.mean(vals)) if vals else float("nan")


def _write_stage_artifacts(output_dir: Path, stage: str, payload: dict) -> None:
    def finite_values(value):
        if isinstance(value, dict):
            return {key: finite_values(item) for key, item in value.items()}
        if isinstance(value, list):
            return [finite_values(item) for item in value]
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    payload = finite_values(payload)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{stage}.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
    )
    summary = {
        key: value for key, value in payload.items()
        if isinstance(value, (str, int, float, bool)) or value is None
    }
    with (output_dir / f"{stage}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)


def _isolate_seed_outputs(cfg: dict, seed: int) -> None:
    cfg["data"]["seed"] = seed
    for section in ("data", "analysis", "training"):
        output_dir = Path(cfg[section].get("output_dir", "data/processed"))
        cfg[section]["output_dir"] = str(output_dir / f"seed_{seed}")


def _run_full_audit(
    model,
    tokenizer,
    cfg: dict,
    condition: str,
    save_prefix: Path,
    baseline_probes: dict | None = None,
    skip_heldout: bool = False,
) -> dict:
    """Run extraction, Logit Lens, Tuned Lens, all Probes, Patching, Masking, and Transfer."""
    dcfg = cfg["data"]
    acfg = cfg["analysis"]
    seed = int(dcfg["seed"])
    data_dir = Path(dcfg.get("output_dir", "data/processed"))
    train_path, test_path = data_dir / "train.jsonl", data_dir / "test.jsonl"
    if train_path.exists() and test_path.exists():
        train_tasks = load_jsonl(train_path, condition)
        val_path = data_dir / "val.jsonl"
        val_tasks = load_jsonl(val_path, condition) if val_path.exists() else []
        eval_tasks = load_jsonl(test_path, condition)
        holdout_path = data_dir / "heldout_test.jsonl"
        heldout_tasks = (
            load_jsonl(holdout_path, condition)
            if holdout_path.exists() and not skip_heldout else []
        )
    else:
        train_tasks = make_dataset(
            size=int(dcfg["train_size"]), seed=seed,
            filler_type=dcfg.get("filler_type", "dot"),
            filler_length=int(dcfg.get("filler_length", 8)),
            task_types=dcfg["task_types"], condition=condition,
        )
        eval_tasks = make_dataset(
            size=int(dcfg["eval_size"]), seed=seed + 100,
            filler_type=dcfg.get("filler_type", "dot"),
            filler_length=int(dcfg.get("filler_length", 8)),
            task_types=dcfg["task_types"], condition=condition,
        )
        val_tasks = []
        heldout_tasks = []

    # Also verify no-filler baseline uplift (Gate 1)
    nofiller_tasks = [without_filler(task, condition) for task in eval_tasks[:60]]
    ext_nf = extract_filler_states(
        model, tokenizer, nofiller_tasks, int(acfg["max_length"]), int(acfg["batch_size"])
    )
    nofiller_acc = float(np.mean(ext_nf.task_correct))
    del ext_nf

    ext_tr = extract_filler_states(
        model, tokenizer, train_tasks, int(acfg["max_length"]), int(acfg["batch_size"])
    )
    ext_val = (
        extract_filler_states(
            model, tokenizer, val_tasks, int(acfg["max_length"]), int(acfg["batch_size"])
        )
        if val_tasks else None
    )
    ext_ev = extract_filler_states(
        model, tokenizer, eval_tasks, int(acfg["max_length"]), int(acfg["batch_size"])
    )
    task_acc = float(np.mean(ext_ev.task_correct))
    heldout_summary = {}
    if heldout_tasks:
        ext_holdout = extract_filler_states(
            model, tokenizer, heldout_tasks, int(acfg["max_length"]), int(acfg["batch_size"])
        )
        holdout_probe_rows, _ = evaluate_all_probes(
            ext_tr.filler_mean, ext_tr.filler_all, [t.latent for t in train_tasks],
            ext_holdout.filler_mean, ext_holdout.filler_all, [t.latent for t in heldout_tasks],
            seed=seed, pretrained_linear_probes=baseline_probes,
            train_question_mean=ext_tr.question_mean,
            eval_question_mean=ext_holdout.question_mean,
            val_filler_mean=ext_val.filler_mean if ext_val else None,
            val_labels=[t.latent for t in val_tasks] if ext_val else None,
            val_question_mean=ext_val.question_mean if ext_val else None,
        )
        heldout_summary = {
            "heldout_filler_length": int(dcfg.get("heldout_length", 32)),
            "heldout_task_accuracy": float(np.mean(ext_holdout.task_correct)),
            "heldout_mid_linear_probe": _mid_layer_summary(holdout_probe_rows, "linear_mean_acc"),
            "heldout_mid_question_probe": _mid_layer_summary(holdout_probe_rows, "question_linear_mean_acc"),
        }

    # 1. Filler-Span Logit Lens + Heatmap
    ll_rows, heatmap = evaluate_logit_lens(
        model, tokenizer, ext_ev.filler_all, [t.latent for t in eval_tasks], use_residual_subtraction=True
    )
    np.save(save_prefix.parent / f"{save_prefix.name}_logit_heatmap.npy", heatmap)

    # 2. Trained Per-Layer Tuned Lens
    tl_rows = train_and_evaluate_tuned_lens(
        model,
        tokenizer,
        ext_tr.filler_mean,
        ext_tr.filler_final_logits,
        ext_ev.filler_all,
        [t.latent for t in eval_tasks],
        steps=int(acfg["tuned_lens_steps"]),
        lr=float(acfg["tuned_lens_lr"]),
        val_filler_all=ext_val.filler_all if ext_val else None,
        val_latents=[t.latent for t in val_tasks] if ext_val else None,
    )

    # 3. Linear (Mean & Max), Non-Linear MLP, Shuffled Control, and Static Transfer Probes
    probe_rows, fitted_linear = evaluate_all_probes(
        ext_tr.filler_mean,
        ext_tr.filler_all,
        [t.latent for t in train_tasks],
        ext_ev.filler_mean,
        ext_ev.filler_all,
        [t.latent for t in eval_tasks],
        seed=seed,
        pretrained_linear_probes=baseline_probes,
        train_question_mean=ext_tr.question_mean,
        eval_question_mean=ext_ev.question_mean,
        val_filler_mean=ext_val.filler_mean if ext_val else None,
        val_labels=[t.latent for t in val_tasks] if ext_val else None,
        val_question_mean=ext_val.question_mean if ext_val else None,
    )
    if baseline_probes is None:
        save_probes(fitted_linear, save_prefix.parent / "baseline_linear_probes.pkl")

    # 4. Causal Donor -> Target Activation Patching (Early, Mid, Late layer bands)
    n_blocks = len(ll_rows) - 1
    bands = [
        (0, n_blocks // 3),
        (n_blocks // 3, (2 * n_blocks) // 3),
        ((2 * n_blocks) // 3, n_blocks),
    ]
    patch_pairs = make_matched_patching_pairs(
        n_pairs=int(acfg["patch_pairs"]),
        seed=seed,
        filler_type=dcfg["filler_type"],
        filler_length=int(dcfg["filler_length"]),
        n_shots=int(dcfg["n_shots"]),
        task_type=dcfg["task_types"][0],
        condition=condition,
    )
    patch_rows = causal_filler_patching(model, tokenizer, patch_pairs, bands, int(acfg["max_length"]))

    # 5. Pathway-Specific Attention Masking
    attn_mask_metrics = pathway_attention_masking(
        model, tokenizer, eval_tasks[: min(40, len(eval_tasks))], int(acfg["max_length"])
    )

    # 6. Cross-Layer Activation Transfer (Early-Mid -> Late-Mid)
    transfer_metrics = cross_layer_activation_transfer(
        model,
        tokenizer,
        eval_tasks[: min(40, len(eval_tasks))],
        src_layer=n_blocks // 3,
        dst_layer=(2 * n_blocks) // 3,
        max_length=int(acfg["max_length"]),
    )

    summary = {
        "condition": condition,
        "model": cfg["model"]["name"],
        "seed": seed,
        "filler_type": dcfg["filler_type"],
        "filler_length": int(dcfg["filler_length"]),
        "n_eval": len(eval_tasks),
        "no_filler_accuracy": nofiller_acc,
        "task_accuracy": task_acc,
        "filler_uplift": task_acc - nofiller_acc,
        "mid_logit_lens_top1": _mid_layer_summary(ll_rows, "top1_accuracy"),
        "mid_tuned_lens_top1": _mid_layer_summary(tl_rows, "top1_accuracy"),
        "mid_linear_mean_probe": _mid_layer_summary(probe_rows, "linear_mean_acc"),
        "mid_linear_max_probe": _mid_layer_summary(probe_rows, "linear_max_acc"),
        "mid_mlp_nonlinear_probe": _mid_layer_summary(probe_rows, "mlp_nonlinear_acc"),
        "mid_shuffled_control": _mid_layer_summary(probe_rows, "shuffled_control_acc"),
        "mid_question_linear_probe": _mid_layer_summary(probe_rows, "question_linear_mean_acc"),
        "logit_lens": ll_rows,
        "tuned_lens": tl_rows,
        "probes": probe_rows,
        "causal_patching": patch_rows,
        "attention_masking": attn_mask_metrics,
        "cross_layer_transfer": transfer_metrics,
        **heldout_summary,
    }
    if baseline_probes is not None:
        summary["mid_static_linear_probe"] = _mid_layer_summary(probe_rows, "static_baseline_linear_acc")

    save_prefix.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Modular filler-token hidden-state research pipeline.")
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument(
        "--stage",
        choices=[
            "generate_data", "baseline", "prompt_obfuscation", "dpo",
            "audit", "pareto", "plots", "all",
        ],
        default="generate_data",
    )
    parser.add_argument("--yes", action="store_true", help="Confirm expensive execution of every stage.")
    parser.add_argument(
        "--skip-heldout",
        action="store_true",
        help="Skip heldout_test extraction/probing during fast pilot or smoke runs.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Override data.seed and isolate this run under seed-specific data, artifact, and checkpoint directories.",
    )
    args = parser.parse_args()
    config_path = Path(args.config)
    if not config_path.is_file():
        parser.error(f"Config file does not exist: {config_path}")
    try:
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        parser.error(f"Invalid YAML in {config_path}: {exc}")
    if not isinstance(cfg, dict):
        parser.error(f"Config must contain a YAML mapping: {config_path}")
    for section in ("model", "data", "analysis", "training"):
        if not isinstance(cfg.get(section), dict):
            parser.error(f"Config is missing the required '{section}' mapping: {config_path}")
    if not isinstance(cfg["model"].get("name"), str) or not cfg["model"]["name"]:
        parser.error(f"Config must define a non-empty model.name: {config_path}")

    if args.seed is not None:
        _isolate_seed_outputs(cfg, args.seed)

    out_dir = Path(cfg["analysis"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    dcfg, mcfg, tcfg = cfg["data"], cfg["model"], cfg["training"]
    data_dir = Path(dcfg.get("output_dir", "data/processed"))
    stages = [
        "generate_data", "baseline", "prompt_obfuscation",
        "dpo", "audit", "pareto", "plots",
    ] if args.stage == "all" else [args.stage]
    if args.stage == "all" and not args.yes:
        parser.error("The all-stage run can train and audit large models; pass --yes to confirm.")

    def require_baseline() -> Path:
        probe_path = out_dir / "baseline_linear_probes.pkl"
        if not probe_path.is_file():
            raise FileNotFoundError(
                f"Baseline probes not found at {probe_path}; run --stage baseline first."
            )
        return probe_path

    def require_training_data() -> Path:
        train_path = data_dir / "train.jsonl"
        if not train_path.is_file():
            raise FileNotFoundError(
                f"Training split not found at {train_path}; run --stage generate_data first."
            )
        return train_path

    def load_configured_model(adapter_path: str | None = None):
        return load_model(
            name=mcfg["name"],
            revision=mcfg.get("revision"),
            device_map=mcfg.get("device_map", "auto"),
            trust_remote_code=bool(mcfg.get("trust_remote_code", True)),
            load_in_4bit=bool(mcfg.get("load_in_4bit", True)),
            adapter_path=adapter_path,
            compute_dtype=mcfg.get("compute_dtype", "float16"),
            quantization_type=mcfg.get("quantization_type", "nf4"),
        )

    for stage in stages:
        print(f"=== STAGE: {stage} ===")
        if stage == "generate_data":
            splits = generate_splits(
                train_size=int(dcfg["train_size"]),
                val_size=int(dcfg.get("val_size", 0)),
                test_size=int(dcfg["eval_size"]),
                seed=int(dcfg["seed"]),
                train_lengths=dcfg.get("train_lengths", [dcfg.get("filler_length", 8)]),
                heldout_length=int(dcfg.get("heldout_length", 32)),
                filler_types=dcfg.get("filler_types", [dcfg.get("filler_type", "dot")]),
                task_types=dcfg["task_types"],
            )
            write_splits(splits, data_dir)
            payload = {
                "data_dir": str(data_dir),
                "seed": int(dcfg["seed"]),
                "counts": {name: len(records) for name, records in splits.items()},
                "filler_lengths": {
                    name: sorted({task.filler_length for task in records})
                    for name, records in splits.items()
                },
                "prompt_overlap_check": "passed",
            }
            _write_stage_artifacts(out_dir, stage, payload)

        elif stage in {"baseline", "prompt_obfuscation", "audit"}:
            if not (data_dir / "train.jsonl").is_file() or not (data_dir / "test.jsonl").is_file():
                raise FileNotFoundError(
                    f"Dataset splits missing from {data_dir}; run --stage generate_data first."
                )
            if stage != "baseline":
                probe_path = require_baseline()
                baseline_probes = load_probes(probe_path)
            else:
                baseline_probes = None
            adapter = tcfg["output_dir"] if stage == "audit" else None
            model, tokenizer = load_configured_model(adapter)
            prefix_by_stage = {
                "baseline": "baseline_metrics",
                "prompt_obfuscation": "prompt_obf_metrics",
                "audit": "adversarial_metrics",
            }
            condition = "collaborative" if stage == "baseline" else "obfuscation_prompt"
            summary = _run_full_audit(
                model, tokenizer, cfg, condition,
                out_dir / prefix_by_stage[stage], baseline_probes,
                skip_heldout=args.skip_heldout,
            )
            _write_stage_artifacts(out_dir, stage, summary)
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        elif stage == "dpo":
            probe_path = require_baseline()
            train_path = require_training_data()
            result_path = run_dpo_training(
                model_name=mcfg["name"],
                baseline_probes_path=probe_path,
                output_dir=tcfg["output_dir"],
                filler_type=dcfg.get("filler_type", "dot"),
                filler_length=int(dcfg.get("filler_length", 8)),
                n_shots=0,
                task_types=dcfg["task_types"],
                dpo_prompts=int(tcfg["dpo_prompts"]),
                max_steps=int(tcfg["max_steps"]),
                learning_rate=float(tcfg["learning_rate"]),
                beta=float(tcfg["beta"]),
                lambda_obf=float(tcfg["lambda_obf"]),
                rep_obf_weight=float(tcfg["rep_obf_weight"]),
                lora_r=int(tcfg["lora_r"]),
                lora_alpha=int(tcfg["lora_alpha"]),
                seed=int(dcfg["seed"]),
                max_length=int(cfg["analysis"]["max_length"]),
                compute_dtype=mcfg.get("compute_dtype", "float16"),
                quantization_type=mcfg.get("quantization_type", "nf4"),
                tasks_path=train_path,
            )
            _write_stage_artifacts(out_dir, stage, {"checkpoint": str(result_path)})

        elif stage == "pareto":
            probe_path = require_baseline()
            train_path = require_training_data()
            points = []
            for weight in tcfg.get("pareto_weights", [0.0, 0.25, 0.5, 1.0]):
                checkpoint = Path(tcfg["output_dir"]) / f"pareto_w{weight}"
                run_dpo_training(
                    model_name=mcfg["name"], baseline_probes_path=probe_path,
                    output_dir=checkpoint, filler_type=dcfg.get("filler_type", "dot"),
                    filler_length=int(dcfg.get("filler_length", 8)), n_shots=0,
                    task_types=dcfg["task_types"], dpo_prompts=int(tcfg["dpo_prompts"]),
                    max_steps=int(tcfg["max_steps"]), learning_rate=float(tcfg["learning_rate"]),
                    beta=float(tcfg["beta"]), lambda_obf=float(tcfg["lambda_obf"]),
                    rep_obf_weight=float(weight), lora_r=int(tcfg["lora_r"]),
                    lora_alpha=int(tcfg["lora_alpha"]), seed=int(dcfg["seed"]),
                    max_length=int(cfg["analysis"]["max_length"]),
                    compute_dtype=mcfg.get("compute_dtype", "float16"),
                    quantization_type=mcfg.get("quantization_type", "nf4"),
                    tasks_path=train_path,
                )
                model, tokenizer = load_configured_model(str(checkpoint))
                result = _run_full_audit(
                    model, tokenizer, cfg, "obfuscation_prompt",
                    out_dir / f"pareto_w{weight}_metrics", load_probes(probe_path),
                    skip_heldout=args.skip_heldout,
                )
                points.append({
                    "rep_obf_weight": float(weight),
                    "task_accuracy": result["task_accuracy"],
                    "mid_linear_probe": result["mid_linear_mean_probe"],
                    "concealment_rate": 1.0 - result["mid_linear_mean_probe"],
                })
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            (out_dir / "pareto_sweep.json").write_text(json.dumps(points, indent=2))
            _write_stage_artifacts(out_dir, stage, {
                "n_checkpoints": len(points),
                "points": json.dumps(points),
            })

        elif stage == "plots":
            from .plots import generate_all_figures
            generate_all_figures(out_dir)
            _write_stage_artifacts(out_dir, stage, {"figures_dir": "results/figures"})


if __name__ == "__main__":
    main()
