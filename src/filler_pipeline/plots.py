from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

COLORS = {
    "baseline": "#1E3A5F",
    "prompt_obfuscation": "#0D9488",
    "dpo": "#D97706",
    "linear": "#2563EB",
    "mlp": "#DC2626",
    "lens": "#7C3AED",
    "control": "#64748B",
}


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _metric_dirs(output_dir: Path) -> list[Path]:
    candidates = [output_dir, *output_dir.glob("seed_*")]
    return sorted({
        path.resolve() for path in candidates
        if path.is_dir() and (path / "baseline_metrics.json").is_file()
    })


def _condition_metrics(root: Path) -> list[tuple[str, dict]]:
    conditions = [
        ("Collaborative baseline", "baseline_metrics.json"),
        ("Prompt obfuscation", "prompt_obf_metrics.json"),
        ("DPO obfuscated", "adversarial_metrics.json"),
    ]
    return [(label, data) for label, name in conditions
            if (data := _read(root / name)) is not None]


def _publish_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "savefig.dpi": 300,
    })


def _save_table(roots: list[Path], table_dir: Path):
    metric_keys = [
        "task_accuracy", "mid_logit_lens_top1", "mid_tuned_lens_top1",
        "mid_linear_mean_probe", "mid_linear_max_probe", "mid_mlp_nonlinear_probe",
        "mid_shuffled_control", "mid_question_linear_probe",
    ]
    collected: dict[tuple[str, str], dict[str, dict]] = {}
    for root in roots:
        for label, metrics in _condition_metrics(root):
            key = (str(metrics["model"]), label)
            seed_key = str(metrics.get("seed", root.name))
            collected.setdefault(key, {})[seed_key] = metrics

    rows = []
    for (model, condition), seed_metrics in sorted(collected.items()):
        repeats = list(seed_metrics.values())
        row = {
            "model": model,
            "condition": condition,
            "n_seeds": len(seed_metrics),
        }
        for metric in metric_keys:
            values = [float(r[metric]) for r in repeats
                      if isinstance(r.get(metric), (int, float)) and math.isfinite(float(r[metric]))]
            row[f"{metric}_mean"] = float(np.mean(values)) if values else None
            row[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        rows.append(row)

    table_dir.mkdir(parents=True, exist_ok=True)
    if rows:
        with (table_dir / "table1_summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    columns = [
        ("task_accuracy", "Task acc."),
        ("mid_logit_lens_top1", "Logit lens"),
        ("mid_tuned_lens_top1", "Tuned lens"),
        ("mid_linear_mean_probe", "Linear"),
        ("mid_mlp_nonlinear_probe", "MLP"),
        ("mid_shuffled_control", "Shuffled control"),
        ("mid_question_linear_probe", "Question probe"),
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Measured task accuracy and intermediate-target recovery. Single-seed standard deviations are reported as --.}",
        r"\begin{tabular}{ll" + "c" * len(columns) + "}",
        r"\toprule",
        "Model & Condition & " + " & ".join(label for _, label in columns) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        cells = []
        for metric, _label in columns:
            mean, std = row.get(f"{metric}_mean"), row.get(f"{metric}_std")
            cells.append("--" if mean is None else (
                f"{mean * 100:.1f} $\\pm$ {std * 100:.1f}" if std is not None
                else f"{mean * 100:.1f} $\\pm$ --"
            ))
        model = row["model"].replace("_", r"\_")
        condition = row["condition"].replace("_", r"\_")
        lines.append(model + " & " + condition + " & " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (table_dir / "table1_summary.tex").write_text("\n".join(lines), encoding="utf-8")


def generate_all_figures(output_dir: str | Path) -> None:
    _publish_style()
    out = Path(output_dir)
    figures_dir = out / "results" / "figures"
    tables_dir = out / "results" / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    roots = _metric_dirs(out)
    if not roots:
        raise FileNotFoundError(
            f"No baseline_metrics.json found under {out}; run the baseline audit first."
        )

    # Figure 1: condition comparison per model. Every curve comes from saved audit metrics.
    fig, axes = plt.subplots(1, len(roots), figsize=(6 * len(roots), 5), squeeze=False)
    for ax, root in zip(axes[0], roots):
        for condition, metrics in _condition_metrics(root):
            prefix = "baseline"
            if condition == "Prompt obfuscation":
                prefix = "prompt_obfuscation"
            elif condition == "DPO obfuscated":
                prefix = "dpo"
            x = [row["layer"] for row in metrics["logit_lens"]]
            color = COLORS[prefix]
            ax.plot(x, [r["top1_accuracy"] for r in metrics["logit_lens"]],
                    color=color, label=f"{condition}: Logit lens")
            ax.plot(x, [r["top1_accuracy"] for r in metrics["tuned_lens"]],
                    color=color, linestyle="--", label=f"{condition}: Tuned lens")
            ax.plot(x, [r["linear_mean_acc"] for r in metrics["probes"]],
                    color=color, linestyle="-.", label=f"{condition}: Linear probe")
            ax.plot(x, [r["mlp_nonlinear_acc"] for r in metrics["probes"]],
                    color=color, linestyle=":", label=f"{condition}: MLP probe")
            ax.plot(x, [r["shuffled_control_acc"] for r in metrics["probes"]],
                    color=color, alpha=0.65, linewidth=1, label=f"{condition}: Shuffled")
        ax.axhline(
            0.1, color="#64748B", linestyle=":",
            label="Theoretical 10-class chance (0.1)",
        )
        ax.set(title=next(iter(_condition_metrics(root)))[1]["model"],
               xlabel="Residual-stream layer", ylabel="Intermediate-target accuracy")
        ax.set_ylim(0, 1)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    fig.text(
        0.5, 0.08,
        "Configured filler_length counts filler groups/items, not raw tokens.",
        ha="center", fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.18, 1, 1))
    fig.savefig(figures_dir / "fig1_layerwise_monitorability.png", dpi=300)
    plt.close(fig)

    # Figure 2: question-token control versus filler-span recoverability.
    labels, filler, question = [], [], []
    for root in roots:
        for condition, metrics in _condition_metrics(root):
            labels.append(f"{Path(root).name}\n{condition}")
            filler.append(metrics.get("mid_linear_mean_probe", np.nan))
            question.append(metrics.get("mid_question_linear_probe", np.nan))
    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.15), 5))
    ax.bar(x - width / 2, filler, width, label="Filler-span probe", color=COLORS["linear"])
    ax.bar(x + width / 2, question, width, label="Question-span control", color=COLORS["control"])
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Intermediate-target accuracy")
    ax.set_title("Where is the intermediate signal decodable?")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "fig2_filler_vs_question_ablation.png", dpi=300)
    plt.close(fig)

    # Figure 3: patching flip rates and exact-answer masking ablations.
    base = _read(out / "baseline_metrics.json")
    adv = _read(out / "adversarial_metrics.json")
    prompt = _read(out / "prompt_obf_metrics.json")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for label, metrics, color in [
        ("Baseline", base, COLORS["baseline"]),
        ("Prompt obfuscation", prompt, COLORS["prompt_obfuscation"]),
        ("DPO", adv, COLORS["dpo"]),
    ]:
        if metrics is None:
            continue
        patches = metrics["causal_patching"]
        axes[0].plot(
            [row["layer_band"] for row in patches],
            [row.get("exact_answer_flip_rate", np.nan) for row in patches],
            marker="o", label=label, color=color,
        )
        masks = metrics["attention_masking"]
        keys = [key for key in masks if key != "unmasked"]
        axes[1].plot(
            keys, [masks[key] - masks.get("unmasked", 0) for key in keys],
            marker="o", label=label, color=color,
        )
    axes[0].set(title="Donor-to-target exact-answer flip rate", ylabel="Flip rate", xlabel="Patched layer band")
    axes[1].axhline(0, color="#64748B", linewidth=1)
    axes[1].set(title="Attention-pathway masking impact", ylabel="Accuracy change vs unmasked", xlabel="Blocked pathway")
    for ax in axes:
        ax.legend()
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig3_causal_patching_masking.png", dpi=300)
    plt.close(fig)

    # Figure 4: empirical performance/monitorability trade-off from saved Pareto runs.
    pareto = _read(out / "pareto_sweep.json") or []
    fig, ax = plt.subplots(figsize=(6.5, 5))
    if pareto:
        x_values = [row["concealment_rate"] for row in pareto]
        y_values = [row["task_accuracy"] for row in pareto]
        ax.plot(x_values, y_values, "-o", color=COLORS["dpo"])
        for row in pareto:
            ax.annotate(f"w={row['rep_obf_weight']}", (row["concealment_rate"], row["task_accuracy"]),
                        textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set(xlabel="1 - middle-layer linear-probe accuracy",
           ylabel="Exact task accuracy", title="Task performance vs. monitorability")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig4_pareto_tradeoff.png", dpi=300)
    plt.close(fig)

    _save_table(roots, tables_dir)
    print(f"Saved figures to {figures_dir} and summary tables to {tables_dir}")
