from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def _fit_linear(
    x_train: np.ndarray, y_train: np.ndarray, seed: int, c_value: float = 0.5
) -> Pipeline:
    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            solver="lbfgs",
            max_iter=1000,
            tol=1e-3,
            C=c_value,
            random_state=seed,
        ),
    )
    pipe.fit(x_train, y_train)
    return pipe


def _fit_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
    alpha: float = 1e-2,
    hidden_layer_sizes: tuple[int, ...] | None = None,
) -> Pipeline:
    """Non-linear MLP probe to detect computation relocated off linear axes."""
    if hidden_layer_sizes is None:
        hidden_dim = x_train.shape[1]
        hidden_layer_sizes = (64, 32) if hidden_dim > 512 else (128, 64)
    pipe = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            alpha=alpha,
            max_iter=150,
            early_stopping=True,
            n_iter_no_change=10,
            tol=1e-3,
            random_state=seed,
        ),
    )
    pipe.fit(x_train, y_train)
    return pipe


def shuffled_label_control_accuracy(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    seed: int = 42,
) -> float:
    """Train on permuted labels and score against true held-out labels as a selectivity control."""
    shuffled = np.random.default_rng(seed).permutation(np.asarray(y_train))
    control = _fit_linear(np.asarray(x_train), shuffled, seed)
    return float(accuracy_score(y_eval, control.predict(np.asarray(x_eval))))


def evaluate_all_probes(
    train_filler_mean: list[torch.Tensor],
    train_filler_all: list[list[torch.Tensor]],
    train_labels: list[int],
    eval_filler_mean: list[torch.Tensor],
    eval_filler_all: list[list[torch.Tensor]],
    eval_labels: list[int],
    seed: int = 42,
    pretrained_linear_probes: dict[int, Pipeline] | None = None,
    train_question_mean: list[torch.Tensor] | None = None,
    eval_question_mean: list[torch.Tensor] | None = None,
    val_filler_mean: list[torch.Tensor] | None = None,
    val_labels: list[int] | None = None,
    val_question_mean: list[torch.Tensor] | None = None,
    fast_mode: bool = False,
    verbose: bool = False,
) -> tuple[list[dict], dict[int, Pipeline]]:
    """Train/eval Mean-Linear, Max-Token Linear, Non-Linear MLP, and Shuffled-Label Control probes.

    When `pretrained_linear_probes` is supplied (from the baseline model), also evaluates
    static-probe transfer on the adversarially obfuscated model (Gupta & Jenner, 2026).
    """
    y_train = np.asarray(train_labels)
    y_eval = np.asarray(eval_labels)
    use_validation = (
        not fast_mode
        and val_filler_mean is not None
        and val_labels is not None
    )
    y_val = np.asarray(val_labels) if use_validation else None

    fitted_linear: dict[int, Pipeline] = {}
    rows: list[dict] = []
    n_layers = len(train_filler_mean)

    for layer in range(n_layers):
        if verbose and (layer % 8 == 0 or layer == n_layers - 1):
            print(f"[probes] fitting layer {layer + 1}/{n_layers}...", flush=True)

        x_tr = train_filler_mean[layer].detach().float().numpy()
        x_ev = eval_filler_mean[layer].detach().float().numpy()

        if len(np.unique(y_train)) < 2:
            rows.append({"layer": layer, "linear_mean_acc": float("nan")})
            continue

        fit_x, fit_y = x_tr, y_train
        linear_c = 0.5
        mlp_alpha = 1e-2
        if use_validation:
            x_val = val_filler_mean[layer].detach().float().numpy()
            linear_c = max(
                (0.1, 1.0),
                key=lambda candidate: accuracy_score(
                    y_val, _fit_linear(x_tr, y_train, seed, candidate).predict(x_val)
                ),
            )
            mlp_alpha = max(
                (1e-2,),
                key=lambda candidate: accuracy_score(
                    y_val, _fit_mlp(x_tr, y_train, seed, candidate).predict(x_val)
                ),
            )
            fit_x = np.concatenate((x_tr, x_val), axis=0)
            fit_y = np.concatenate((y_train, y_val), axis=0)

        # 1. Retrained Mean-Pooled Linear Probe
        lin_probe = _fit_linear(fit_x, fit_y, seed, linear_c)
        fitted_linear[layer] = lin_probe
        pred_lin = lin_probe.predict(x_ev)

        # 2. Max-Pooled Token-Wise Linear Probe (score each filler token, take max-confidence token)
        tok_preds_max = []
        classes = lin_probe.classes_
        for i in range(len(y_eval)):
            tok_x = eval_filler_all[layer][i].detach().float().numpy()
            tok_probs = lin_probe.predict_proba(tok_x)  # (P_i, C)
            best_tok = int(np.argmax(tok_probs.max(axis=-1)))
            tok_preds_max.append(classes[int(np.argmax(tok_probs[best_tok]))])
        pred_max = np.asarray(tok_preds_max)

        # 3. Non-Linear MLP Probe (tests non-linear subspace encoding)
        mlp_probe = _fit_mlp(fit_x, fit_y, seed, mlp_alpha)
        pred_mlp = mlp_probe.predict(x_ev)

        # 4. Shuffled-Label Selectivity Control (Hewitt & Liang)
        row = {
            "layer": layer,
            "linear_mean_acc": float(accuracy_score(y_eval, pred_lin)),
            "linear_mean_bal_acc": float(balanced_accuracy_score(y_eval, pred_lin)),
            "linear_max_acc": float(accuracy_score(y_eval, pred_max)),
            "mlp_nonlinear_acc": float(accuracy_score(y_eval, pred_mlp)),
            "shuffled_control_acc": shuffled_label_control_accuracy(
                fit_x, fit_y, x_ev, y_eval, seed + 1
            ),
        }

        if train_question_mean is not None and eval_question_mean is not None:
            xq_train = train_question_mean[layer].detach().float().numpy()
            xq_eval = eval_question_mean[layer].detach().float().numpy()
            if use_validation and val_question_mean is not None:
                xq_val = val_question_mean[layer].detach().float().numpy()
                question_c = max(
                    (0.1, 1.0),
                    key=lambda candidate: accuracy_score(
                        y_val, _fit_linear(xq_train, y_train, seed, candidate).predict(xq_val)
                    ),
                )
                xq_train = np.concatenate((xq_train, xq_val), axis=0)
                xq_labels = np.concatenate((y_train, y_val), axis=0)
                question_probe = _fit_linear(xq_train, xq_labels, seed, question_c)
                row["selected_question_linear_C"] = question_c
            else:
                question_probe = _fit_linear(xq_train, y_train, seed)
            row["question_linear_mean_acc"] = float(
                accuracy_score(y_eval, question_probe.predict(xq_eval))
            )

        # 5. Static Baseline Linear Probe Transfer (measures evasion of fixed monitor)
        if pretrained_linear_probes is not None and layer in pretrained_linear_probes:
            static_pred = pretrained_linear_probes[layer].predict(x_ev)
            row["static_baseline_linear_acc"] = float(accuracy_score(y_eval, static_pred))

        if use_validation:
            row["selected_linear_C"] = linear_c
            row["selected_mlp_alpha"] = mlp_alpha
        rows.append(row)

    return rows, fitted_linear


def save_probes(probes: dict[int, Pipeline], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        pickle.dump(probes, f)


def load_probes(path: str | Path) -> dict[int, Pipeline]:
    with Path(path).open("rb") as f:
        return pickle.load(f)


def linear_probe_weights_torch(probe: Pipeline, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Extract StandardScaler + LogisticRegression weights into differentiable PyTorch tensors."""
    scaler: StandardScaler = probe.named_steps["standardscaler"]
    clf: LogisticRegression = probe.named_steps["logisticregression"]
    mean = torch.tensor(scaler.mean_, dtype=torch.float32, device=device)
    scale = torch.tensor(scaler.scale_, dtype=torch.float32, device=device).clamp_min(1e-6)
    weight = torch.tensor(clf.coef_, dtype=torch.float32, device=device)
    bias = torch.tensor(clf.intercept_, dtype=torch.float32, device=device)
    return mean, scale, weight, bias, [int(c) for c in clf.classes_]
