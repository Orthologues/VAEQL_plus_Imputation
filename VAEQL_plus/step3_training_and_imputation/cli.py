"""Command-line entry point for Step 3 VAE training and Q-learning.

Call tree::

    main()
    ├── parse_args()
    ├── load_step3_inputs() → build_cv_matrices()
    ├── load_selected_beta_C() → _read_json()
    ├── _read_json()  [training and CV settings]
    ├── validate_step3_q_config()
    ├── _resolve_device()
    ├── train_vae_and_prepare_q_handoff() → train_vae_on_full_dataset()
    ├── Step3QLearner(...).run()
    └── write model, imputation, and Q-learning artifacts
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch

from ..conf.config import (
    CV_BETA_C_TUNING_PARAMS_PATH,
    DIS_BETAVAE_TRAIN_VAL_PARAMS_PATH,
    validate_step3_q_config,
)
from ..conf.feat_types import FeaturesTypeDict
from ..step1_preprocessing.feat_preprocessor import OrderedFeature
from .vae_training import train_vae_and_prepare_q_handoff


class Step3Inputs(NamedTuple):
    """Step 1 matrices and metadata in the feature order expected by the model."""

    X0: np.ndarray
    source_mask: np.ndarray
    feature_specs: tuple[OrderedFeature, ...]
    feature_dict: FeaturesTypeDict


def _read_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object at {path}.")
    return value


def load_step3_inputs(preprocessed_dir: Path) -> Step3Inputs:
    """Reuse Step 2's validated Step 1-bundle loader to preserve column alignment."""
    from VAEQL_plus.step2_beta_C_tuning.fine_tuner import build_cv_matrices

    _, X0, source_mask, feature_specs, feature_dict = build_cv_matrices(
        preprocessed_dir=preprocessed_dir,
    )
    return Step3Inputs(X0, source_mask, feature_specs, feature_dict)


def load_selected_beta_C(beta_summary_path: Path) -> tuple[float, float, dict[str, Any]]:
    """Read the selected beta/C pair from Step 2's summary file."""
    summary = _read_json(beta_summary_path)
    try:
        beta = float(summary["best_beta"])
        capacity_C = float(summary["best_C"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Step 2 summary must contain numeric `best_beta` and `best_C` values."
        ) from exc
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError(f"Selected beta must be finite and > 0, got {beta!r}.")
    if not math.isfinite(capacity_C) or capacity_C < 0:
        raise ValueError(f"Selected C must be finite and >= 0, got {capacity_C!r}.")
    return beta, capacity_C, summary


def _resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but it is unavailable in this runtime.")
    return device


def _json_feature_dict(feature_dict: FeaturesTypeDict) -> dict[str, Any]:
    """Convert set-valued feature metadata to JSON-safe lists."""
    result: dict[str, Any] = {}
    for key, value in feature_dict.items():
        if isinstance(value, set):
            result[key] = sorted(value)
        elif isinstance(value, dict):
            result[key] = {
                name: sorted(items) if isinstance(items, set) else items
                for name, items in value.items()
            }
        else:
            result[key] = value
    return result


#CHECKPOINT
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the selected GMM beta-VAE, then run fixed-mask Q-learning."
    )
    parser.add_argument("--preprocessed-dir", type=Path, required=True)
    parser.add_argument("--beta-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--training-config", type=Path, default=DIS_BETAVAE_TRAIN_VAL_PARAMS_PATH)
    parser.add_argument("--cv-config", type=Path, default=CV_BETA_C_TUNING_PARAMS_PATH)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--ql-mode", choices=("batch", "cellwise"), default=None)
    return parser.parse_args()


def main() -> None:
    from .q_learning import Step3QLearner

    args = parse_args()
    output_dir = args.output_dir
    model_path = output_dir / "final_model" / "model.pt"
    config_path = output_dir / "run_config" / "config.json"
    imputations_dir = output_dir / "imputations"
    source_mask_path = imputations_dir / "source_missingness_mask.npy"
    completed_path = imputations_dir / "completed.npy"
    initial_path = imputations_dir / "initial_vae_completion.npy"
    draws_path = imputations_dir / "imputation_draws.pt"
    q_table_path = output_dir / "q_tables" / "q_table.pt"
    buffer_path = output_dir / "q_tables" / "vae_snapshot_buffer.pt"
    metrics_path = output_dir / "evaluation" / "q_learning_summary.json"
    outputs = (model_path, config_path, source_mask_path, completed_path, initial_path,
               draws_path, q_table_path, buffer_path, metrics_path)
    existing = [path for path in outputs if path.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite Step 3 artifacts: " + ", ".join(map(str, existing)))

    inputs = load_step3_inputs(args.preprocessed_dir)
    beta, capacity_C, beta_summary = load_selected_beta_C(args.beta_summary)
    train_config = _read_json(args.training_config)
    if args.ql_mode is not None:
        train_config["ql_mode"] = args.ql_mode
    q_config = validate_step3_q_config(train_config)
    train_config.update(q_config)
    cv_config = _read_json(args.cv_config)
    device = _resolve_device(args.device)
    handoff = train_vae_and_prepare_q_handoff(
        X0=inputs.X0,
        source_mask=inputs.source_mask,
        feature_dict=inputs.feature_dict,
        feature_specs=inputs.feature_specs,
        beta=beta,
        capacity_C=capacity_C,
        train_config=train_config,
        device=device,
        num_imputations=int(cv_config["num_imputations"]),
        imputation_cycles=int(cv_config["recycles"]),
    )
    model = handoff.model
    training_metrics = handoff.training_metrics
    result = Step3QLearner(handoff, beta, capacity_C, train_config).run()

    for directory in (model_path.parent, config_path.parent, imputations_dir,
                      q_table_path.parent, metrics_path.parent):
        directory.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "selected_beta": beta,
        "selected_C": capacity_C,
        "model_config": {key: training_metrics[key] for key in (
            "input_dim", "latent_dim", "hidden_dim1", "hidden_dim2",
            "n_gmm_components", "num_feat_loss_metric", "numeric_discount_lambda",
        )},
        "gumbel_softmax_tau": model.gumbel_softmax_tau,
    }
    torch.save(checkpoint, model_path)

    np.save(source_mask_path, handoff.source_mask.detach().cpu().numpy(), allow_pickle=False)
    np.save(completed_path, result.completed.cpu().numpy(), allow_pickle=False)
    np.save(initial_path, result.initial_completion.cpu().numpy(), allow_pickle=False)
    torch.save(result.draw_bank.draws, draws_path)
    torch.save({
        "mode": q_config["ql_mode"], "missing_cells": result.q_table.missing_cells,
        "values": result.q_table.values,
        "state_fields": ["sweep", "group_cursor", "row_bins_100", "observed_indicator"],
        "actions": [-1, 1],
    }, q_table_path)
    snapshot_buffer = result.snapshot_buffer
    row_values = snapshot_buffer.row_values
    if row_values is None:
        row_values = torch.empty((0, handoff.X0.shape[1]), dtype=handoff.X0.dtype)
    torch.save({
        "row_values": row_values[:snapshot_buffer.size].clone(),
        "row_indices": torch.from_numpy(
            snapshot_buffer.row_indices[:snapshot_buffer.size].copy()
        ),
        "capacity": snapshot_buffer.capacity,
        "seen": snapshot_buffer.seen,
    }, buffer_path)
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump({"stop_reason": result.stop_reason, "episodes": result.history,
                   "vae_replay": result.replay_metrics}, file, indent=2, allow_nan=False)

    run_config = {
        "selected_beta": beta,
        "selected_C": capacity_C,
        "selected_cv_score": beta_summary.get("best_score"),
        "training": train_config,
        "training_metrics_last_batch": training_metrics,
        "imputation": {
            "num_imputations": int(cv_config["num_imputations"]),
            "cycles_per_draw": int(cv_config["recycles"]),
            "source_mask_semantics": "0 observed, 1 source-missing, 2 previously amputed",
            "aggregation": {
                "real_val": "mean across draws, clipped to [-5, 5]",
                "pos_real_val": "mean across draws, clipped to [-5, 5]",
                "count": "mean across draws in log1p-z-score space, clipped to [-5, 5]",
                "binary": "mean sigmoid probability across draws; kept soft",
                "ordinal": "mean monotone cumulative probabilities across draws; kept soft",
                "categorical": "mean Gumbel-Softmax probability vector across draws; kept soft",
                "observed_cells": "preserved from the Step 1 input matrix",
            },
        },
        "q_learning": {
            **q_config,
            "numeric_discount_lambda": handoff.numeric_discount_lambda,
            "numeric_reward_scaling": "native VAE loss; no extra /10",
            "draw_references": "fixed per VAE cycle; refreshed only after replay",
            "stop_reason": result.stop_reason,
        },
        "feature_columns": [spec.name for spec in inputs.feature_specs],
        "ordered_feature_specs": [spec._asdict() for spec in inputs.feature_specs],
        "feature_dict": _json_feature_dict(inputs.feature_dict),
        "source_mask_counts": {
            str(mask_type): int(np.count_nonzero(inputs.source_mask == mask_type))
            for mask_type in (0, 1, 2)
        },
        "device": str(device),
    }
    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(run_config, file, indent=2, allow_nan=False)

    print(json.dumps({
        "model_checkpoint": str(model_path),
        "source_missingness_mask": str(source_mask_path),
        "completed_matrix": str(completed_path),
        "q_table": str(q_table_path),
        "evaluation_summary": str(metrics_path),
        "mean_target_cells_per_row": float(
            np.mean(np.count_nonzero(inputs.source_mask != 0, axis=1))
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
