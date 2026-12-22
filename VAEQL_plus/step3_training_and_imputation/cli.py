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
import shutil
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
    # `batch` is a reasonable configured default for the main run;
    # use `--ql-mode cellwise` for the comparison/overriding
    parser.add_argument("--ql-mode", choices=("batch", "cellwise"), default=None)
    return parser.parse_args()


def main() -> None:
    from .q_learning import Step3QLearner

    args = parse_args()
    step0_metadata_path = args.preprocessed_dir / "metadata.json"
    if not step0_metadata_path.is_file():
        raise FileNotFoundError(
            f"Step 3 requires the Step 0 profile manifest at {step0_metadata_path}."
        )
    _read_json(step0_metadata_path)

    requested_output_dir = args.output_dir
    output_names = (
        "final_model/model.pt",
        "run_config/config.json",
        "run_config/step0_metadata.json",
        "imputations/source_missingness_mask.npy",
        "imputations/completed.npy",
        "imputations/initial_vae_completion.npy",
        "imputations/imputation_draws.pt",
        "q_tables/q_table.pt",
        "evaluation/q_learning_summary.json",
    )
    output_dir = requested_output_dir
    if any((output_dir / name).exists() for name in output_names):
        run_index = 1
        while True:
            output_dir = requested_output_dir / f"run_{run_index:03d}"
            if not any((output_dir / name).exists() for name in output_names):
                break
            run_index += 1
        print(f"Step 3 output directory already exists; writing this run to {output_dir}.")

    model_path = output_dir / "final_model" / "model.pt"
    config_path = output_dir / "run_config" / "config.json"
    imputations_dir = output_dir / "imputations"
    source_mask_path = imputations_dir / "source_missingness_mask.npy"
    post_ql_output_path = imputations_dir / "completed.npy"
    pre_ql_output_path = imputations_dir / "initial_vae_completion.npy"
    draws_path = imputations_dir / "imputation_draws.pt"
    q_table_path = output_dir / "q_tables" / "q_table.pt"
    metrics_path = output_dir / "evaluation" / "q_learning_summary.json"

    inputs = load_step3_inputs(args.preprocessed_dir)
    step1_log_path = args.preprocessed_dir / "step1_log.json"
    step1_preprocessing_log = (
        _read_json(step1_log_path) if step1_log_path.is_file() else None
    )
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
    step0_metadata_output = config_path.parent / "step0_metadata.json"
    shutil.copyfile(step0_metadata_path, step0_metadata_output)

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
    np.save(post_ql_output_path, result.completed.cpu().numpy(), allow_pickle=False)
    np.save(pre_ql_output_path, result.initial_completion.cpu().numpy(), allow_pickle=False)
    torch.save(result.imputation_draw_bank.draws, draws_path)
    torch.save({
        "mode": q_config["ql_mode"], "missing_cells": result.q_table.missing_cells,
        "values": result.q_table.values,
        "state_fields": ["sweep", "group_cursor", "row_bins_100", "observed_indicator"],
        "actions": [-1, 1],
    }, q_table_path)
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump({"stop_reason": result.stop_reason, "episodes": result.history,
                   "vae_replay": result.replay_metrics}, file, indent=2, allow_nan=False)

    run_config = {
        "selected_beta": beta,
        "selected_C": capacity_C,
        "selected_cv_score": beta_summary.get("best_score"),
        "step0_profile_metadata_path": str(step0_metadata_output.relative_to(output_dir)),
        "step1_preprocessing_log": step1_preprocessing_log,
        "step2_cv_config": cv_config,
        "step2_summary": beta_summary,
        "training": train_config,
        "training_metrics_last_batch": training_metrics,
        "imputation": {
            "num_imputations": int(cv_config["num_imputations"]),
            "cycles_per_draw": int(cv_config["recycles"]),
            "source_mask_semantics": "0 observed, 1 source-missing, 2 previously amputed",
            "aggregation": {
                "real_val": "mean across draws, clipped to [-5, 5] in z-score",
                "pos_real_val": "mean across draws, clipped to [-5, 5] in z-score",
                "count": "mean across draws in log1p-z-score space, clipped to [-5, 5]",
                "binary": "mean sigmoid probability across draws",
                "ordinal": "mean monotone cumulative probabilities across draws",
                "categorical": "mean Gumbel-Softmax probability vector across draws",
                "observed_cells": "preserved from the Step 1 input matrix",
            },
        },
        "q_learning": {
            **q_config,
            "numeric_target_discount": {
                "lambda": handoff.numeric_discount_lambda,
                "purpose": (
                    "temper the relative contribution of large-magnitude numeric "
                    "targets while retaining their reconstruction errors in the loss"
                ),
                "meaning": (
                    "Numeric errors are weighted by exp(-lambda * abs(observed target)) "
                    "in VAE training and Q-action scoring; this is distinct from `ql_gamma`"
                ),
            },
            "observed_reconstruction_cost": {
                "purpose": (
                    "Score each Q-updated completion by how well the VAE reconstructs "
                    "source-observed features, guiding Q toward completions consistent "
                    "with those observations"
                ),
                "meaning": (
                    f"For each row, average the reconstruction losses over fully "
                    f"observed feature groups. Numeric groups use "
                    f"{handoff.model.num_feat_loss_metric} with the target weight above; "
                    "binary and ordinal groups use binary cross-entropy; categorical "
                    "groups use cross-entropy. `ql_observed_reward_weight` scales this cost."
                ),
            },
            "imputation_draw_support": {
                "purpose": (
                    "Discourage Q-updated originally missing cells from moving "
                    "outside the empirical range of the current VAE's imputation draws"
                ),
                "meaning": (
                    f"The cellwise min-max range is computed from {handoff.num_imputations} "
                    "draws. Outside it, the penalty is z^2/(1+z^2), where z is the "
                    "distance beyond the range divided by the draw standard deviation "
                    "(floored at 1e-6). `ql_support_reward_weight` scales the penalty; "
                    f"the references refresh after VAE replay every "
                    f"{q_config['ql_vae_replay_interval']} episodes."
                ),
            },
            "stop_reason": result.stop_reason,
        },
        "feature_columns": [spec.name for spec in inputs.feature_specs],
        "ordered_feature_specs": [spec._asdict() for spec in inputs.feature_specs],
        "feature_dict": _json_feature_dict(inputs.feature_dict),
        "source_mask_counts": {
            str(mask_type): int(np.count_nonzero(inputs.source_mask == mask_type))
            for mask_type in (0, 1, 2)
        },
        "output_paths": {
            "imputation_dir": str(imputations_dir.relative_to(output_dir)),
            "completed_matrix": str(post_ql_output_path.relative_to(output_dir)),
            "initial_vae_completion": str(pre_ql_output_path.relative_to(output_dir)),
            "imputation_draws": str(draws_path.relative_to(output_dir)),
        },
        "device": str(device),
    }
    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(run_config, file, indent=2, allow_nan=False)

    print(json.dumps({
        "model_checkpoint": str(model_path),
        "source_missingness_mask": str(source_mask_path),
        "completed_matrix": str(post_ql_output_path),
        "q_table": str(q_table_path),
        "evaluation_summary": str(metrics_path),
        "mean_target_cells_per_row": float(
            np.mean(np.count_nonzero(inputs.source_mask != 0, axis=1))
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
