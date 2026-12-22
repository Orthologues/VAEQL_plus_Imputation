"""Command-line entry point for Step 2 beta/C cross-validation.

Call tree::

    main()
    ├── parse_args()
    ├── build_cv_matrices()  [read the Step 1 bundle]
    ├── load_and_patch_cv_config()
    ├── iterative_halving_search() or linear_beta_search()
    └── write the tuning summary
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from ..conf.config import (
    CV_BETA_C_TUNING_PARAMS,
    DEFAULT_CONVERGENCE_TOLERANCE,
    DisentangledBetaVaeTuningConfig,
    _validate_beta_range,
    _validate_convergence_tolerance,
    _validate_granularity,
    _validate_k_folds,
    _validate_search_ranges,
)


def load_and_patch_cv_config(
    cv_config_path: Path,
    results_path: Path,
    search_mode_override: str | None = None,
) -> dict[str, Any]:
    """Load CV settings and apply the defaults and command-line overrides."""
    from ..beta_DVAE.lightning_mod import BetaGausMixedDVAETrainer

    with open(cv_config_path, "r", encoding="utf-8") as f:
        config: dict[str, Any] = json.load(f)
    train_val_defaults = DisentangledBetaVaeTuningConfig.default_train_val_params()
    config = {
        "n_gmm_components": train_val_defaults["n_gmm_components"],
        "vae_cont_lat_dim": train_val_defaults["vae_cont_lat_dim"],
        "hidden_size_1": train_val_defaults["hidden_size_1"],
        "hidden_size_2": train_val_defaults["hidden_size_2"],
        "num_feat_loss_metric": train_val_defaults["num_feat_loss_metric"],
        "numeric_discount_lambda": train_val_defaults["numeric_discount_lambda"],
        **config,
    }
    config["results_path"] = str(results_path)
    search_mode = search_mode_override or config.get("search_mode", "beta_c_halving")
    if isinstance(search_mode, str):
        search_mode = search_mode.strip().lower()
    if not isinstance(search_mode, str) or search_mode not in {
        "beta_c_halving",
        "beta_only_linear",
    }:
        raise ValueError(
            "search_mode must be 'beta_c_halving' or 'beta_only_linear'."
        )
    config["search_mode"] = search_mode

    required = [
        "beta_range",
        "learning_rate",
        "batch_size",
        "recycles",
        "k_folds",
    ]
    if search_mode == "beta_c_halving":
        required.append("C_range")
    missing = [key for key in required if key not in config]
    if missing:
        raise KeyError(f"cv config missing required keys: {missing!r}")
    budgets = config.get(
        "halving_epoch_budgets",
        CV_BETA_C_TUNING_PARAMS["halving_epoch_budgets"],
    )
    # Default [30, 300, 30]: first evaluation, maximum epochs, and evaluation interval.
    # Change these values in `VAEQL_plus/conf/CV_beta_C_tuning_params.json`.
    if not isinstance(budgets, (list, tuple)) or len(budgets) != 3:
        raise ValueError(
            "`halving_epoch_budgets` must contain `[first_eval_epochs, max_epochs, eval_interval]`."
        )
    config["halving_epoch_budgets"] = tuple(budgets)
    config["beta_range"] = _validate_beta_range(config["beta_range"])
    if search_mode == "beta_c_halving":
        _, config["C_range"] = _validate_search_ranges(
            config["beta_range"], config["C_range"]
        )
        config["granularity"] = _validate_granularity(
            config.get("granularity", CV_BETA_C_TUNING_PARAMS["granularity"])
        )
    else:
        # perform `beta_linear` search mode
        raw_fixed_C = config.get("fixed_C", 0.0)
        if isinstance(raw_fixed_C, bool):
            raise ValueError("fixed_C must be a finite value >= 0.")
        try:
            fixed_C = float(raw_fixed_C)
        except (TypeError, ValueError) as exc:
            raise ValueError("`fixed_C` must be a finite value >= 0.") from exc
        if not math.isfinite(fixed_C) or fixed_C < 0:
            raise ValueError("`fixed_C` must be a finite value >= 0.")
        config["fixed_C"] = fixed_C
        raw_linear_points = config.get("beta_linear_points", 101)
        try:
            numeric_linear_points = float(raw_linear_points)
        except (TypeError, ValueError) as exc:
            raise ValueError("`beta_linear_points` must be an odd integer >= 5.") from exc
        if (
            isinstance(raw_linear_points, bool)
            or not math.isfinite(numeric_linear_points)
            or not numeric_linear_points.is_integer()
            or numeric_linear_points < 5
            or int(numeric_linear_points) % 2 == 0
        ):
            raise ValueError("`beta_linear_points` must be an odd integer >= 5.")
        config["beta_linear_points"] = int(numeric_linear_points)
    imputation_count_key = next(
        (key for key in ("num_imputations", "N", "m") if key in config),
        None
    )
    if imputation_count_key is None:
        raise KeyError(
            "cv config must define imputation draws using `num_imputations`, `N`, or `m`."
        )
    config["num_imputations"] = int(config[imputation_count_key])
    # Defaults to BetaGausMixedDVAETrainer.DEFAULT_CAND_METRIC_WEIGHTS; the
    # `halving_metric_weights` CV setting at `VAEQL_plus/conf/CV_beta_C_tuning_params.json` overrides them when provided.
    BetaGausMixedDVAETrainer._resolve_metric_weights(config)
    config["recycles"] = int(config["recycles"])
    config["convergence_tolerance"] = _validate_convergence_tolerance(
        config.get("convergence_tolerance", DEFAULT_CONVERGENCE_TOLERANCE)
    )
    if not 5 <= int(config["num_imputations"]) <= 20:
        raise ValueError("N, the number of imputation draws, must be between 5 and 20.")
    if not 5 <= config["recycles"] <= 20:
        raise ValueError("recycles, the number of imputation cycles, must be between 5 and 20.")
    config["k_folds"] = _validate_k_folds(config["k_folds"])
    return config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step2 beta/C cross-validation tuner")
    parser.add_argument(
        "--preprocessed_dir",
        type=Path,
        required=True,
        help="Step 1 output bundle containing X0, ordered feature specs, mask, and schema",
    )
    parser.add_argument(
        "--cv_config",
        type=Path,
        default=DisentangledBetaVaeTuningConfig.default_cv_beta_C_tuning_config_path(),
    )
    parser.add_argument(
        "--search-mode",
        choices=("beta_c_halving", "beta_only_linear"),
        default=None,
        help="Use beta-C halving or a linear beta grid at fixed C (default C=0).",
    )
    step_dir = Path(__file__).resolve().parent
    parser.add_argument("--results_path", type=Path, default=step_dir / "beta_C_halving.csv")
    parser.add_argument("--summary_json", type=Path, default=step_dir / "best_beta_C_summary.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from .fine_tuner import build_cv_matrices, iterative_halving_search, linear_beta_search

    args.results_path.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)

    X_ref, X_in, source_mask, feature_specs, feat_type_dict = build_cv_matrices(
        preprocessed_dir=args.preprocessed_dir,
    )
    config = load_and_patch_cv_config(
        cv_config_path=args.cv_config,
        results_path=args.results_path,
        search_mode_override=args.search_mode,
    )
    effective_cv_config = {
        key: value
        for key, value in config.items()
        if key not in {"features_type_dict", "ordered_feature_specs"}
    }
    config["features_type_dict"] = feat_type_dict
    config["ordered_feature_specs"] = feature_specs

    search_function = (
        linear_beta_search
        if config["search_mode"] == "beta_only_linear"
        else iterative_halving_search
    )
    best_candidate = search_function(
        config=config,
        data_full=X_ref,
        data_missing_nan=X_in,
        data_X_mask=source_mask,
        feature_specs=feature_specs,
    )
    ## MARK
    summary = {
        "search_mode": str(config["search_mode"]),
        "effective_cv_config": effective_cv_config,
        "best_beta": float(best_candidate["beta"]),
        "best_C": float(best_candidate["C"]),
        "best_score": float(best_candidate["score"]),
        "halving_metric": str(best_candidate["metric"]),
        "halving_metric_weights": best_candidate["metric_weights"],
        "num_imputations": int(config["num_imputations"]),
        "beta_linear_points": (
            int(config["beta_linear_points"])
            if config["search_mode"] == "beta_only_linear"
            else None
        ),
        "results_path": str(args.results_path),
        "validation_amputation_counts": {
            "mean_type3_cells_per_fold": best_candidate["mean_type3_cells_per_fold"],
            "mean_type4_cells_per_fold": best_candidate["mean_type4_cells_per_fold"],
        },
        "mask_counts": {
            "observed_0": int((source_mask == 0).sum()),
            "source_missing_1": int((source_mask == 1).sum()),
            "previously_amputed_2": int((source_mask == 2).sum()),
        },
    }
    with open(args.summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
