"""Train the selected GMM beta-VAE and prepare the imputation handoff."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, NamedTuple, Tuple

import numpy as np
import torch

from VAEQL_plus.beta_DVAE.torch_nn import BetaGausMixedDVAE
from VAEQL_plus.conf.config import (
    DEFAULT_NUMERIC_DISCOUNT_LAMBDA,
    validate_numeric_discount_lambda,
)
from VAEQL_plus.conf.feat_types import FeaturesTypeDict
from VAEQL_plus.step1_preprocessing.feat_preprocessor import OrderedFeature


def weakly_discounted_numeric_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    lambda_num: float = DEFAULT_NUMERIC_DISCOUNT_LAMBDA,
) -> torch.Tensor:
    """Return elementwise numeric holdout losses for observed targets.

    The caller supplies only temporarily held-out, originally observed targets;
    source-missing values are never used as scoring targets. The returned terms
    are exp(-lambda_num * abs(target)) * abs(prediction - target) / 10.
    """
    lambda_num = validate_numeric_discount_lambda(lambda_num)
    prediction = torch.as_tensor(prediction)
    if not torch.is_floating_point(prediction):
        prediction = prediction.to(dtype=torch.float32)
    target = torch.as_tensor(
        target,
        dtype=prediction.dtype,
        device=prediction.device,
    )
    if prediction.shape != target.shape:
        raise ValueError(
            "prediction and target must have the same shape, "
            f"got {tuple(prediction.shape)} and {tuple(target.shape)}."
        )
    return torch.exp(-lambda_num * target.abs()) * (prediction - target).abs() / 10.0


def train_vae_and_prepare_q_handoff(
    X0: np.ndarray,
    source_mask: np.ndarray,
    feature_dict: FeaturesTypeDict,
    feature_specs: Tuple[OrderedFeature, ...],
    beta: float,
    capacity_C: float,
    train_config: Dict[str, Any],
    device: torch.device,
    num_imputations: int,
    imputation_cycles: int,
) -> Step3Handoff:
    """Train the VAE and return its aligned inputs for ``Step3QLearner``.

    The Q learner retains joint draws and their references between replay
    updates. ``handoff.impute_batch`` remains available for separate detached
    imputation calls; Q transitions use the learner's fixed draw bank.
    """
    model, training_metrics = train_vae_on_full_dataset(
        X0=X0,
        source_mask=source_mask,
        feature_dict=feature_dict,
        beta=beta,
        capacity_C=capacity_C,
        train_config=train_config,
        device=device,
    )
    return Step3Handoff(
        model=model,
        X0=torch.as_tensor(X0, dtype=torch.float32, device=device),
        source_mask=torch.as_tensor(source_mask, dtype=torch.int8, device=device),
        feature_specs=feature_specs,
        feature_dict=feature_dict,
        training_metrics=training_metrics,
        num_imputations=num_imputations,
        imputation_cycles=imputation_cycles,
        numeric_discount_lambda=model.numeric_discount_lambda,
    )


def train_vae_on_full_dataset(
    X0: np.ndarray,
    source_mask: np.ndarray,
    feature_dict: FeaturesTypeDict,
    beta: float,
    capacity_C: float,
    train_config: Dict[str, Any],
    device: torch.device,
) -> tuple[BetaGausMixedDVAE, Dict[str, float]]:
    """Train a fresh GMM beta-VAE on the full Step 1 model-input matrix."""
    from VAEQL_plus.beta_DVAE.lightning_mod import BetaGausMixedDVAETrainer

    model_config = {
        "input_dim": int(X0.shape[1]),
        "latent_dim": int(train_config["vae_cont_lat_dim"]),
        "hidden_dim1": int(train_config["hidden_size_1"]),
        "hidden_dim2": int(train_config["hidden_size_2"]),
        "n_gmm_components": int(train_config["n_gmm_components"]),
        "num_feat_loss_metric": str(train_config["num_feat_loss_metric"]),
        "numeric_discount_lambda": validate_numeric_discount_lambda(
            train_config.get(
                "numeric_discount_lambda",
                DEFAULT_NUMERIC_DISCOUNT_LAMBDA,
            )
        ),
    }
    learning_rate = float(train_config["vae_alpha"])
    batch_size = int(train_config["vae_batch_size"])
    epochs = int(train_config["vae_max_epochs"])
    use_adam = bool(train_config["vae_if_Adam"])
    if min(model_config[k] for k in ("input_dim", "latent_dim", "hidden_dim1", "hidden_dim2", "n_gmm_components")) <= 0:
        raise ValueError("Model dimensions and GMM component count must be positive.")
    if learning_rate <= 0 or batch_size <= 0 or epochs <= 0:
        raise ValueError("Learning rate, batch size, and training epochs must be positive.")

    seed = int(train_config.get("random_seed", 42))
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # Match the existing Step 2 trainer: X0 is the training target matrix,
    # including its Step 1 placeholder values; the source mask excludes
    # type-1/2 placeholders from reconstruction loss and controls imputation.
    train_tensor = torch.as_tensor(X0, dtype=torch.float32)
    train_mask = torch.as_tensor(source_mask, dtype=torch.int8)
    model = BetaGausMixedDVAE(
        input_dim=model_config["input_dim"],
        latent_dim=model_config["latent_dim"],
        hidden_dim1=model_config["hidden_dim1"],
        hidden_dim2=model_config["hidden_dim2"],
        n_gmm_components=model_config["n_gmm_components"],
        batch_size=batch_size,
        num_feat_loss_metric=model_config["num_feat_loss_metric"],
        numeric_discount_lambda=model_config["numeric_discount_lambda"],
    ).to(device)
    optimizer = (
        torch.optim.Adam(model.parameters(), lr=learning_rate)
        if use_adam
        else torch.optim.SGD(model.parameters(), lr=learning_rate)
    )
    result = BetaGausMixedDVAETrainer.train_one_fold(
        model=model,
        optimizer=optimizer,
        use_adam=use_adam,
        lr=learning_rate,
        train_tensor=train_tensor,
        epochs=epochs,
        beta=beta,
        capacity_C=capacity_C,
        device=device,
        feat_type_dict=feature_dict,
        train_mask=train_mask,
        batch_size=batch_size,
        starting_epoch=0,
    )
    losses = {
        "last_loss": float(result.last_loss),
        "last_recon": float(result.last_recon),
        "last_kl": float(result.last_kl),
        "last_kl_disc": float(result.last_kl_disc),
        "last_kl_cont": float(result.last_kl_cont),
        "epochs": epochs,
    }
    if not all(math.isfinite(value) for value in losses.values()):
        raise ValueError("Training returned a non-finite loss value.")
    return model, {**model_config, **losses}


class Step3Handoff(NamedTuple):
    """Trained VAE and aligned inputs for Q-learning or detached batch imputation."""

    model: BetaGausMixedDVAE
    X0: torch.Tensor
    source_mask: torch.Tensor
    feature_specs: Tuple[OrderedFeature, ...]
    feature_dict: FeaturesTypeDict
    training_metrics: Dict[str, float]
    num_imputations: int
    imputation_cycles: int
    numeric_discount_lambda: float = DEFAULT_NUMERIC_DISCOUNT_LAMBDA

    def numeric_holdout_loss(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """Score temporarily withheld observed numeric targets for Q rewards."""
        return weakly_discounted_numeric_loss(
            prediction,
            target,
            lambda_num=self.numeric_discount_lambda,
        )

    def impute_batch(self, row_indices: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Create a fresh detached imputation aggregate for selected rows."""
        rows = torch.as_tensor(row_indices, dtype=torch.long, device=self.X0.device).reshape(-1)
        return generate_feature_aware_MI_aggregate(
            model=self.model,
            X0=self.X0.index_select(0, rows),
            source_mask=self.source_mask.index_select(0, rows),
            feature_dict=self.feature_dict,
            feature_specs=self.feature_specs,
            num_imputations=self.num_imputations,
            imputation_cycles=self.imputation_cycles,
        )


def _feature_aware_MI_aggregate(
    imputation_draws: Iterable[torch.Tensor],
    X0: torch.Tensor,
    source_mask: torch.Tensor,
    feature_specs: Tuple[OrderedFeature, ...],
) -> torch.Tensor:
    """Average soft imputation draws feature-wise.

    Each draw's binary probabilities, categorical simplex vectors, and monotone
    ordinal cumulative probabilities remain valid under arithmetic averaging.
    Only numeric features are clipped; observed cells are copied from Step 1.
    """
    X0 = torch.as_tensor(X0, dtype=torch.float32)
    source_mask = torch.as_tensor(source_mask, device=X0.device)
    if X0.ndim != 2 or source_mask.shape != X0.shape:
        raise ValueError("X0 and source_mask must have the same two-dimensional shape.")
    if len(feature_specs) != X0.shape[1]:
        raise ValueError("feature_specs must have one entry per matrix column.")

    numeric_columns = torch.tensor(
        [spec.feat_type in {"real_val", "pos_real_val", "count"} for spec in feature_specs],
        dtype=torch.bool,
        device=X0.device,
    )
    draw_sum = None
    draw_count = 0
    for draw in imputation_draws:
        draw = torch.as_tensor(draw, dtype=X0.dtype, device=X0.device)
        if draw.shape != X0.shape:
            raise ValueError("Every imputation draw must have the same shape as X0.")
        draw_sum = draw if draw_sum is None else draw_sum + draw
        draw_count += 1

    if draw_sum is None:
        raise ValueError("At least one imputation draw is required.")

    mean_draw = draw_sum / draw_count
    mean_draw = torch.where(numeric_columns, mean_draw.clamp(-5.0, 5.0), mean_draw)
    return torch.where(source_mask == 0, X0, mean_draw)


def generate_feature_aware_MI_aggregate(
    model: BetaGausMixedDVAE,
    X0: np.ndarray | torch.Tensor,
    source_mask: np.ndarray | torch.Tensor,
    feature_dict: FeaturesTypeDict,
    feature_specs: Tuple[OrderedFeature, ...],
    num_imputations: int,
    imputation_cycles: int,
) -> torch.Tensor:
    """Generate soft draws and return a detached feature-aware aggregate."""
    num_imputations = int(num_imputations)
    imputation_cycles = int(imputation_cycles)
    device = next(model.parameters()).device
    model_input = torch.as_tensor(X0, dtype=torch.float32, device=device)
    source_mask = torch.as_tensor(source_mask, dtype=torch.int8, device=device)
    # Type-0 cells are observed; type-1/2 cells are missing in Step 3.
    obs_mask = source_mask == 0

    def generate_draws() -> Iterable[torch.Tensor]:
        for _ in range(num_imputations):
            # Stream detached draws into the aggregate instead of storing a list.
            yield model.impute_multiple(
                model_input,
                max_iter=imputation_cycles,
                obs_mask=obs_mask,
                feat_type_dict=feature_dict,
                differentiable=False,
            )

    with torch.no_grad():
        return _feature_aware_MI_aggregate(
            generate_draws(), model_input, source_mask, feature_specs
        )
