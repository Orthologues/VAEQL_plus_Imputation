#########################################################
# Author： Jiawei Zhao
# Email1: jiz@sdu.dk
# Email2: jwz.student.bmc.lu@gmail.com
# Date: 2026-02-19
# Description: This file is used to define the configuration classes for the VAEQL imputation pipeline.
#########################################################

# general imports
import importlib
import json
import math
import re
from pathlib import Path
from typing import TypedDict, Tuple, Any

# local imports
from .feat_types import FeaturesTypeDict

DIS_BETAVAE_TRAIN_VAL_PARAMS_PATH = Path(__file__).with_name(
    "DisBetaVAE_train_val_params.json"
)
with open(DIS_BETAVAE_TRAIN_VAL_PARAMS_PATH, "r", encoding="utf-8") as _f:
    DIS_BETAVAE_TRAIN_VAL_PARAMS: dict[str, Any] = json.load(_f)

CV_BETA_C_TUNING_PARAMS_PATH = Path(__file__).with_name(
    "CV_beta_C_tuning_params.json"
)
with open(CV_BETA_C_TUNING_PARAMS_PATH, "r", encoding="utf-8") as _f:
    CV_BETA_C_TUNING_PARAMS: dict[str, Any] = json.load(_f)

MIN_CONVERGENCE_TOLERANCE = 1e-4
DEFAULT_CONVERGENCE_TOLERANCE = float(
    CV_BETA_C_TUNING_PARAMS["convergence_tolerance"]
)
DEFAULT_NUMERIC_DISCOUNT_LAMBDA = float(
    DIS_BETAVAE_TRAIN_VAL_PARAMS.get("numeric_discount_lambda", 0.5)
)


def validate_numeric_discount_lambda(value: Any) -> float:
    """Return a valid shared numeric-target discount rate."""
    try:
        discount_lambda = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "numeric_discount_lambda must satisfy 0 < value <= 0.5."
        ) from exc
    if not math.isfinite(discount_lambda) or not 0.0 < discount_lambda <= 0.5:
        raise ValueError(
            "numeric_discount_lambda must satisfy 0 < value <= 0.5; "
            f"got {value!r}."
        )
    return discount_lambda


def validate_step3_q_config(config: dict[str, Any]) -> dict[str, Any]:
    """Resolve Step 3 Q settings once, using the shared JSON defaults."""
    settings = {
        key: config.get(key, value)
        for key, value in DIS_BETAVAE_TRAIN_VAL_PARAMS.items()
        if key.startswith("ql_")
    }
    settings["replay_buffer_size"] = config.get(
        "replay_buffer_size", DIS_BETAVAE_TRAIN_VAL_PARAMS["replay_buffer_size"]
    )
    positive_counts = (
        "ql_max_episodes", "ql_max_time_steps", "ql_vae_replay_interval",
        "ql_vae_snapshot_interval", "ql_vae_replay_epochs",
        "ql_forward_batch_size", "replay_buffer_size",
    )
    for key in (*positive_counts, "ql_random_seed"):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < (0 if key == "ql_random_seed" else 1):
            raise ValueError(f"{key} must be an integer {'>= 0' if key == 'ql_random_seed' else '> 0'}.")
    if settings["ql_vae_snapshot_interval"] > settings["ql_max_time_steps"]:
        raise ValueError("ql_vae_snapshot_interval must be <= ql_max_time_steps.")
    for key in ("ql_alpha", "ql_gamma", "ql_epsilon_start", "ql_epsilon_end", "ql_epsilon_decay"):
        value = float(settings[key])
        if not math.isfinite(value) or not (0 <= value <= 1) or (key != "ql_epsilon_end" and value == 0):
            raise ValueError(f"{key} must be in {'[0, 1]' if key == 'ql_epsilon_end' else '(0, 1]' }.")
        settings[key] = value
    if settings["ql_epsilon_end"] > settings["ql_epsilon_start"]:
        raise ValueError("ql_epsilon_start must be >= ql_epsilon_end.")
    for key in (
        "ql_q_convergence_tolerance",
        "ql_observed_reward_weight", "ql_support_reward_weight", "ql_clinical_reward_weight",
    ):
        value = float(settings[key])
        if not math.isfinite(value) or value < 0 or (key == "ql_q_convergence_tolerance" and value == 0):
            raise ValueError(f"{key} must be finite and {'> 0' if key == 'ql_q_convergence_tolerance' else '>= 0'}.")
        settings[key] = value
    global_reward_weight = float(settings["ql_global_reward_weight"])
    if not math.isfinite(global_reward_weight) or not 0 <= global_reward_weight <= 1:
        raise ValueError("ql_global_reward_weight must be finite and in [0, 1].")
    settings["ql_global_reward_weight"] = global_reward_weight
    if settings["ql_mode"] not in {"batch", "cellwise"}:
        raise ValueError("ql_mode must be 'batch' or 'cellwise'.")
    if settings["ql_clinical_rules"] is not None and not isinstance(settings["ql_clinical_rules"], list):
        raise ValueError("ql_clinical_rules must be a list or None.")
    if settings["ql_clinical_reward_weight"] > 0 and not settings["ql_clinical_rules"]:
        raise ValueError("A positive clinical reward weight requires ql_clinical_rules.")
    return settings


def _validate_convergence_tolerance(value: Any) -> float:
    """Return a finite score-improvement tolerance no smaller than 1e-4."""
    try:
        tolerance = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"convergence_tolerance must be finite and >= {MIN_CONVERGENCE_TOLERANCE:g}."
        ) from exc
    if not math.isfinite(tolerance) or tolerance < MIN_CONVERGENCE_TOLERANCE:
        raise ValueError(
            f"convergence_tolerance must be finite and >= {MIN_CONVERGENCE_TOLERANCE:g}; "
            f"got {value!r}."
        )
    return tolerance


def _validate_granularity(value: Any) -> float:
    """Return a valid grid-width proportion in (0, 0.25]."""
    try:
        granularity = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("granularity must satisfy 0 < value <= 0.25.") from exc
    if not math.isfinite(granularity) or not 0 < granularity <= 0.25:
        raise ValueError("granularity must satisfy 0 < value <= 0.25.")
    return granularity


def _validate_k_folds(value: Any) -> int:
    """Normalize and validate the supported cross-validation fold count."""
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"k_folds must be either 5 or 10, got {value!r}.") from exc
    if not math.isfinite(numeric_value) or not numeric_value.is_integer():
        raise ValueError(f"k_folds must be either 5 or 10, got {value!r}.")
    k_folds = int(numeric_value)
    if k_folds not in {5, 10}:
        raise ValueError(f"k_folds must be either 5 or 10, got {value!r}.")
    return k_folds


def _validate_beta_range(beta_range: Any) -> Tuple[float, float]:
    """Normalize and validate beta bounds shared by both Step 2 search modes."""
    try:
        beta_bounds = tuple(float(value) for value in beta_range)
    except (TypeError, ValueError) as exc:
        raise ValueError("beta_range must contain exactly two numeric bounds.") from exc
    if len(beta_bounds) != 2:
        raise ValueError("beta_range must contain exactly two numeric bounds.")
    if not all(math.isfinite(value) for value in beta_bounds):
        raise ValueError("beta_range bounds must be finite.")
    beta_min, beta_max = beta_bounds
    if beta_min <= 0 or beta_max <= 0:
        raise ValueError("beta_range entries must be > 0.")
    if beta_min >= beta_max:
        raise ValueError("Require beta_range[0] < beta_range[1].")
    return beta_bounds


def _validate_search_ranges(
    beta_range: Any, C_range: Any
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Normalize and validate the beta and capacity search bounds."""
    beta_bounds = _validate_beta_range(beta_range)
    try:
        capacity_bounds = tuple(float(value) for value in C_range)
    except (TypeError, ValueError) as exc:
        raise ValueError("C_range must contain exactly two numeric bounds.") from exc
    if len(capacity_bounds) != 2:
        raise ValueError("C_range must contain exactly two numeric bounds.")

    C_min, C_max = capacity_bounds
    if not all(math.isfinite(value) for value in capacity_bounds):
        raise ValueError("C_range bounds must be finite.")
    if C_min < 0 or C_max < 0:
        raise ValueError("C_range entries must be >= 0.")
    if C_min >= C_max:
        raise ValueError("Require C_range[0] < C_range[1].")
    return beta_bounds, capacity_bounds


def _resolve_device():
    """Resolve torch device lazily and fail-safe to CPU if torch is unavailable/broken."""
    try:
        torch = importlib.import_module("torch")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    except Exception:
        return "cpu"


# pre-training of the disentangled $\beta$-VAE (corner-halving search)
class DisentangledBetaVaeTuningConfig(TypedDict):
    """Configuration aligned with the beta-DVAE corner-halving CV driver."""

    # dataset / architecture basics
    dataset_name: str
    n_gmm_components: int  # number of GMM prior components
    vae_cont_lat_dim: int  # continuous latent dim
    vae_hidden_size_1: int
    vae_hidden_size_2: int

    # search ranges and stopping criterion
    beta_range: Tuple[float, float]
    C_range: Tuple[float, float]
    granularity: float  # shrink until spans <= granularity * initial_span
    halving_rounds: int  # derived: ceil(log2(1 / granularity))

    # training / optimization knobs
    learning_rate: float
    batch_size: int
    use_adam_optimizer: bool
    num_feat_loss_metric: str
    epoch_chunk: int | None
    max_epochs: int | None
    halving_epoch_budgets: Tuple[int, ...]
    convergence_tolerance: float
    convergence_patience: int
    device: Any = _resolve_device()
    # CV + evaluation
    k_folds: int
    recycles: int
    num_imputations: int

    @classmethod
    def default_cv_beta_C_tuning_config_path(cls) -> Path:
        return CV_BETA_C_TUNING_PARAMS_PATH

    @classmethod
    def default_train_val_params(cls) -> dict[str, Any]:
        return dict(DIS_BETAVAE_TRAIN_VAL_PARAMS)

    @classmethod
    def create(
        cls,
        *,
        dataset_name: str,
        n_gmm_components: int = int(DIS_BETAVAE_TRAIN_VAL_PARAMS["n_gmm_components"]),
        vae_cont_lat_dim: int = int(DIS_BETAVAE_TRAIN_VAL_PARAMS["vae_cont_lat_dim"]),
        vae_hidden_size_1: int = int(DIS_BETAVAE_TRAIN_VAL_PARAMS["hidden_size_1"]),
        vae_hidden_size_2: int = int(DIS_BETAVAE_TRAIN_VAL_PARAMS["hidden_size_2"]),
        num_feat_loss_metric: str = str(DIS_BETAVAE_TRAIN_VAL_PARAMS["num_feat_loss_metric"]),
        num_imputations: int = int(CV_BETA_C_TUNING_PARAMS["num_imputations"]),
        beta_range: Tuple[float, float] = tuple(CV_BETA_C_TUNING_PARAMS["beta_range"]),
        C_range: Tuple[float, float] = tuple(CV_BETA_C_TUNING_PARAMS["C_range"]),
        granularity: float = float(CV_BETA_C_TUNING_PARAMS["granularity"]),
        learning_rate: float = float(CV_BETA_C_TUNING_PARAMS["learning_rate"]),
        batch_size: int = int(CV_BETA_C_TUNING_PARAMS["batch_size"]),
        use_adam_optimizer: bool = bool(CV_BETA_C_TUNING_PARAMS["use_adam_optimizer"]),
        k_folds: int = int(CV_BETA_C_TUNING_PARAMS["k_folds"]),
        recycles: int = int(CV_BETA_C_TUNING_PARAMS["recycles"]),
        halving_epoch_budgets: Tuple[int, ...] | list[int] | None = tuple(CV_BETA_C_TUNING_PARAMS["halving_epoch_budgets"]),
        convergence_tolerance: float = float(CV_BETA_C_TUNING_PARAMS["convergence_tolerance"]),
        convergence_patience: int = int(CV_BETA_C_TUNING_PARAMS["convergence_patience"]),
        epoch_chunk: int | None = None,
        max_epochs: int | None = None,
    ) -> "DisentangledBetaVaeTuningConfig":
        """Validate inputs and compute the minimum halving rounds from ``granularity``."""

        beta_range, C_range = _validate_search_ranges(beta_range, C_range)
        granularity = _validate_granularity(granularity)
        convergence_tolerance = _validate_convergence_tolerance(convergence_tolerance)

        halving_rounds = math.ceil(math.log2(1.0 / granularity))
        if halving_rounds < 2:
            raise ValueError("Computed halving_rounds must be at least two; check granularity.")

        if learning_rate <= 0:
            raise ValueError("learning_rate must be > 0.")
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0.")
        normalized_num_feat_loss_metric = re.sub(
            r"[_\-\.\s]+", "", str(num_feat_loss_metric).upper()
        )
        if normalized_num_feat_loss_metric not in {"RMSE", "MAE"}:
            raise ValueError(
                "num_feat_loss_metric must resolve to 'RMSE' or 'MAE', "
                f"got {num_feat_loss_metric!r}."
            )
        k_folds = _validate_k_folds(k_folds)
        if not 5 <= recycles <= 20:
            raise ValueError("recycles must be between 5 and 20.")
        if not 5 <= num_imputations <= 20:
            raise ValueError("num_imputations must be between 5 and 20.")
        if vae_hidden_size_1 <= 0 or vae_hidden_size_2 <= 0:
            raise ValueError("hidden sizes must be > 0.")
        if n_gmm_components <= 0 or vae_cont_lat_dim <= 0:
            raise ValueError("Latent dims must be > 0.")

        if epoch_chunk is not None and epoch_chunk <= 0:
            raise ValueError("epoch_chunk must be > 0 when provided.")
        if max_epochs is not None and max_epochs <= 0:
            raise ValueError("max_epochs must be > 0 when provided.")

        budgets: Tuple[int, ...] = tuple(halving_epoch_budgets) if halving_epoch_budgets else tuple()
        if budgets:
            if len(budgets) != 3:
                raise ValueError(
                    "halving_epoch_budgets must be a 3-tuple/list: "
                    "[start_val, max_val, step_size]."
                )
            start_val, max_val, step_size = (int(b) for b in budgets)
            if start_val <= 0 or max_val <= 0 or step_size <= 0:
                raise ValueError("halving_epoch_budgets entries must be > 0.")
            if start_val > max_val:
                raise ValueError(
                    "halving_epoch_budgets must satisfy start_val <= max_val."
                )

        cfg: "DisentangledBetaVaeTuningConfig" = cls(
            dataset_name=dataset_name,
            n_gmm_components=n_gmm_components,
            vae_cont_lat_dim=vae_cont_lat_dim,
            vae_hidden_size_1=vae_hidden_size_1,
            vae_hidden_size_2=vae_hidden_size_2,
            beta_range=beta_range,
            C_range=C_range,
            granularity=granularity,
            halving_rounds=halving_rounds,
            learning_rate=learning_rate,
            batch_size=batch_size,
            use_adam_optimizer=use_adam_optimizer,
            num_feat_loss_metric=normalized_num_feat_loss_metric,
            epoch_chunk=epoch_chunk,
            max_epochs=max_epochs,
            halving_epoch_budgets=budgets,
            convergence_tolerance=convergence_tolerance,
            convergence_patience=convergence_patience,
            k_folds=k_folds,
            recycles=recycles,
            num_imputations=num_imputations,
        )

        return cfg


# tranining of the dientangled $\beta$-VAEQL imputation pipeline
class VaeQlConfig(TypedDict):
    """Configuration for VAE-Q learning imputation baseline."""
    # Dataset configs
    dataset_name: str
    dataset_features: FeaturesTypeDict
    data_path: str
    input_dim: int
    # VAE configs
    n_gmm_components: int # number of mixed Gaussian prior components in the discrete latent space S
    vae_cont_lat_dim: int # dimension of the continuous latent space Z (each composed of the weighted disc_lat_dim Gaussian components)
    vae_alpha: float # learning rate for the VAE training
    vae_beta: float # $\beta$ parameter for the KL term of the VAE loss (reconstruction error + KL divergence)
    vae_C: float # capacity parameter for the KL term of the VAE loss (reconstruction error + KL divergence)
    vae_batch_size: int
    vae_layers: int # number of layers for the VAE encoder and decoder (symmetric architecture)
    vae_hidden_size1: int # number of neurons in the first hidden layer for the VAE encoder and decoder (symmetric architecture)
    vae_hidden_size2: int # number of neurons in the second hidden layer for the VAE encoder and decoder (symmetric architecture)
    vae_max_epochs: int # maximum number of epochs for the VAE training
    vae_if_Adam: bool # whether to use the Adam optimizer for the VAE training (if False, will use vanilla SGD)
    # Q-learning configs
    ql_alpha: float # learning rate for the Q-value update
    ql_gamma: float # discount factor for the max Q-value of the transition's destination state
    ql_epsilon_start: float # starting epsilon for the epsilon-greedy policy (off-policy exploration)
    ql_epsilon_end: float   # final epsilon value after decay
    ql_epsilon_decay: float # multiplicative decay factor applied after each complete sweep
    ql_max_episodes: int
    ql_max_time_steps: int # maximum number of time steps per episode for the Q-learning training
    ql_vae_replay_interval: int # completed Q episodes between VAE replay updates
    ql_vae_snapshot_interval: int # time steps between captures added as patient-row snapshots
    ql_vae_replay_epochs: int # VAE training epochs per scheduled replay update
    ql_q_convergence_tolerance: float # maximum absolute per-episode Q-table change for early stopping
    ql_global_reward_weight: float # weight of the reward aggregated from other patient rows; 0 disables it
    ## reward calculation
    ql_observed_reward_weight: float # lambda_O; defaults to 1
    ql_support_reward_weight: float # lambda_P; default 0.5; 0 disables the penalty
    ql_clinical_reward_weight: float # lambda_C; 0 disables clinical relations
    ql_clinical_rules: list[dict[str, Any]] | None # prespecified inequalities in processed feature units, or None
    ql_mode: str # batch or cellwise; train a separate Q-table for each mode
    ql_forward_batch_size: int
    ql_random_seed: int
    replay_buffer_size: int # maximum number of patient-row snapshots retained for random VAE replay
    numeric_discount_lambda: float  # shared absolute-exponential numeric discount; default 0.5
    device: Any = _resolve_device()


    
    @staticmethod
    def _gt_zero(name: str, value: int | float) -> None:
        if value <= 0:
            raise ValueError(f"{name!r} must be > 0; got {value!r}.")

    @staticmethod
    def _in_unit_interval(name: str, value: float, *, inclusive_zero: bool = False) -> None:
        low_ok = value >= 0 if inclusive_zero else value > 0
        if not (low_ok and value <= 1):
            bound = "0 <= x <= 1" if inclusive_zero else "0 < x <= 1"
            raise ValueError(f"{name!r} must satisfy {bound!r}; got {value!r}.")


    # define the default config values for the VAE-QL imputation pipeline; these can be overridden by the user when creating a config instance
    @classmethod
    def initiate(
        cls,
        *,
        dataset_name: str,
        dataset_features: FeaturesTypeDict,
        data_path: str,
        vae_beta: float, #  tuned via the corner-halving search in the DisentangledBetaVaeTuningConfig; no default since this is a key hyperparameter for controlling the disentanglement of the VAE latent space, which is critical for the quality of the learned representations and thus the downstream Q-learning performance
        vae_C: float, #  tuned via the corner-halving search in the DisentangledBetaVaeTuningConfig as well
        **overrides: dict, # optional overrides for any of the other config values (e.g., vae_alpha, ql_alpha, ql_gamma, ql_epsilon_start, ql_epsilon_end, ql_epsilon_decay, etc.); these will be merged with the defaults defined in DIS_BETAVAE_TRAIN_VAL_PARAMS
    ) -> "VaeQlConfig":
        """Return defaults union_dict with required dataset info and optional overrides."""

        union_dict = {
            "dataset_name": dataset_name,
            "dataset_features": dataset_features,
            "vae_beta": vae_beta,
            "vae_C": vae_C,
            "data_path": data_path,
            **DIS_BETAVAE_TRAIN_VAL_PARAMS,
            **overrides,
        }
        return cls.create(**union_dict)


    @classmethod
    def create(
        cls,
        **config: dict,
    ) -> "VaeQlConfig":
        """Construct and validate a VAE-QL pipeline config.

        Basic validation rules:
        - Latent dims, layers, layer_size, batch_size, epochs, episodes, time steps, buffer: strictly > 0
        - Learning rates/coefficients: 0 < vae_alpha, ql_alpha <= 1; 0 < vae_beta; vae_C >= 0
        - Discount factor: 0 < ql_gamma <= 1
        - Epsilon schedule: 0 < ql_epsilon_start <= 1; 0 <= ql_epsilon_end <= 1; 0 < ql_epsilon_decay <= 1; ql_epsilon_start >= ql_epsilon_end
        - VAE snapshot interval: ql_vae_snapshot_interval <= ql_max_time_steps
        - Q convergence tolerance: ql_q_convergence_tolerance > 0; 0 <= ql_global_reward_weight <= 1
        - Replay buffer: replay_buffer_size > 0
        """
        
        union_dict = {**DIS_BETAVAE_TRAIN_VAL_PARAMS, **config}
        q_settings = validate_step3_q_config(union_dict)
        union_dict.update(q_settings)

        dataset_name = union_dict.get("dataset_name")
        dataset_features = union_dict.get("dataset_features")
        n_gmm_components = union_dict.get("n_gmm_components")
        vae_cont_lat_dim = union_dict.get("vae_cont_lat_dim")
        vae_alpha = union_dict.get("vae_alpha")
        vae_beta = union_dict.get("vae_beta")
        vae_C = union_dict.get("vae_C")
        vae_batch_size = union_dict.get("vae_batch_size")
        vae_layers = union_dict.get("vae_layers")
        vae_hidden_size1 = union_dict.get("vae_hidden_size1")
        vae_hidden_size2 = union_dict.get("vae_hidden_size2")
        vae_max_epochs = union_dict.get("vae_max_epochs")
        vae_if_Adam = union_dict.get("vae_if_Adam")
        ql_alpha = union_dict.get("ql_alpha")
        ql_gamma = union_dict.get("ql_gamma")
        ql_epsilon_start = union_dict.get("ql_epsilon_start")
        ql_epsilon_end = union_dict.get("ql_epsilon_end")
        ql_epsilon_decay = union_dict.get("ql_epsilon_decay")
        ql_max_episodes = union_dict.get("ql_max_episodes")
        ql_max_time_steps = union_dict.get("ql_max_time_steps")
        ql_vae_replay_interval = union_dict.get("ql_vae_replay_interval")
        ql_vae_snapshot_interval = union_dict.get("ql_vae_snapshot_interval")
        ql_vae_replay_epochs = union_dict.get("ql_vae_replay_epochs")
        ql_q_convergence_tolerance = union_dict.get("ql_q_convergence_tolerance")
        ql_global_reward_weight = union_dict.get("ql_global_reward_weight")
        replay_buffer_size = union_dict.get("replay_buffer_size")
        numeric_discount_lambda = validate_numeric_discount_lambda(
            union_dict.get(
                "numeric_discount_lambda",
                DEFAULT_NUMERIC_DISCOUNT_LAMBDA,
            )
        )
        
        if dataset_name is None:
            raise ValueError("dataset_name must be provided.")
        if dataset_features is None:
            raise ValueError("dataset_features must be provided.")
        
        try:
            input_dim = dataset_features["all_feats"].__len__()  # returns to the length of a set
        except Exception as e:
            raise ValueError(f"dataset_features must contain 'all_feats' key, which refers to a set of all feature names; error: {e!r}")

        # Disentangled $\beta$-VAE hyperparameters
        if vae_beta <= 0:
            raise ValueError(f"vae_beta must be > 0; got {vae_beta!r}.")
        if vae_C < 0:
            raise ValueError(f"vae_C must be >= 0; got {vae_C!r}.")

        # Dimensionalities and counts
        for n, v in [
            ("n_gmm_components", n_gmm_components),
            ("vae_cont_lat_dim", vae_cont_lat_dim),
            ("vae_layers", vae_layers),
            ("vae_hidden_size1", vae_hidden_size1),
            ("vae_hidden_size2", vae_hidden_size2),
            ("vae_batch_size", vae_batch_size),
            ("vae_max_epochs", vae_max_epochs),
            ("ql_max_episodes", ql_max_episodes),
            ("ql_max_time_steps", ql_max_time_steps),
            ("ql_vae_replay_interval", ql_vae_replay_interval),
            ("ql_vae_snapshot_interval", ql_vae_snapshot_interval),
            ("ql_vae_replay_epochs", ql_vae_replay_epochs),
            ("replay_buffer_size", replay_buffer_size),
        ]:
            cls._gt_zero(n, v)

        if ql_vae_snapshot_interval > ql_max_time_steps:
            raise ValueError(
                "ql_vae_snapshot_interval must be <= ql_max_time_steps; "
                f"got {ql_vae_snapshot_interval!r} > {ql_max_time_steps!r}."
            )

        try:
            ql_q_convergence_tolerance = float(ql_q_convergence_tolerance)
            ql_global_reward_weight = float(ql_global_reward_weight)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "ql_q_convergence_tolerance and ql_global_reward_weight "
                "must be numeric."
            ) from exc

        if (
            not math.isfinite(ql_q_convergence_tolerance)
            or ql_q_convergence_tolerance <= 0
        ):
            raise ValueError(
                "ql_q_convergence_tolerance must be finite and > 0; "
                f"got {ql_q_convergence_tolerance!r}."
            )
        if not math.isfinite(ql_global_reward_weight) or not 0 <= ql_global_reward_weight <= 1:
            raise ValueError(
                "ql_global_reward_weight must be finite and in [0, 1]; "
                f"got {ql_global_reward_weight!r}."
            )
            
        # Learning rates / coefficients
        cls._in_unit_interval("vae_alpha", vae_alpha)
        cls._in_unit_interval("ql_alpha", ql_alpha)
        cls._in_unit_interval("ql_gamma", ql_gamma)
        cls._in_unit_interval("ql_epsilon_start", ql_epsilon_start)
        cls._in_unit_interval("ql_epsilon_end", ql_epsilon_end, inclusive_zero=True)
        cls._in_unit_interval("ql_epsilon_decay", ql_epsilon_decay)

        if ql_epsilon_start < ql_epsilon_end:
            raise ValueError(f"ql_epsilon_start must be >= ql_epsilon_end; got {ql_epsilon_start!r} < {ql_epsilon_end!r}.")
        

        cfg: "VaeQlConfig" = cls(
            dataset_name=dataset_name,
            dataset_features=dataset_features,
            n_gmm_components=n_gmm_components,
            vae_cont_lat_dim=vae_cont_lat_dim,
            vae_alpha=vae_alpha,
            vae_beta=vae_beta,
            vae_C=vae_C,
            vae_batch_size=vae_batch_size,
            vae_layers=vae_layers,
            vae_hidden_size1=vae_hidden_size1,
            vae_hidden_size2=vae_hidden_size2,
            vae_max_epochs=vae_max_epochs,
            vae_if_Adam=vae_if_Adam,
            ql_alpha=ql_alpha,
            ql_gamma=ql_gamma,
            ql_epsilon_start=ql_epsilon_start,
            ql_epsilon_end=ql_epsilon_end,
            ql_epsilon_decay=ql_epsilon_decay,
            ql_max_episodes=ql_max_episodes,
            ql_max_time_steps=ql_max_time_steps,
            ql_vae_replay_interval=ql_vae_replay_interval,
            ql_vae_snapshot_interval=ql_vae_snapshot_interval,
            ql_vae_replay_epochs=ql_vae_replay_epochs,
            ql_q_convergence_tolerance=ql_q_convergence_tolerance,
            ql_global_reward_weight=ql_global_reward_weight,
            replay_buffer_size=replay_buffer_size,
            numeric_discount_lambda=numeric_discount_lambda,
            input_dim=input_dim
        )

        cfg.update(q_settings)
        return cfg
    
