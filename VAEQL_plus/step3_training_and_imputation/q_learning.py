#########################################################
# Author: Jiawei Zhao
# Description: Fixed-mask tabular Q-learning and scheduled VAE snapshot replay.
# Recipe: QL_reward_design_MAR_MNAR_draft.tex, Sections 3--7, 10.8 and 10.9.
#########################################################

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, NamedTuple, TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from VAEQL_plus.conf.config import validate_step3_q_config

if TYPE_CHECKING:
    from .prototype import Step3Handoff


class FeatureGroup(NamedTuple):
    name: str
    feat_type: str
    columns: tuple[int, ...]


def build_feature_groups(feature_specs) -> tuple[FeatureGroup, ...]:
    """Keep original features together, in schema order, including unary thresholds."""
    groups = {}
    for column, spec in enumerate(feature_specs):
        groups.setdefault((spec.base_feat, spec.feat_type), []).append(column)
    result = []
    for (name, feat_type), columns in groups.items():
        if feat_type == "ordinal":
            columns.sort(key=lambda column: int(feature_specs[column].name.rsplit("-ge_", 1)[1]))
        result.append(FeatureGroup(name, feat_type, tuple(columns)))
    return tuple(result)


def project_simplex(values: torch.Tensor) -> torch.Tensor:
    """Nearest nonnegative vector summing to one; each leading row is independent."""
    sorted_values = values.sort(dim=-1, descending=True).values
    counts = torch.arange(1, values.shape[-1] + 1, device=values.device)
    thresholds = (sorted_values.cumsum(dim=-1) - 1.0) / counts
    active_count = (sorted_values > thresholds).sum(dim=-1, keepdim=True)
    threshold = thresholds.gather(-1, active_count - 1)
    return (values - threshold).clamp_min(0.0)


def project_ordinal(values: torch.Tensor) -> torch.Tensor:
    """PAVA projection of clipped proposals onto non-increasing threshold probabilities.

    A merged block carries its number of original thresholds as weight. Taking
    an unweighted mean of two previously merged blocks would give the wrong fit.
    """
    rows = values.detach().clamp(0.0, 1.0).reshape(-1, values.shape[-1]).cpu().tolist()
    projected = []
    for row in rows:
        blocks = []
        for value in row:
            blocks.append((value, 1))
            while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
                right_mean, right_size = blocks.pop()
                left_mean, left_size = blocks.pop()
                size = left_size + right_size
                blocks.append(((left_size * left_mean + right_size * right_mean) / size, size))
        projected.append([mean for mean, size in blocks for _ in range(size)])
    return values.new_tensor(projected).reshape(values.shape)


def project_group(values: torch.Tensor, group: FeatureGroup) -> torch.Tensor:
    if group.feat_type == "categorical":
        return project_simplex(values)
    if group.feat_type == "ordinal":
        return project_ordinal(values)
    if group.feat_type in {"binary", "bi_val"}:
        return values.clamp(0.0, 1.0)
    return values.clamp(-5.0, 5.0)


class DrawBank(NamedTuple):
    """Retained joint draws on CPU, aggregate and fixed support references on model device."""

    draws: tuple[torch.Tensor, ...]
    aggregate: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor
    scale: torch.Tensor


@torch.no_grad()
def generate_draw_bank(handoff: Step3Handoff, batch_size: int) -> DrawBank:
    """Retain the same draws used for aggregation; Q updates never widen their ranges."""
    from .prototype import _feature_aware_MI_aggregate

    model, X0 = handoff.model, handoff.X0
    obs_mask = handoff.source_mask == 0
    groups = build_feature_groups(handoff.feature_specs)
    draws = []
    was_training = model.training
    model.eval()
    try:
        for _ in range(handoff.num_imputations):
            draw = torch.empty_like(X0, device="cpu")
            for start in range(0, len(X0), batch_size):
                stop = start + batch_size
                values = model.impute_multiple(
                    X0[start:stop], max_iter=handoff.imputation_cycles,
                    obs_mask=obs_mask[start:stop], feat_type_dict=handoff.feature_dict,
                    differentiable=False,
                )
                for group in groups:
                    columns = list(group.columns)
                    values[:, columns] = project_group(values[:, columns], group)
                values = torch.where(obs_mask[start:stop], X0[start:stop], values)
                draw[start:stop] = values.cpu()
            draws.append(draw)
    finally:
        model.train(was_training)
    stacked = torch.stack(draws)
    aggregate = _feature_aware_MI_aggregate(
        draws, X0.cpu(), handoff.source_mask.cpu(), handoff.feature_specs,
    ).to(X0.device)
    return DrawBank(
        tuple(draws), aggregate, stacked.amin(0).to(X0.device),
        stacked.amax(0).to(X0.device), stacked.std(0, correction=0).clamp_min(1e-6).to(X0.device),
    )


def observed_row_losses(model, logits, targets, obs_mask, groups) -> torch.Tensor:
    """Mean native reconstruction loss over each row's observed original features.

    Numeric targets carry the shared exponential discount once, without the
    holdout helper's /10 scaling. Missing cells supply no reconstruction targets.
    """
    total = logits.new_zeros(len(logits))
    count = logits.new_zeros(len(logits))
    for group in groups:
        columns = list(group.columns)
        observed = obs_mask[:, columns].all(dim=1)
        target = targets[:, columns]
        raw = logits[:, columns]
        if group.feat_type == "categorical":
            loss = -(target * torch.log_softmax(raw, dim=1)).sum(dim=1)
        elif group.feat_type in {"binary", "bi_val", "ordinal"}:
            if group.feat_type == "ordinal":
                raw = model._ordered_ordinal_logits(raw)
            loss = F.binary_cross_entropy_with_logits(raw, target, reduction="none").mean(dim=1)
        else:
            residual = raw - target
            discount = torch.exp(-model.numeric_discount_lambda * target.abs())
            if model.num_feat_loss_metric == "RMSE":
                loss = (discount * residual.square()).mean(dim=1).add(1e-12).sqrt()
            else:
                loss = (discount * residual.abs()).mean(dim=1)
        total += torch.where(observed, loss, 0.0)
        count += observed
    return total / count.clamp_min(1)


def draw_range_penalty(values, obs_mask, bank: DrawBank, groups, rows) -> torch.Tensor:
    """Bounded standardized interval excess, averaged within and across missing groups."""
    distance = torch.maximum(bank.lower[rows] - values, values - bank.upper[rows]).clamp_min(0)
    # This form of z^2/(1+z^2) stays finite for very small predictive spreads.
    z = distance / bank.scale[rows]
    penalty = 1.0 - 1.0 / (1.0 + z.square())
    total = values.new_zeros(len(values))
    count = values.new_zeros(len(values))
    for group in groups:
        columns = list(group.columns)
        missing = ~obs_mask[:, columns]
        n_missing = missing.sum(dim=1)
        group_loss = (penalty[:, columns] * missing).sum(dim=1) / n_missing.clamp_min(1)
        total += group_loss
        count += n_missing > 0
    return total / count.clamp_min(1)


class ClinicalRelations:
    """Prespecified linear inequalities in processed units; no inferred clinical thresholds.

    A rule is h(x) = intercept + sum(coefficients[name] * x[name]) <= 0.
    Optional context predicates select rows with observed labels only. Raw-unit
    rules must first be translated with the fitted preprocessing transformations.
    """

    def __init__(self, rules: list[dict[str, Any]], feature_specs):
        names = {spec.name: column for column, spec in enumerate(feature_specs)}
        self.rules = []
        for rule in rules:
            if rule.get("space") != "processed":
                raise ValueError("Clinical rules must explicitly declare space='processed'.")
            coefficients = rule.get("coefficients", {})
            if not coefficients:
                raise ValueError("Each clinical rule needs named coefficients.")
            columns = [names[name] for name in coefficients]
            weights = [float(value) for value in coefficients.values()]
            intercept = float(rule.get("intercept", 0.0))
            scale = float(rule["scale"])
            if not all(math.isfinite(value) for value in (*weights, intercept, scale)) or scale <= 0:
                raise ValueError("Clinical coefficients must be finite and scale must be > 0.")
            context = [(names[name], bounds) for name, bounds in rule.get("context", {}).items()]
            for _, bounds in context:
                if not bounds or set(bounds) - {"min", "max", "values"}:
                    raise ValueError("Clinical context accepts min, max or values predicates.")
                numbers = [*bounds.get("values", []), *[bounds[key] for key in ("min", "max") if key in bounds]]
                if not all(math.isfinite(float(value)) for value in numbers):
                    raise ValueError("Clinical context bounds must be finite.")
            self.rules.append((columns, weights, intercept, scale, context))

    def __call__(self, values, obs_mask) -> torch.Tensor:
        total = values.new_zeros(len(values))
        count = values.new_zeros(len(values))
        for columns, weights, intercept, scale, context in self.rules:
            # A relation contributes only when it involves an originally missing value.
            applicable = (~obs_mask[:, columns]).any(dim=1)
            for column, bounds in context:
                label = values[:, column]
                applicable &= obs_mask[:, column]
                if "min" in bounds:
                    applicable &= label >= bounds["min"]
                if "max" in bounds:
                    applicable &= label <= bounds["max"]
                if "values" in bounds:
                    applicable &= torch.isin(label, values.new_tensor(bounds["values"]))
            h = intercept + (values[:, columns] * values.new_tensor(weights)).sum(dim=1)
            total += torch.where(applicable, (h / scale).clamp_min(0).square(), 0.0)
            count += applicable
        return total / count.clamp_min(1)


def transition_rewards(before, after, gamma: float, terminal, global_weight: float):
    """Terminal cost plus potential feedback, with other-row rewards computed once."""
    same_row = before - torch.where(terminal, 1.0, gamma) * after
    other_rows = (
        (same_row.sum() - same_row) / (len(same_row) - 1)
        if len(same_row) > 1 else torch.zeros_like(same_row)
    )
    return same_row, other_rows, same_row + global_weight * other_rows


class SparseQTable:
    """One fixed coordinate per originally missing cell; unseen state/action values are zero."""

    def __init__(self, missing_cells: torch.Tensor):
        self.missing_cells = missing_cells.detach().cpu().clone()
        self.values: dict[tuple, np.ndarray] = {}
        self._before_episode: dict[tuple, np.ndarray] = {}

    def begin_episode(self):
        # Record only entries actually updated, avoiding a full sparse-table copy.
        self._before_episode.clear()

    def actions(self, state, cells, epsilon, rng) -> np.ndarray:
        actions = []
        for cell in cells:
            values = self.values.get((state, cell), np.zeros(2))
            if rng.random() < epsilon:
                action = int(rng.integers(2))
            else:
                action = int(rng.choice(np.flatnonzero(values == values.max())))
            actions.append(action)
        return np.asarray(actions, dtype=np.int64)

    def update(self, state, next_state, cells, actions, reward, alpha, gamma, terminal):
        for cell, action in zip(cells, actions):
            key = (state, cell)
            values = self.values.setdefault(key, np.zeros(2))
            self._before_episode.setdefault(key, values.copy())
            future = 0.0 if terminal else float(self.values.get((next_state, cell), np.zeros(2)).max())
            values[action] += alpha * (reward + gamma * future - values[action])

    def episode_change(self) -> float:
        return max((float(np.max(np.abs(self.values[key] - old)))
                    for key, old in self._before_episode.items()), default=0.0)


class SnapshotBuffer:
    """Reservoir of detached patient-row snapshots sampled across the replay interval."""

    def __init__(self, capacity: int, seed: int):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.row_values: torch.Tensor | None = None
        self.row_indices = np.empty(capacity, dtype=np.int64)
        self.size = 0
        self.seen = 0

    def add(self, values: torch.Tensor):
        if values.ndim != 2:
            raise ValueError("SnapshotBuffer.add expects a row-by-feature matrix.")
        snapshot = values.detach().to(device="cpu").contiguous()
        if self.row_values is None:
            self.row_values = torch.empty(
                (self.capacity, snapshot.shape[1]), dtype=snapshot.dtype
            )
        elif snapshot.shape[1] != self.row_values.shape[1] or snapshot.dtype != self.row_values.dtype:
            raise ValueError("Snapshot rows must keep a consistent feature dimension and dtype.")

        seen_before = self.seen
        n_rows = len(snapshot)
        n_initial = min(n_rows, self.capacity - self.size)
        if n_initial:
            start = self.size
            stop = start + n_initial
            self.row_values[start:stop].copy_(snapshot[:n_initial])
            self.row_indices[start:stop] = np.arange(n_initial, dtype=np.int64)
            self.size = stop

        if n_initial < n_rows:
            event_counts = seen_before + np.arange(n_initial, n_rows, dtype=np.int64) + 1
            slots = (self.rng.random(len(event_counts)) * event_counts).astype(np.int64)
            accepted = np.flatnonzero(slots < self.capacity)
            slots = slots[accepted]
            source_rows = n_initial + accepted
            slot_tensor = torch.as_tensor(slots, dtype=torch.long)
            source_tensor = torch.as_tensor(source_rows, dtype=torch.long)
            self.row_values[slot_tensor] = snapshot[source_tensor]
            self.row_indices[slots] = source_rows

        self.seen = seen_before + n_rows

    def sample(self, count: int) -> np.ndarray:
        if self.size == 0:
            raise RuntimeError("Cannot sample from an empty VAE snapshot buffer.")
        return self.rng.choice(
            self.size, size=count, replace=self.size < count
        )

    def clear(self):
        self.size = 0
        self.seen = 0


@dataclass
class QLearningResult:
    completed: torch.Tensor
    initial_completion: torch.Tensor
    draw_bank: DrawBank
    q_table: SparseQTable
    snapshot_buffer: SnapshotBuffer
    history: list[dict[str, Any]]
    replay_metrics: list[dict[str, Any]]
    stop_reason: str


class Step3QLearner:
    """Train a separate sparse table for batch or cellwise transitions.

    Weights and temperature stay fixed within episodes. Each episode reuses
    a patient's standard-normal and Gumbel samples at both sides of a transition.
    Cellwise means original feature group, preserving unary and categorical groups.
    """

    def __init__(self, handoff: Step3Handoff, beta: float, capacity_C: float, config: dict[str, Any]):
        self.handoff = handoff
        self.model = handoff.model
        self.config = validate_step3_q_config(config)
        self.train_config = config
        self.beta, self.capacity_C = beta, capacity_C
        self.groups = build_feature_groups(handoff.feature_specs)
        self.obs_mask = handoff.source_mask == 0
        if handoff.X0.ndim != 2 or self.obs_mask.shape != handoff.X0.shape or len(handoff.feature_specs) != handoff.X0.shape[1]:
            raise ValueError("Step 3 inputs, source mask and feature specifications must be aligned.")
        if not torch.isfinite(handoff.X0).all() or not torch.isin(handoff.source_mask, handoff.source_mask.new_tensor([0, 1, 2])).all():
            raise ValueError("Step 3 requires finite placeholders and source mask values 0/1/2.")
        for group in self.groups:
            columns = list(group.columns)
            if not torch.all(self.obs_mask[:, columns] == self.obs_mask[:, columns[:1]]):
                raise ValueError(f"Expanded feature {group.name!r} must be observed or missing as a whole.")
        seed = self.config["ql_random_seed"]
        self.rng = np.random.default_rng(seed)
        self.torch_rng = torch.Generator(device=handoff.X0.device).manual_seed(seed)
        self.active_rows = (~self.obs_mask).any(dim=1).nonzero().flatten()
        self.q_table = SparseQTable((~self.obs_mask).nonzero())
        self.cell_ids = torch.full_like(handoff.source_mask, -1, dtype=torch.long)
        self.cell_ids[~self.obs_mask] = torch.arange(len(self.q_table.missing_cells), device=handoff.X0.device)
        self.numeric_columns = np.asarray([
            spec.feat_type not in {"binary", "bi_val", "ordinal", "categorical"}
            for spec in handoff.feature_specs
        ])
        self.clinical = ClinicalRelations(self.config["ql_clinical_rules"], handoff.feature_specs)
        self.buffer = SnapshotBuffer(self.config["replay_buffer_size"], seed)
        self.bank = None
        self.noise = None
        self.epsilon = self.config["ql_epsilon_start"]
        self.optimizer = None
        self.replay_epochs = 0

    def run(self) -> QLearningResult:
        self.model.eval()
        self.bank = generate_draw_bank(self.handoff, self.config["ql_forward_batch_size"])
        initial = self.bank.aggregate.detach().clone()
        completed = initial.clone()
        history, replay_metrics = [], []
        reason = "episode_limit" if len(self.active_rows) else "no_missing_cells"
        for episode in range(self.config["ql_max_episodes"] if len(self.active_rows) else 0):
            self.q_table.begin_episode()
            self._new_episode_noise()
            completed = self.bank.aggregate.detach().clone()
            costs = self._cost(completed[self.active_rows], self.active_rows)
            initial_cost = float(costs.mean())
            reward_total, noop_total = 0.0, 0.0
            for sweep in range(self.config["ql_max_time_steps"]):
                completed, costs, reward, noop = self._run_sweep(
                    completed, costs, sweep
                )
                reward_total += reward
                noop_total += noop
                if (sweep + 1) % self.config["ql_vae_snapshot_interval"] == 0:
                    self.buffer.add(completed)
                if self.config["ql_epsilon_decay_unit"] == "sweep":
                    # Decay once per complete sweep, after either mode has
                    # processed all active rows and missing feature groups.
                    self._decay_epsilon()
            if self.config["ql_epsilon_decay_unit"] == "episode":
                self._decay_epsilon()
            delta_q = self.q_table.episode_change()
            steps = self.config["ql_max_time_steps"]
            entry = {
                "episode": episode + 1, "mean_initial_cost": initial_cost,
                "mean_final_cost": float(costs.mean()), "mean_reward": reward_total / steps,
                "mean_noop_rate": noop_total / steps, "epsilon": self.epsilon,
                "delta_Q": delta_q, "q_entries": len(self.q_table.values),
                "vae_replayed": False,
            }
            replay_due = ((episode + 1) % self.config["ql_vae_replay_interval"] == 0
                          and episode + 1 < self.config["ql_max_episodes"])
            if replay_due:
                replay_metrics.append(self._replay_vae(episode + 1))
                self.bank = generate_draw_bank(self.handoff, self.config["ql_forward_batch_size"])
                self.buffer.clear()
                entry["vae_replayed"] = True
            history.append(entry)
            # The next check after replay follows an episode under the refreshed VAE.
            if not replay_due and self.epsilon <= self.config["ql_epsilon_end"] and delta_q <= self.config["ql_q_convergence_tolerance"]:
                reason = "q_converged"
                break
        self.model.eval()
        return QLearningResult(completed.detach(), initial, self.bank, self.q_table,
                               self.buffer, history, replay_metrics, reason)

    def _decay_epsilon(self):
        self.epsilon = max(self.config["ql_epsilon_end"], self.epsilon * self.config["ql_epsilon_decay"])

    def _run_sweep(self, completed, costs, sweep):
        """Run one complete outer time step across active rows and missing groups."""
        if self.config["ql_mode"] == "batch":
            return self._batch_sweep(completed, costs, sweep)
        return self._cellwise_sweep(completed, costs, sweep)

    def _new_episode_noise(self):
        X0 = self.handoff.X0
        gaussian = torch.randn((len(X0), self.model.k_gmm, self.model.z_dim), generator=self.torch_rng, device=X0.device)
        def gumbel(shape):
            uniform = torch.rand(shape, generator=self.torch_rng, device=X0.device).clamp(1e-7, 1 - 1e-7)
            return -torch.log(-torch.log(uniform))
        self.noise = (gaussian, gumbel((len(X0), self.model.k_gmm)), gumbel(X0.shape))

    @torch.no_grad()
    def _forward(self, values, rows, activate=False):
        gaussian, gumbel, category = self.noise
        output = self.model.forward_with_observation_mask(
            values, self.obs_mask[rows], sampling_noise=(gaussian[rows], gumbel[rows]),
        )
        logits = output["recon_logits"]
        return (self.model.activate_reconstruction(logits, self.handoff.feature_dict,
                                                   gumbel_noise=category[rows])
                if activate else logits)

    @torch.no_grad()
    def _cost(self, values, rows):
        result = []
        batch_size = self.config["ql_forward_batch_size"]
        for start in range(0, len(values), batch_size):
            x, ids = values[start:start + batch_size], rows[start:start + batch_size]
            logits = self._forward(x, ids)
            observed = observed_row_losses(self.model, logits, self.handoff.X0[ids], self.obs_mask[ids], self.groups)
            cost = self.config["ql_observed_reward_weight"] * observed
            if self.config["ql_support_reward_weight"]:
                cost += self.config["ql_support_reward_weight"] * draw_range_penalty(x, self.obs_mask[ids], self.bank, self.groups, ids)
            if self.config["ql_clinical_reward_weight"]:
                cost += self.config["ql_clinical_reward_weight"] * self.clinical(x, self.obs_mask[ids])
            result.append(cost)
        costs = torch.cat(result)
        if not torch.isfinite(costs).all():
            raise ValueError("Q-learning produced a non-finite composite cost.")
        return costs

    def _state(self, row, values, sweep, cursor=0):
        values = values.detach().cpu().numpy()
        bins = np.where(self.numeric_columns, (values + 5.0) * 10, values * 100)
        # Endpoints belong to the last of the 100 bins (indices 0 through 99).
        bins = np.floor(bins).clip(0, 99).astype(np.uint8)
        observed = self.obs_mask[row].cpu().numpy().tobytes()
        # The group cursor makes the deterministic cellwise visit order explicit.
        return (sweep, cursor, bins.tobytes(), observed)

    def _choose(self, row, values, columns, sweep, cursor=0):
        state = self._state(row, values, sweep, cursor)
        cells = self.cell_ids[row, columns].cpu().tolist()
        actions = self.q_table.actions(state, cells, self.epsilon, self.rng)
        return state, cells, actions

    def _apply(self, values, columns, group, actions):
        proposal = values.clone()
        step_size = 0.01 if group.feat_type in {"binary", "bi_val", "ordinal", "categorical"} else 0.1
        direction = values.new_tensor(2 * actions - 1)
        proposal[columns] = project_group(values[columns] + step_size * direction, group)
        noop = float((proposal[columns] - values[columns]).abs().max() < step_size * 1e-4)
        return proposal, noop

    def _update(self, chosen, row, values, sweep, reward, terminal, cursor=0):
        state, cells, actions = chosen
        next_state = self._state(row, values, sweep, cursor)
        self.q_table.update(state, next_state, cells, actions, float(reward),
                            self.config["ql_alpha"], self.config["ql_gamma"], terminal)

    @torch.no_grad()
    def _batch_sweep(self, completed, costs, sweep):
        proposal = completed.clone()
        chosen = {}
        noops = []
        for row in self.active_rows.tolist():
            columns = (~self.obs_mask[row]).nonzero().flatten().tolist()
            chosen[row] = self._choose(row, completed[row], columns, sweep)
            action_by_column = dict(zip(columns, chosen[row][2]))
            for group in self.groups:
                if self.obs_mask[row, group.columns[0]]:
                    continue
                columns = list(group.columns)
                actions = np.asarray([action_by_column[column] for column in columns])
                proposal[row], noop = self._apply(proposal[row], columns, group, actions)
                noops.append(noop)
        # One imputation pass per batch; every missing coordinate updates jointly.
        for rows in self.active_rows.split(self.config["ql_forward_batch_size"]):
            recon = self._forward(proposal[rows], rows, activate=True)
            for group in self.groups:
                columns = list(group.columns)
                recon[:, columns] = project_group(recon[:, columns], group)
            completed[rows] = torch.where(self.obs_mask[rows], self.handoff.X0[rows], recon)
        # Score the final completion, requiring a forward pass of that input state.
        next_costs = self._cost(completed[self.active_rows], self.active_rows)
        terminal = sweep + 1 == self.config["ql_max_time_steps"]
        _, _, rewards = transition_rewards(costs, next_costs, self.config["ql_gamma"],
                                           torch.full_like(costs, terminal, dtype=torch.bool),
                                           self.config["ql_global_reward_weight"])
        for index, row in enumerate(self.active_rows.tolist()):
            self._update(chosen[row], row, completed[row], sweep + 1, rewards[index], terminal)
        return completed, next_costs, float(rewards.mean()), float(np.mean(noops))

    @torch.no_grad()
    def _cellwise_sweep(self, completed, costs, sweep):
        noops, reward_means = [], []
        active = self.active_rows.tolist()
        for group_index, group in enumerate(self.groups):
            chosen = {}
            previous = costs.clone()
            terminal = torch.zeros_like(costs, dtype=torch.bool)
            for index, row in enumerate(active):
                if self.obs_mask[row, group.columns[0]]:
                    continue
                columns = list(group.columns)
                chosen[row] = self._choose(row, completed[row], columns, sweep, group_index)
                proposal, noop = self._apply(completed[row], columns, group, chosen[row][2])
                noops.append(noop)
                ids = self.active_rows[index:index + 1]
                recon = self._forward(proposal.unsqueeze(0), ids, activate=True)[0]
                # Only this group is written back. Every other missing value keeps
                # its current value through this row's forward pass.
                completed[row, columns] = project_group(recon[columns], group)
                costs[index] = self._cost(completed[row:row + 1], ids)[0]
                later = any(not self.obs_mask[row, item.columns[0]] for item in self.groups[group_index + 1:])
                terminal[index] = sweep + 1 == self.config["ql_max_time_steps"] and not later
            if not chosen:
                continue
            # Synchronize this group transition across rows before shared feedback.
            # Rows without an action in this stage supply zero transition reward.
            row_rewards = previous - torch.where(terminal, 1.0, self.config["ql_gamma"]) * costs
            for index, row in enumerate(active):
                if row not in chosen:
                    row_rewards[index] = 0.0
            other = ((row_rewards.sum() - row_rewards) / (len(active) - 1)
                     if len(active) > 1 else torch.zeros_like(row_rewards))
            rewards = row_rewards + self.config["ql_global_reward_weight"] * other
            for index, row in enumerate(active):
                if row not in chosen:
                    continue
                next_group = next((j for j in range(group_index + 1, len(self.groups))
                                   if not self.obs_mask[row, self.groups[j].columns[0]]), None)
                next_sweep = sweep if next_group is not None else sweep + 1
                cursor = next_group if next_group is not None else next(
                    j for j, item in enumerate(self.groups) if not self.obs_mask[row, item.columns[0]])
                self._update(chosen[row], row, completed[row], next_sweep, rewards[index], bool(terminal[index]), cursor)
            reward_means.append(float(rewards.mean()))
        return completed, costs, float(np.mean(reward_means)), float(np.mean(noops))

    def _replay_vae(self, episode):
        """Replay contexts, preserving type-0 references and excluding type-1/2 targets.

        Each replay epoch samples one dataset-sized set of row snapshots uniformly
        from the full reservoir. Stored row IDs select the matching fixed masks and
        observed targets; the replay budget does not grow with buffer capacity.
        """
        if self.buffer.size == 0:
            raise RuntimeError("Scheduled VAE replay has no stored snapshots.")
        if self.optimizer is None:
            optimizer_cls = torch.optim.Adam if self.train_config["vae_if_Adam"] else torch.optim.SGD
            self.optimizer = optimizer_cls(self.model.parameters(), lr=self.train_config["vae_alpha"])
        self.model.train()
        batch_size = int(self.train_config["vae_batch_size"])
        last_loss = None
        for epoch in range(self.config["ql_vae_replay_epochs"]):
            absolute_epoch = int(self.handoff.training_metrics["epochs"]) + self.replay_epochs + epoch
            self.model.gumbel_softmax_tau = self.model.gumbel_softmax_tau_at_epoch(absolute_epoch)
            sampled = self.buffer.sample(len(self.handoff.X0))
            for start in range(0, len(sampled), batch_size):
                buffer_indices = sampled[start:start + batch_size]
                buffer_index_tensor = torch.as_tensor(buffer_indices, dtype=torch.long)
                row_numbers = self.buffer.row_indices[buffer_indices]
                context = self.buffer.row_values[buffer_index_tensor].to(self.handoff.X0.device)
                rows = torch.as_tensor(row_numbers, device=context.device)
                with torch.enable_grad():
                    self.optimizer.zero_grad()
                    output = self.model.forward_with_observation_mask(context, self.obs_mask[rows])
                    loss = self.model.beta_capacity_loss(
                        recon_logits=output["recon_logits"],
                        posterior_z_component_mean=output["posterior_z_component_mean"],
                        posterior_z_component_logvar=output["posterior_z_component_logvar"],
                        posterior_k_probs=output["posterior_k_probs"],
                        x_obs_processed=self.handoff.X0[rows],
                        beta=self.beta, capacity_C=self.capacity_C,
                        gmm_prior=self.model.get_gmm_prior_params(),
                        feat_type_dict=self.handoff.feature_dict,
                        obs_mask=self.handoff.source_mask[rows],
                    )
                    if not torch.isfinite(loss.total):
                        raise ValueError("VAE snapshot replay produced a non-finite loss.")
                    loss.total.backward()
                    self.optimizer.step()
                    last_loss = float(loss.total.detach())
        self.replay_epochs += self.config["ql_vae_replay_epochs"]
        self.model.eval()
        return {"episode": episode, "epochs": self.config["ql_vae_replay_epochs"],
                "snapshot_rows": self.buffer.size,
                "snapshot_rows_seen": self.buffer.seen,
                "last_loss": last_loss}
