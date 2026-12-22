"""Fixed-mask Q transitions, feature projections, reward terms and VAE replay."""

import copy
import argparse
import json

import numpy as np
import pytest
import torch

from VAEQL_plus.beta_DVAE.torch_nn import BetaGausMixedDVAE
from VAEQL_plus.conf.config import DIS_BETAVAE_TRAIN_VAL_PARAMS, validate_step3_q_config
from VAEQL_plus.step1_preprocessing.feat_preprocessor import OrderedFeature
from VAEQL_plus.step3_training_and_imputation.q_learning import (
    ClinicalRelations, DrawBank, FeatureGroup, SnapshotBuffer, SparseQTable,
    Step3QLearner, build_feature_groups, draw_range_penalty, generate_draw_bank, observed_row_losses,
    project_ordinal, project_simplex, transition_rewards,
)
from VAEQL_plus.step3_training_and_imputation.vae_training import Step3Handoff


def _handoff():
    specs = tuple(OrderedFeature(name, kind, base) for name, kind, base in (
        ("real", "real_val", "real"), ("count", "count", "count"),
        ("binary", "binary", "binary"),
        ("grade-ge_1", "ordinal", "grade"), ("grade-ge_2", "ordinal", "grade"),
        ("category-is_a", "categorical", "category"),
        ("category-is_b", "categorical", "category"),
    ))
    features = {"all_feats": [spec.name for spec in specs], "real_val_feats": {"real"},
                "count_feats": {"count"}, "pos_real_val_feats": set(),
                "bi_feats": {"binary": {0, 1}}, "ord_feats": {"grade": 3},
                "cat_feats": {"category": {"a", "b"}}}
    X0 = torch.tensor([[0.5, 0.1, 0.5, 0.7, 0.3, 0.5, 0.5],
                       [-0.5, 0.2, 1.0, 1.0, 0.0, 0.5, 0.5],
                       [0.0, 0.0, 0.5, 0.7, 0.3, 0.5, 0.5],
                       [1.0, -0.5, 0.0, 1.0, 1.0, 1.0, 0.0]])
    source = torch.tensor([[0, 2, 1, 2, 2, 1, 1], [0, 1, 0, 0, 0, 2, 2],
                           [1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0]], dtype=torch.int8)
    torch.manual_seed(42)
    model = BetaGausMixedDVAE(input_dim=7, latent_dim=2, hidden_dim1=8,
                              hidden_dim2=4, n_gmm_components=2, device="cpu")
    return Step3Handoff(model, X0, source, specs, features, {"epochs": 1}, 3, 2)


def _config(**overrides):
    return {**DIS_BETAVAE_TRAIN_VAL_PARAMS,
            "ql_max_episodes": 2, "ql_max_time_steps": 2,
            "ql_vae_snapshot_interval": 1, "replay_buffer_size": 3,
            "ql_vae_replay_epochs": 1, "ql_forward_batch_size": 2,
            "ql_epsilon_start": 0.5, "ql_epsilon_end": 0.1,
            "ql_q_convergence_tolerance": 1e-12, "vae_batch_size": 4, **overrides}


def test_simplex_projection_is_nearest_and_category_order_independent():
    proposed = torch.tensor([[0.8, 0.3, -0.1], [0.2, 0.3, 0.5]])
    result = project_simplex(proposed)
    torch.testing.assert_close(result, torch.tensor([[0.75, 0.25, 0.0], [0.2, 0.3, 0.5]]))
    permutation = [2, 0, 1]
    torch.testing.assert_close(project_simplex(proposed[:, permutation]), result[:, permutation])
    clipped = proposed[0].clamp_min(0)
    clipped /= clipped.sum()
    assert (result[0] - proposed[0]).square().sum() < (clipped - proposed[0]).square().sum()


def test_ordinal_projection_weights_previously_merged_blocks_by_size():
    # First pool 0.2 and 0.4 to 0.3, then pool that size-two block with 0.9.
    result = project_ordinal(torch.tensor([[0.8, 0.2, 0.4, 0.9]]))
    torch.testing.assert_close(result, torch.tensor([[0.8, 0.5, 0.5, 0.5]]))
    assert torch.all(result[:, :-1] >= result[:, 1:])
    torch.testing.assert_close(project_ordinal(torch.tensor([[0.62, 0.65, 0.21]])),
                               torch.tensor([[0.635, 0.635, 0.21]]))


def test_observed_row_cost_matches_native_losses_and_ignores_missing_targets():
    handoff = _handoff()
    model = handoff.model
    obs = handoff.source_mask == 0
    groups = build_feature_groups(handoff.feature_specs)
    logits = torch.linspace(-1, 1, 28).reshape(4, 7)
    losses = observed_row_losses(model, logits, handoff.X0, obs, groups)
    assert losses[2] == 0  # an entirely missing patient has no observed-data anchor
    alternate_targets = torch.where(obs, handoff.X0, torch.full_like(handoff.X0, 999))
    torch.testing.assert_close(losses, observed_row_losses(model, logits, alternate_targets, obs, groups))
    # Row 0 has only one observed feature, with the VAE's unscaled discounted MAE.
    expected = torch.exp(-0.5 * handoff.X0[0, 0].abs()) * (logits[0, 0] - handoff.X0[0, 0]).abs()
    torch.testing.assert_close(losses[0], expected)
    output = model(handoff.X0[0:1], handoff.source_mask[0:1])
    native = model.beta_capacity_loss(
        recon_logits=logits[0:1], x_obs_processed=handoff.X0[0:1],
        posterior_z_component_mean=output["posterior_z_component_mean"],
        posterior_z_component_logvar=output["posterior_z_component_logvar"],
        posterior_k_probs=output["posterior_k_probs"], beta=1, capacity_C=0,
        gmm_prior=model.get_gmm_prior_params(), feat_type_dict=handoff.feature_dict,
        obs_mask=handoff.source_mask[0:1],
    )
    torch.testing.assert_close(losses[0], native.recon_loss)


def test_support_penalty_is_bounded_and_balanced_by_original_feature():
    values = torch.tensor([[0.8, 0.3, 0.7]])
    lower = torch.tensor([[0.2, 0.2, 0.6]])
    upper = torch.tensor([[0.6, 0.4, 0.8]])
    scale = torch.full_like(values, 0.1)
    bank = DrawBank((), values, lower, upper, scale)
    groups = (FeatureGroup("numeric", "real_val", (0,)), FeatureGroup("category", "categorical", (1, 2)))
    obs = torch.zeros_like(values, dtype=torch.bool)
    penalty = draw_range_penalty(values, obs, bank, groups, torch.tensor([0]))
    torch.testing.assert_close(penalty, torch.tensor([0.4]))  # (0.8 + 0.0) / two original features
    narrow = bank._replace(scale=torch.full_like(scale, 1e-6))
    assert torch.isfinite(draw_range_penalty(values, obs, narrow, groups, torch.tensor([0]))).all()
    assert penalty < 1


def test_terminal_reward_and_off_policy_bootstrap_follow_the_draft():
    before, after = torch.tensor([2.0, 5.0]), torch.tensor([1.0, 3.0])
    same, other, total = transition_rewards(before, after, 0.9, torch.tensor([False, True]), 0.25)
    torch.testing.assert_close(same, torch.tensor([1.1, 2.0]))
    torch.testing.assert_close(other, torch.tensor([2.0, 1.1]))
    torch.testing.assert_close(total, torch.tensor([1.6, 2.275]))
    table = SparseQTable(torch.tensor([[0, 1]]))
    table.values[("future", 0)] = np.array([3.0, 7.0])
    table.begin_episode()
    table.update("now", "future", [0], [0], 2.0, 1.0, 0.9, False)
    assert table.values[("now", 0)][0] == pytest.approx(8.3)
    table.update("terminal", "future", [0], [1], 2.0, 1.0, 0.9, True)
    assert table.values[("terminal", 0)][1] == 2.0
    assert table.episode_change() == pytest.approx(8.3)


def test_clinical_relations_use_only_observed_context_and_missing_variables():
    specs = tuple(OrderedFeature(name, "real_val", name) for name in ("age", "label", "value"))
    relation = ClinicalRelations([{
        "space": "processed", "coefficients": {"value": 1}, "intercept": -0.5,
        "scale": 0.5, "context": {"age": {"min": 0.0}, "label": {"values": [1]}},
    }], specs)
    values = torch.tensor([[0.5, 1.0, 1.0], [0.5, 1.0, 1.0], [0.5, 1.0, 1.0]])
    obs = torch.tensor([[True, True, False], [True, False, False], [True, True, True]])
    torch.testing.assert_close(relation(values, obs), torch.tensor([1.0, 0.0, 0.0]))


@pytest.mark.parametrize("mode", ["batch", "cellwise"])
def test_q_learning_updates_both_missing_types_and_preserves_feature_domains(mode):
    handoff = _handoff()
    original_model = copy.deepcopy(handoff.model.state_dict())
    result = Step3QLearner(handoff, 1.0, 0.0, _config(ql_mode=mode, ql_support_reward_weight=0.1)).run()
    obs = handoff.source_mask == 0
    torch.testing.assert_close(result.completed[obs], handoff.X0[obs])
    assert not result.completed.requires_grad
    assert torch.isfinite(result.completed).all()
    assert torch.all(result.completed[:, 3] >= result.completed[:, 4])
    torch.testing.assert_close(result.completed[:, 5:7].sum(1), torch.ones(4))
    assert torch.all((result.completed[:, 2:] >= 0) & (result.completed[:, 2:] <= 1))
    assert len(result.q_table.missing_cells) == int((~obs).sum())
    assert set(result.q_table.missing_cells[:, 0].tolist()) == {0, 1, 2}
    assert len(result.q_table.values) > 0
    assert len(result.imputation_draw_bank.draws) == 3
    assert result.snapshot_buffer.seen == 16
    for key, tensor in handoff.model.state_dict().items():
        torch.testing.assert_close(tensor, original_model[key])  # Q updates cannot train the frozen VAE
    assert all(parameter.grad is None for parameter in handoff.model.parameters())


def test_fixed_episode_noise_makes_paired_costs_repeatable():
    handoff = _handoff()
    learner = Step3QLearner(handoff, 1.0, 0.0, _config())
    learner.bank = generate_draw_bank(handoff, learner.config["ql_forward_batch_size"])
    learner._new_episode_noise()
    rows = learner.active_rows
    torch.testing.assert_close(learner._cost(handoff.X0[rows], rows), learner._cost(handoff.X0[rows], rows), rtol=0, atol=0)


def test_cellwise_forward_retains_other_missing_values(monkeypatch):
    handoff = _handoff()
    learner = Step3QLearner(handoff, 1.0, 0.0, _config(ql_mode="cellwise"))
    completed = handoff.X0.clone()
    calls = []
    def forward(values, rows, activate=False):
        assert activate
        calls.append((rows.item(), values.clone()))
        return torch.full_like(values, 0.25)
    monkeypatch.setattr(learner, "_forward", forward)
    monkeypatch.setattr(learner, "_cost", lambda values, rows: torch.zeros(len(rows)))
    learner._cellwise_sweep(completed, torch.zeros(len(learner.active_rows)), 0)
    row0 = [values[0] for row, values in calls if row == 0]
    # First action is on count only; binary, ordinal and category keep initial values.
    torch.testing.assert_close(row0[0][2:], handoff.X0[0, 2:])
    # During the next group's pass, the earlier count retains its last reconstruction.
    assert row0[1][1] == 0.25
    torch.testing.assert_close(row0[1][3:], handoff.X0[0, 3:])
    torch.testing.assert_close(completed[handoff.source_mask == 0], handoff.X0[handoff.source_mask == 0])


def test_reservoir_snapshots_are_independent_cpu_copies():
    buffer = SnapshotBuffer(2, 42)
    values = torch.ones(2, 3, requires_grad=True)
    buffer.add(values)
    with torch.no_grad():
        values.zero_()
    torch.testing.assert_close(buffer.row_values[:2], torch.ones(2, 3))
    assert not buffer.row_values.requires_grad
    for index in range(1, 20):
        buffer.add(torch.full((2, 3), float(index)))
    assert buffer.seen == 40 and buffer.size == 2
    assert buffer.row_values.device.type == "cpu"
    assert set(buffer.row_indices[:buffer.size]).issubset({0, 1})


def test_vae_replay_occurs_on_schedule_without_supervising_missing_targets(monkeypatch):
    handoff = _handoff()
    original = copy.deepcopy(handoff.model.state_dict())
    calls = []
    native_loss = handoff.model.beta_capacity_loss
    def record_targets(**kwargs):
        calls.append((kwargs["x_obs_processed"].clone(), kwargs["obs_mask"].clone()))
        return native_loss(**kwargs)
    monkeypatch.setattr(handoff.model, "beta_capacity_loss", record_targets)
    result = Step3QLearner(handoff, 1.0, 0.0, _config(ql_max_episodes=3, ql_vae_replay_interval=2)).run()
    assert [entry["vae_replayed"] for entry in result.history] == [False, True, False]
    assert result.replay_metrics[0]["episode"] == 2
    assert result.replay_metrics[0]["snapshot_rows_seen"] == 16
    assert result.snapshot_buffer.seen == 8  # new interval: two sweeps times four rows
    assert any(not torch.equal(value, original[name]) for name, value in handoff.model.state_dict().items())
    # Sampled row snapshots keep their patient-specific observed targets and masks.
    targets, masks = calls[0]
    for target, mask in zip(targets, masks):
        assert any(torch.equal(target, reference) and torch.equal(mask, source)
                   for reference, source in zip(handoff.X0, handoff.source_mask))
    assert len(result.imputation_draw_bank.draws) == 3


@pytest.mark.parametrize("overrides", [
    {"ql_mode": "unknown"}, {"ql_support_reward_weight": -0.1},
    {"ql_clinical_reward_weight": 1}, {"ql_max_episodes": 1.5},
    {"ql_q_convergence_tolerance": float("nan")},
])
def test_q_config_rejects_invalid_modes_weights_and_budgets(overrides):
    with pytest.raises(ValueError):
        validate_step3_q_config(_config(**overrides))


def test_fully_observed_data_requires_no_q_actions():
    handoff = _handoff()
    handoff = handoff._replace(source_mask=torch.zeros_like(handoff.source_mask))
    result = Step3QLearner(handoff, 1.0, 0.0, _config()).run()
    assert result.stop_reason == "no_missing_cells"
    assert not result.history and not result.q_table.values
    torch.testing.assert_close(result.completed, handoff.X0)


def test_step3_cli_exports_trained_q_results(tmp_path, monkeypatch):
    # Reuse an already trained toy VAE so this test exercises actual Q-learning
    # and artifact export without requiring the optional Lightning trainer.
    from VAEQL_plus.step3_training_and_imputation import cli

    handoff = _handoff()
    metrics = {"input_dim": 7, "latent_dim": 2, "hidden_dim1": 8, "hidden_dim2": 4,
               "n_gmm_components": 2, "num_feat_loss_metric": "MAE",
               "numeric_discount_lambda": 0.5, "epochs": 1}
    handoff = handoff._replace(training_metrics=metrics)
    (tmp_path / "metadata.json").write_text("{}", encoding="utf-8")
    training_config = tmp_path / "training.json"
    training_config.write_text(json.dumps(_config(ql_max_episodes=1)))
    cv_config = tmp_path / "cv.json"
    cv_config.write_text(json.dumps({"num_imputations": 3, "recycles": 2}))
    args = argparse.Namespace(preprocessed_dir=tmp_path, beta_summary=tmp_path / "beta.json",
                              output_dir=tmp_path / "output", training_config=training_config,
                              cv_config=cv_config, device="cpu", ql_mode="cellwise")
    monkeypatch.setattr(cli, "parse_args", lambda: args)
    monkeypatch.setattr(cli, "load_step3_inputs", lambda _: cli.Step3Inputs(
        handoff.X0.numpy(), handoff.source_mask.numpy(), handoff.feature_specs, handoff.feature_dict))
    monkeypatch.setattr(cli, "load_selected_beta_C", lambda _: (1.0, 0.0, {"best_score": 0.1}))
    monkeypatch.setattr(cli, "train_vae_and_prepare_q_handoff", lambda **kwargs: handoff)
    cli.main()
    output = args.output_dir
    saved = np.load(output / "imputations" / "completed.npy")
    obs = handoff.source_mask.numpy() == 0
    np.testing.assert_array_equal(saved[obs], handoff.X0.numpy()[obs])
    q_table = torch.load(output / "q_tables" / "q_table.pt", weights_only=False)
    assert q_table["mode"] == "cellwise" and len(q_table["values"]) > 0
    assert len(torch.load(output / "imputations" / "imputation_draws.pt", weights_only=True)) == 3
    run_config = json.loads((output / "run_config" / "config.json").read_text())
    assert run_config["q_learning"]["ql_mode"] == "cellwise"
    summary = json.loads((output / "evaluation" / "q_learning_summary.json").read_text())
    assert len(summary["episodes"]) == 1
