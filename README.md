# VAEQL-plus Imputation

Research code for mixed-type tabular data imputation with a disentangled $\beta$-VAE
and Q-learning-oriented reconstruction pipeline.

This repository is an active research prototype. I intend to develop it toward a
future medical-related CS/ML conference publication.

## Overview

`VAEQL_plus` explores imputation for heterogeneous tabular data with:

- type-aware preprocessing for continuous, positive-continuous, count, binary,
  categorical, and ordinal features;
- a Gaussian-mixture disentangled $\beta$-VAE core;
- mask-conditioned encoder and decoder inspired by the ED Ind. variant of
  [Collier, Nazabal, and Williams, *VAEs in the Presence of Missing Data*](https://arxiv.org/pdf/2006.05301):
  the encoder concatenates feature-aware filled data with the observed-value indicator,
  and the decoder concatenates that indicator with a hidden representation computed from $z$;
  the GMM prior and $\beta$-capacity objective remain specific to this project;
- grouped reconstruction losses for expanded categorical and ordinal features;
- monotone cumulative ordinal reconstruction logits;
- a preliminary two-phase AWS Batch workflow: Ministral 8B annotation on GPU,
  encrypted S3 structured-dataset handoff, and GPU DRL training with the final
  model and evaluation statistics saved to S3;
- research notes and baseline papers for comparison against VAE, GAN, and
  reinforcement-learning imputation methods.

## Repository Layout

```text
VAEQL_plus/                         main package
VAEQL_plus/beta_DVAE/               $\beta$-VAE model, training wrapper, and notes
VAEQL_plus/conf/                    model parameters, feature types, and Nextflow profiles
VAEQL_plus/conf/nextflow_conf.nf    preliminary Step 0-to-Step 3 workflow
VAEQL_plus/step0_SLM_metadata_profiling/
                                     Ministral 8B feature-type profiling scaffold
VAEQL_plus/step1_preprocessing/     feature preprocessing utilities, CSV CLI, and specification
VAEQL_plus/step2_beta_C_tuning/     $\beta$/C tuning entry points and pseudo-algorithm
VAEQL_plus/step3_training_and_imputation/
                                     VAE training, tabular Q-learning and snapshot replay
VAEQL_plus/util/                    AWS Batch/S3 interfaces and shared utilities
VAEQL_plus/tests/                   AWS, Step 0, import, and neural-network tests
baseline_papers/                    reference papers
Codex_drafts/                       development prompts and research drafts
drafts_private/                     ignored private research plans
AWS_dev_notes.md                    infrastructure and data-governance notes
VAEQL_plus/research_todos.md        active research roadmap
pytest.ini                          test discovery and pytest configuration
ml_env_gpu.yml                      Conda environment specification
```

## End-to-End Command-Line Run

The example below starts with agent-assisted feature typing, then creates the
Step 1 preprocessing bundle, tunes beta and C in Step 2, and runs VAE training
and Q-learning in Step 3. Replace the example paths with your files. The PDF
and XLSX names below are placeholders; the agent command requires real files
at those paths. Run the Python commands in the Conda environment described in
Setup; Step 2 imports Lightning, which is included in `ml_env_gpu.yml`.

```bash
conda env create -f ml_env_gpu.yml
conda activate ml_env_gpu
mkdir -p metadata data results/step2
```

### 0. Identify feature types from documentation

Place the dataset documentation at `metadata/clinical_data_dictionary.pdf` and
`metadata/variable_coding_guide.xlsx`. Ask the Codex command-line agent to map
the documented columns into the schema expected by the preprocessor. The model
name shown is GPT-6 Luna-max; use the corresponding model slug enabled for your
Codex CLI account if its registered spelling differs.

```bash
codex exec --model gpt-6-luna-max --sandbox workspace-write --cd . <<'PROMPT'
Read `metadata/clinical_data_dictionary.pdf` and
`metadata/variable_coding_guide.xlsx`. Use only these documentation files to
classify every raw dataset column into `real_val_feats`,
`pos_real_val_feats`, `count_feats`, `ord_feats`, `bi_feats`, or `cat_feats`.
Preserve column names exactly. For ordinal features, record the number of
ordered levels; for binary and categorical features, record the documented
category labels as strings.

Write a valid VAEQL_plus FeaturesTypeDict JSON schema to
`metadata/feature_types.json` with `all_feats`, `real_val_feats`,
`pos_real_val_feats`, `count_feats`, `ord_feats`, `bi_feats`, and `cat_feats`.
Do not inspect patient-level data or guess undocumented types. Report any
unresolved columns in your response so they can be reviewed before
preprocessing.
PROMPT
```

Review `metadata/feature_types.json` before running preprocessing. It must list
every raw column exactly once across the feature families. For example:

```json
{
  "all_feats": ["age", "lab_value", "visit_count", "severity", "sex", "ward"],
  "real_val_feats": ["age"],
  "pos_real_val_feats": ["lab_value"],
  "count_feats": ["visit_count"],
  "ord_feats": {"severity": 4},
  "bi_feats": {"sex": ["female", "male"]},
  "cat_feats": {"ward": ["A", "B", "C"]}
}
```

The repository's separate AWS Step 0 profiling scaffold currently uses
Ministral on AWS Batch. The Codex command above is a local, documentation-based
alternative for preparing the same feature schema.

### 1. Preprocess the raw table

Run the Step 1 CLI on a CSV whose headers match `all_feats`. It writes the
aligned `preprocessed.csv` matrix, `missingness_mask.npy`, `feature_dict.json`,
and `ordered_feature_specs.json` consumed by Steps 2 and 3. The selected
mechanism and rate control the synthetic amputation performed during
preprocessing.

```bash
python -m VAEQL_plus.step1_preprocessing.cli \
  --input-csv data/clinical_table.csv \
  --feature-types-json metadata/feature_types.json \
  --missing-mechanism MAR \
  --missing-rate 0.20 \
  --output-dir results/preprocessed
```

### 2. Tune beta and C with cross-validation

```bash
python -m VAEQL_plus.step2_beta_C_tuning.fine_tuner \
  --preprocessed_dir results/preprocessed \
  --cv_config VAEQL_plus/conf/CV_beta_C_tuning_params.json \
  --results_path results/step2/beta_C_halving.csv \
  --summary_json results/step2/best_beta_C_summary.json
```

The default CV configuration uses five folds and ten imputation draws. Adjust
the JSON configuration for the dataset and available compute before launching
the search.

For the beta-only experiment with $C=0$, add
`--search-mode beta_only_linear`. It evaluates 25 equally spaced beta values
by default; configure `beta_grid_points` and `fixed_C` in the CV JSON to change
the grid or fixed capacity. Use separate `--results_path` and `--summary_json`
paths for this run, such as `results/step2/beta_only_linear.csv` and
`results/step2/best_beta_only_summary.json`. The default `beta_c_halving` mode
remains unchanged.

### 3. Train the selected VAE and run Q-learning

```bash
python -m VAEQL_plus.step3_training_and_imputation.prototype \
  --preprocessed-dir results/preprocessed \
  --beta-summary results/step2/best_beta_C_summary.json \
  --output-dir results/step3 \
  --training-config VAEQL_plus/conf/DisBetaVAE_train_val_params.json \
  --cv-config VAEQL_plus/conf/CV_beta_C_tuning_params.json \
  --device auto \
  --ql-mode batch
```

Use `--ql-mode cellwise` to run the alternative mode, preferably with a
separate output directory. Step 3 writes the trained model, Q-table,
imputation draws, completed matrix, and run summaries under
`results/step3/`. Each command supports `--help` for its available options.

Step 3 consumes the Step 1 bundle and Step 2's selected beta/C pair. It trains
the VAE, retains the multiple imputation draws, and refines their soft aggregate
with a sparse Q-table. Run it with:

```bash
python -m VAEQL_plus.step3_training_and_imputation.prototype \
  --preprocessed-dir preprocessed_bundle \
  --beta-summary best_beta_C_summary.json \
  --output-dir step3_results \
  --ql-mode batch
```

Use a separate output directory and `--ql-mode cellwise` to train the other
mode. In `batch` mode, the policy chooses all missing coordinates in a row
from the same state and updates their Q entries together. In `cellwise` mode,
it visits original feature groups in schema order and updates each group's Q
entries before choosing its next action. Other missing values retain their
current values during that group's VAE pass. Both modes use one VAE imputation
cycle per transition, followed by reconstruction evaluation on the resulting
completion. Ordinal groups use PAVA pooling and categorical groups use Euclidean
simplex projection. Observed cells remain fixed in both modes.

`VAEQL_plus/conf/DisBetaVAE_train_val_params.json` supplies the settings; an
alternative JSON can be passed with `--training-config`. The main Q settings are:

| Setting | Default | Meaning |
| --- | --- | --- |
| `ql_mode` | `batch` | Train a separate Q-table for each mode. |
| `ql_observed_reward_weight` | 1 | Weight of native VAE reconstruction cost on observed groups. |
| `ql_support_reward_weight` | 0 | Optional bounded penalty outside the retained draws' ranges. |
| `ql_clinical_reward_weight` | 0 | Optional prespecified clinical-relation penalty. |
| `ql_global_reward_weight` | 0.25 | Weight of rewards from other rows that have missing cells. |
| `ql_max_episodes`, `ql_max_time_steps` | 100, 1000 | Episode and sweep limits. |
| `ql_epsilon_decay_unit` | `sweep` | A sweep is one complete outer time step across active rows and all missing groups. Batch applies groups jointly; cellwise visits them sequentially within that same sweep. Exploration decays once afterward; `episode` decays once after the episode. |
| `ql_q_convergence_tolerance` | 0.001 | Absolute episode change in Q values; checked at the exploration floor between replay updates. |
| `ql_vae_snapshot_interval` | 10 | Sweeps between captures; each captured matrix contributes patient-row entries to the reservoir. |
| `replay_buffer_size` | 256000 | Maximum patient-row snapshots retained; equivalent to 2,000 minibatches at `vae_batch_size=128` if traversing the full buffer. Each replay epoch samples a dataset-sized set uniformly from it. |
| `ql_vae_replay_interval`, `ql_vae_replay_epochs` | 10, 10 | Completed episodes between VAE updates, and epochs per update. |
| `ql_forward_batch_size`, `ql_random_seed` | 128, 42 | Forward-pass chunk size and policy/noise seed. |

The observed numeric cost uses the VAE's discounted MAE by default, without the
holdout helper's extra division by ten. The support penalty uses the population
standard deviation of the retained draws, floored at `1e-6`, and averages within
each original feature before averaging across features. The VAE weights,
temperature and support intervals stay fixed between replay updates. Paired
costs reuse each patient's Gaussian and Gumbel noise within an episode.

Clinical penalties require explicit `ql_clinical_rules`; the code does not infer
clinical thresholds from the data. Each rule declares `space: "processed"`, a
mapping of feature-column names to `coefficients`, an `intercept` (default zero),
and a positive `scale`. It evaluates
`h(x) = intercept + sum(coefficient * value) <= 0`. Optional `context` predicates
(`min`, `max`, `values`) apply only to observed labels, such as available age,
gender or study-group indicators. Relations contribute only when they involve
an originally missing variable. Translate raw-unit clinical limits using the
fitted preprocessing transformations before supplying them.

Replay stores individual patient-row snapshots in a reservoir, rather than
retaining full dataset matrices. Each entry keeps its patient-row index so replay
uses the corresponding fixed mask and observed targets. Each replay epoch draws
a dataset-sized sample uniformly from the full buffer; reconstruction targets
come from the original observed values, while type-1/2 entries supply input
context only. After replay, the code refreshes the joint imputation draws and
their references and retains Q as a warm start.

The CLI exports the trained VAE in `final_model/`, the sparse table and remaining
snapshots in `q_tables/`, run settings in `run_config/`, episode/replay summaries
in `evaluation/`, and completed data, retained joint draws and the stationary
source mask in `imputations/`. The Nextflow workflow passes the preprocessing
bundle to this entry point directly.

## Setup

Create the Conda environment:

```bash
conda env create -f ml_env_gpu.yml
conda activate ml_env_gpu
```

Run the smoke tests:

```bash
pytest
pytest VAEQL_plus/tests/nn_smoke_tests.py -q
```

## Notes

- The code is research software, not a clinical decision-support tool.
- Some datasets and generated artifacts are archived for development history;
  review data-use constraints before making any derived data public.
- The current method should be described as a hybrid type-aware reconstruction
  objective, not as a fully likelihood-native HI-VAE implementation.
- Reference Link for pipeline integration of AWS Batch, AWS S3 and Nextflow: <a>https://aws.amazon.com/blogs/hpc/optimize-nextflow-workflows-on-aws-batch-with-mountpoint-for-amazon-s3/</a>
- Reference Link for setting up AWS Batch HPC environment: <a>https://docs.aws.amazon.com/batch/latest/userguide/get-set-up-for-aws-batch.html</a>
- Installation guide of Nextflow at an on-premise server: <a>https://docs.seqera.io/nextflow/install</a>

## License

See `LICENSE`.
