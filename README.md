# VAEQL-plus Imputation

Research code for mixed-type tabular data imputation with a disentangled $\beta$-VAE
and Q-learning-oriented reconstruction pipeline.

We will run VAEQL-plus separately on four Project Data Sphere (PDS) extracts
from the Vitamin D and Omega-3 Trial (VITAL). The two NEJM trial releases and
two knee pain extracts share a parent cohort of
**N = 25,871 participants**. [VITAL trial report](https://www.nejm.org/doi/full/10.1056/NEJMoa1809944)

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
- feature profiling through Amazon Bedrock on AWS Batch or through local Codex,
  followed by CPU or GPU runs of the imputation pipeline;
- research notes and baseline papers for comparison against VAE, GAN, and
  reinforcement-learning imputation methods.

## Planned VITAL Imputation Study

Both NEJM releases cover the full VITAL cohort. The knee pain extracts cover
subsets of that cohort.

| Extract | PDS source file | Rows | Data dictionary file | Auxiliary row metadata file |
| --- | --- | ---: | --- | --- |
| NEJM 2019 trial release | `VITAL_trial_NEJM_2019.xlsx` | 25,871 | `VITAL_data_dictionary_2023_1.docx` | None supplied |
| NEJM 2022 trial release | `VITAL_trial_NEJM_2022.sas7bdat` | 25,871 | `VITAL_data_dictionary_2023_1.docx` | `PDS_DATA_PROFILE_CREATED_VITAL_trial_NEJM_2022.xlsx` |
| Knee pain, November 2023 | `vitalkneepain111623.sas7bdat` | 1,398 | `VITAL_data_dictionary_2023_1.docx` | None supplied |
| Knee pain, January 2025 | `vitalkneepain012725.sas7bdat` | 1,398 | `VITAL_data_dictionary_2025_1.docx` | None supplied |

The MacFarlane paper is linked for readers' reference on the knee pain
measures. Do not provide it to the Step 0 feature-profiling agent as an input
document.
[VITAL knee pain study](https://pubmed.ncbi.nlm.nih.gov/32583982/)

Prepare one modeling CSV per extract and keep its original file stem. The
supplied aggregate row metadata covers only the 2022 trial release. Omit
participant identifiers such as `Subject_ID` and `newid`. Turn documented
missing codes into empty cells and recode numeric binary features to `0` and
`1` for Step 1. Check that the CSV's category labels match the reviewed schema.
Use a separate Step 0 bundle and run output directory for each CSV.

## Repository Layout

```text
VAEQL_plus/                         main package
VAEQL_plus/beta_DVAE/               $\beta$-VAE model, training wrapper, and notes
VAEQL_plus/conf/                    model parameters, feature types, and Nextflow profiles
VAEQL_plus/conf/nextflow_conf.nf    AWS Batch Steps 0–3 and UCloud/Other on-premise training Steps 1–3
VAEQL_plus/step0_agentic_metadata_profiling/
                                     feature profiling through Bedrock or local Codex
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

**Current research workflow.** We use the Codex CLI with GPT-6 Luna-max for Step 0
feature profiling. This sends the supplied column summary and approved metadata
evidence to Codex, so use this path only for publicly accessible/non-sensitive metadata.

**Alternative SLM pipeline.** The repository also provides compact, open-weight
SLM profiling through AWS Batch and Bedrock as an experimental evaluation path.
This lets us assess SLM-based Step 0 profiling, but it is not the intended
hospital deployment architecture. In real-world clinical settings, the SLM
should run within each medical facility's isolated LAN, with profiling and
sensitive metadata kept inside that silo.

To run the current Codex workflow, use `codex login` on your workstation and
select **Sign in with ChatGPT**. Select GPT-6 Luna-max in Codex, or pass its
available model identifier with `--model-id`. Supply the modeling CSV with
`--input-path` and each approved PDS metadata file with a repeated `--document`
option. The command saves the profiling manifest and preprocessing schema in
`metadata/phase1/`.
[Codex authentication](https://learn.chatgpt.com/docs/auth)

```bash
python -m VAEQL_plus.step0_agentic_metadata_profiling.codex_profiling \
  --input-path data/clinical_table.csv \
  --document metadata/clinical_data_dictionary.pdf \
  --document metadata/variable_coding_guide.xlsx \
  --output-dir metadata/phase1
```

Review the proposed model types, evidence, code mappings, and confidence scores in
`metadata/phase1/metadata.json` before preprocessing. Step 1 reads only
`metadata/phase1/feature_types.json`, which must list every raw column exactly once.
The command extracts PDF text, column dictionary tables, and spreadsheet cells.
Convert scanned pages to text before supplying them.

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

### 1. Preprocess the raw table

Run the Step 1 CLI on a CSV whose headers match `all_feats`. It writes the
aligned `preprocessed.csv` matrix, `missingness_mask.npy`, a copy of Step 0's
`feature_types.json`, and the generated `ordered_feature_specs.json` consumed
by Steps 2 and 3. It also writes `step1_log.json` with the row and column
counts, missingness-mask counts, and output destination. The selected
mechanism and rate control the synthetic amputation performed during
preprocessing.

```bash
python -m VAEQL_plus.step1_preprocessing.cli \
  --input-csv data/clinical_table.csv \
  --feature-types-json metadata/phase1/feature_types.json \
  --missing-mechanism MAR \
  --missing-rate 0.20 \
  --output-dir results/preprocessed
```

For standalone runs, choose exactly one destination: `--output-dir` for a local
directory or `--output-uri s3://bucket/prefix` to upload the bundle files
to an SSE-C-protected S3 prefix. S3 input or output requires `--aws-region` and
the configured SSE-C customer key. Nextflow uses `--output-dir` inside its task
workspace and manages publication of that output bundle.

### 2. Tune beta and C with cross-validation

```bash
python -m VAEQL_plus.step2_beta_C_tuning.cli \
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
by default; configure `beta_linear_points` and `fixed_C` in the CV JSON to change
the grid or fixed capacity. Use separate `--results_path` and `--summary_json`
paths for this run, such as `results/step2/beta_only_linear.csv` and
`results/step2/best_beta_only_summary.json`. The default `beta_c_halving` mode
remains unchanged.

### 3. Train the selected VAE and run Q-learning

```bash
python -m VAEQL_plus.step3_training_and_imputation.cli \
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
`results/step3/`. Its `run_config/config.json` records the Step 0 profile,
Step 1 preprocessing settings, Step 2 CV configuration and summary, Step 3
training settings, and relative paths to the imputation outputs. Each command
supports `--help` for its available options. If that output already contains
Step 3 artifacts, the next run is written to the next `run_NNN` subdirectory.

Step 3 consumes the Step 1 bundle and Step 2's selected beta/C pair. It trains
the VAE, retains the multiple imputation draws, and refines their soft aggregate
with a sparse Q-table. Run it with:

```bash
python -m VAEQL_plus.step3_training_and_imputation.cli \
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

The Gumbel-Softmax temperature starts at 1.0 and is annealed to a floor of
0.5, matching the range used in the original paper's VAE experiments
([Jang et al., *Categorical Reparameterization with Gumbel-Softmax*](https://arxiv.org/abs/1611.01144)).
This implementation applies its exponential schedule per training epoch.

`VAEQL_plus/conf/DisBetaVAE_train_val_params.json` supplies the settings; an
alternative JSON can be passed with `--training-config`. The main Q settings are:

| Setting | Default | Meaning |
| --- | --- | --- |
| `ql_mode` | `batch` | Train a separate Q-table for each mode. |
| `ql_observed_reward_weight` | 1 | Weight of native VAE reconstruction cost on observed groups. |
| `ql_support_reward_weight` | 0.5 | Weight of the bounded draw-range penalty; set to 0 to disable it. |
| `ql_clinical_reward_weight` | 0 | Optional prespecified clinical-relation penalty. |
| `ql_global_reward_weight` | 0.25 | Weight of rewards from other rows that have missing cells. |
| `ql_max_episodes`, `ql_max_time_steps` | 100, 1000 | Episode and sweep limits. |
| `ql_epsilon_start`, `ql_epsilon_end`, `ql_epsilon_decay` | 1.0, 0.1, 0.995 | Epsilon decays multiplicatively once after each complete outer sweep, with a floor at `ql_epsilon_end`. In cellwise mode, all group actions within a sweep use the same epsilon. |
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

## Nextflow CPU and GPU runs

Use `--device cpu` or `--device gpu` to select the compute mode for Steps 2
and 3. Step 1 preprocesses on CPU. The examples default to MAR with an
amputation rate of 0.20. Override these with `--missing_mechanism` and
`--missing_rate`.
`--executor` identifies the deployment target: `awsbatch`, `ucloud`, or
`other`. The AWS config selects Nextflow's `awsbatch` executor, and the UCloud
config selects its `local` executor. For `other`, provide a Nextflow config
that selects the actual executor for that environment.

### AWS Batch with Bedrock profiling

AWS Batch runs Steps 0–3. The Step 0 worker calls Bedrock Converse with
Ministral 3 8B, an example of an open-weight, token-efficient language model
(model ID `mistral.ministral-3-8b-instruct`), in `eu-central-1`. Its request
contains the supplied documentation and column summaries. Bedrock runs the
model, so the Step 0 worker needs no GPU. Specify another Bedrock model ID
with `--model_id` if needed. [AWS Ministral 3 8B model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-mistral-ai-ministral-3-8b.html)

Use an AWS Batch job definition with the project image and a job role that
can access the S3 paths and invoke the Bedrock model with
`bedrock:InvokeModel`. Leave GPU allocation to Nextflow. Set
`VAEQL_S3_SSE_CUSTOMER_KEY_B64` through the job definition's secret injection.
Enable SSE-C manually on the PDS bucket if it is blocked by default. Steps 0
and 1 read the raw CSV separately with SSE-C. Step 0 writes `metadata.json`
in its work directory and archives the same review record at the configured
SSE-C destination. It passes `feature_types.json` to Step 1.
Use private, encrypted S3 storage for the Nextflow work directory and
published outputs, which can contain processed data.
[AWS Batch secret injection](https://docs.aws.amazon.com/batch/latest/userguide/specifying-sensitive-data.html),
[AWS SSE-C FAQ](https://docs.aws.amazon.com/AmazonS3/latest/userguide/default-s3-c-encryption-setting-faq.html)

**AWS Batch GPU:**

```bash
nextflow run VAEQL_plus/conf/nextflow_conf.nf -c VAEQL_plus/conf/nextflow_aws.conf \
  -work-dir s3://YOUR_BUCKET/nextflow-work \
  --device gpu \
  --agentic_mode bedrock \
  --batch_queue YOUR_GPU_BATCH_QUEUE \
  --batch_job_definition YOUR_BATCH_JOB_DEFINITION \
  --reference_pds s3://YOUR_BUCKET/raw/trial.csv \
  --metadata_uris 's3://YOUR_BUCKET/metadata/clinical_data_dictionary.pdf,s3://YOUR_BUCKET/metadata/variable_coding_guide.xlsx' \
  --phase1_manifest_uri s3://YOUR_BUCKET/metadata/trial/metadata.json \
  --publish_dir s3://YOUR_BUCKET/runs/trial-gpu
```

**AWS Batch CPU:**

```bash
nextflow run VAEQL_plus/conf/nextflow_conf.nf \
  -c VAEQL_plus/conf/nextflow_aws.conf \
  -work-dir s3://YOUR_BUCKET/nextflow-work \
  --device cpu \
  --agentic_mode bedrock \
  --batch_queue YOUR_CPU_BATCH_QUEUE \
  --batch_job_definition YOUR_BATCH_JOB_DEFINITION \
  --reference_pds s3://YOUR_BUCKET/raw/trial.csv \
  --metadata_uris 's3://YOUR_BUCKET/metadata/clinical_data_dictionary.pdf,s3://YOUR_BUCKET/metadata/variable_coding_guide.xlsx' \
  --phase1_manifest_uri s3://YOUR_BUCKET/metadata/trial/metadata.json \
  --publish_dir s3://YOUR_BUCKET/runs/trial-cpu
```

### UCloud with externally prepared profiling metadata

Run Step 0 on your workstation using Codex or Claude Code, review `metadata.json`,
and upload the reviewed `feature_types.json` to UCloud storage.
Select `--agentic_mode codex` or `--agentic_mode claude_code` according to
which tool prepared the schema. Both modes require `--step0_metadata_dir` to
point to the directory containing `feature_types.json`. Nextflow starts at Step 1. Start
Nextflow from an allocated UCloud Terminal job with the project and raw CSV
mounted under `/work`. The `ucloud` target maps to Nextflow's local executor
for Steps 1–3. Use writable mounted storage for `-work-dir` and `--publish_dir`.
Activate the project Python environment before launching Nextflow.
[UCloud Terminal guide](https://docs.cloud.sdu.dk/Apps/terminal.html)

**UCloud GPU** (select a GPU machine; use Nextflow 26.10 or newer for local GPU
allocation, as described in the [local executor GPU
documentation](https://docs.seqera.io/nextflow/reference/executor/local)):

```bash
cd /work/YOUR_PROJECT
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
nextflow run VAEQL_plus/conf/nextflow_conf.nf -c VAEQL_plus/conf/nextflow_ucloud.conf \
  -work-dir /work/YOUR_PROJECT/runs/nextflow_work \
  --device gpu \
  --agentic_mode codex \
  --publish_dir /work/YOUR_PROJECT/runs/nextflow_outputs \
  --reference_pds /work/YOUR_PROJECT/trial.csv \
  --step0_metadata_dir /work/YOUR_PROJECT/metadata/phase1
```

**UCloud CPU** (select a CPU machine):

```bash
cd /work/YOUR_PROJECT
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
nextflow run VAEQL_plus/conf/nextflow_conf.nf -c VAEQL_plus/conf/nextflow_ucloud.conf \
  -work-dir /work/YOUR_PROJECT/runs/nextflow_work \
  --device cpu \
  --agentic_mode codex \
  --publish_dir /work/YOUR_PROJECT/runs/nextflow_outputs \
  --reference_pds /work/YOUR_PROJECT/trial.csv \
  --step0_metadata_dir /work/YOUR_PROJECT/metadata/phase1
```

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
