# Selected instructions from Open AI DeepResearch Plugin to what the Codex Agent shall execute during the next steps

## Following the commit `8b37a73`

### Issue 1 (4/4 SOLVED):
Summary title: Component-wise GMM posterior sampling and differentiable categorical reconstruction.

A crucial and indefensible caveat of the `Dis-$\beta$-VAEQL` algorithm: <br>
`The current encoder computes component-specific means and variances, but then appears to aggregate them into **a single posterior moment** before sampling. That is convenient computationally, but it is not the same thing as correctly sampling from a Gaussian mixture posterior, because mixture variance includes both within-component and between-component terms. This does not make the method unusable, but it is exactly the kind of issue a careful reviewer will notice. I would treat it as one of the first items to tighten before submission.`

#### TODOs:
a. Address the first caveat in my current code, especially under `VAEQL_plus/beta_DVAE/torch_nn.py`. This is the foremost and an urgent issue before training the algorithm on PDS clinical datasets <b>(SOLVED)</b>.

b. Additionally, please use a Gumbel Softmax activation during decoding to enable reconstruction gradients to backpropagate through the categorical sample into `posterior_k_logits` <b>(SOLVED)</b>.

c. Additionally, ensure the monotonicity of the unary-encoded logits and activated probabilities for the values of each ordinal feature. Avoid using explicit ad-hoc cumulative function post-activation <b>(SOLVED)</b>.

d. Add SMOKE-TESTING for the aforementioned <b>a, b, c</b> fixes <b>(SOLVED)</b>.

### Issue 2 (1/4 SOLVED):
Summary title: Hybrid type-aware reconstruction objective and two-phase DRL interface.

Another crucial yet defensible caveat of the `Dis-$\beta$-VAEQL` algorithm: <br>
`The repository uses a hybrid type-aware reconstruction objective, but is not fully
likelihood-native in the same sense as HI-VAE. The numeric, positive-real, and count
features rely on transformed-space reconstruction surrogates, while binary, categorical,
and ordinal features use likelihood-equivalent grouped losses/heads. That makes the method scientifically defensible if described honestly as a hybrid type-aware reconstruction objective, but it should not be overstated as already implementing the full heterogeneous likelihood machinery of HI-VAE.`

#### TODOs:
a. We should keep the current norm of my code since it is not supposed to be `HIVAE` plus Q-learning, and my current hybrid type-aware reconstruction objective for heterogeneous feature types is defensible. Modify the comments to clarify my method <b>(SOLVED)</b>.

b. Formalize and, if needed, restructure the existing halving search for $(\beta, C)$ in `VAEQL_plus/step2_beta_C_tuning` as the seamless pre-training fine-tuning stage between Step 0 (feature-type assignment using an open-weight, token-efficient language model such as Ministral 3 8B), Step 2 (type-aware preprocessing), and Step 3 ($\beta$-DVAE and Q-learning training). Before requesting a code restructure, provide a clear LaTeX pseudo-algorithm block in `VAEQL_plus/step2_beta_C_tuning/codex_pseudo_code.tex` that defines the inputs, corner candidates, cross-validation score, epoch budgets, convergence rule, selected-parameter summary output, and failure behavior. Step 2 does not export a final model checkpoint; Step 3 trains its own model from the selected $\beta$ and $C$. Use that pseudo-algorithm as the implementation contract for the refactor rather than relying on an informal description. <b>(TODO)</b>

c. Complete and validate the Step 0 scaffold under
`VAEQL_plus/step0_agentic_metadata_profiling` as an AWS Batch worker calling
Bedrock Converse with an open-weight, token-efficient language model such as
Ministral 3 8B (`mistral.ministral-3-8b-instruct`). UCloud receives a
metadata bundle prepared separately by the local Codex CLI. The Batch job
reads the raw PDS input and an explicit allowlist of approved metadata files
from SSE-C-protected S3
using the Base64-encoded 32-byte customer key. It shall build a sanitized Pandas metadata summary of the raw table and combine it with the approved non-raw metadata bundle for SLM profiling. The SLM shall return feature profiles, and the job shall write a versioned manifest containing the required mappings, missing-value codes, evidence, and, where available, provenance URIs or DOIs.

d. Add a smaller HIVAE-style likelihood-native ablation if time permits <b>(TODO)</b>. Here, likelihood-native means that each decoder head outputs feature-family distribution parameters and trains with negative log-likelihood on the corresponding scale. For example, an explicit Poisson count head would output a positive rate `lambda(z)` and optimize `-log Poisson(x; lambda(z))`, while an explicit log-normal positive-continuous head would output `mu(z)` and positive `sigma(z)` and optimize `-log LogNormal(x; mu(z), sigma(z))`. This differs from the current transformed-space approach, where count and positive-continuous features are reconstructed as processed common-space values rather than explicit Poisson/log-normal decoder likelihoods.

e. Implement Phase 2 as a GPU-based DRL training job that conducts halving grid search for $\beta$ and $C$, pulls only the validated, versioned Phase 1 structured dataset from S3, and writes the final DRL agent, run configuration (including the applied hyperparameters), and evaluation statistics back to S3 <b>(TODO)</b>. The job must fail closed when the Phase 1 dataset, metadata manifest, or human-review status is missing.

f. Add an end-to-end smoke workflow for the Phase 1-to-Phase 2 handoff using a tiny synthetic dataset and local fake S3/Batch clients <b>(TODO)</b>. The test should verify that annotation output is versioned, the compiled `FeatureTypeDict` is preserved, and the DRL training job consumes the same dataset manifest.

### Issue 3 (0/3 SOLVED):
Summary title: Primary transformed-space metrics with secondary raw-scale interpretability checks.

Research-mode recommendation: do not completely omit reverse transformation, but use it in a limited and clearly scoped way. The primary benchmark should remain in processed/transformed space because this is the modeling and Q-learning action space. Raw-scale reverse-transformed metrics should be reported only as secondary interpretability checks for selected clinically meaningful variables.

#### TODOs:
a. Add evaluation support for a two-tier metric report <b>(TODO)</b>.

| Family | Metric |
| --- | --- |
| continuous | transformed MAE/RMSE |
| positive continuous | transformed MAE/RMSE |
| count | log1p-z-score-space MAE/RMSE |
| binary | AUROC, F1 |
| categorical | macro-F1 |
| ordinal | ordinal MAE / weighted kappa |

This keeps the primary benchmark aligned with the transformed modeling/Q-learning space while using reverse transformation only for limited interpretability checks.

b. Add a small manuscript-facing secondary raw-scale table for clinically important variables only <b>(TODO)</b>. Candidate variables include `age, BMI, baseline lab values, ECOG, tumor burden, selected blood counts, and selected treatment-history counts`. This table should help readers interpret whether a transformed-space error such as standardized `RMSE = 0.42` is clinically meaningful, without requiring raw-scale metrics for every feature.

c. Add inverse transformation only for the selected clinically important variables used by TODO `b` <b>(TODO)</b>. This should support demonstration and manuscript interpretability, not become the default metric path for every feature. The implementation should recover raw-scale values for the chosen variables before computing the secondary raw-scale table.
