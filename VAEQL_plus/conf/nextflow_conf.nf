nextflow.enable.dsl=2

/*
 * `agentic_mode` selects Bedrock profiling (Step 0) or an externally prepared
 * Codex/Claude Code metadata bundle (start at Step 1). `params.executor`
 * labels the deployment target (awsbatch, ucloud, or other). Deployment
 * configs select the actual Nextflow process executor: AWS Batch for AWS,
 * local for UCloud, and a user-supplied config for other targets.
 * The deployment target does not select the profiling agent.
 *
 * AWS workers read the raw table from SSE-C S3. Step 0 passes its profile
 * manifest and feature schema to Step 1. UCloud reads the table from mounted
 * storage.
 *
 * Artifact directories are ordinary `path` outputs and therefore travel
 * between processes through Dataflow Channels. Step 1 writes a bundle containing:
 *   preprocessed_bundle/preprocessed.csv
 *   preprocessed_bundle/metadata.json
 *   preprocessed_bundle/feature_types.json
 *   preprocessed_bundle/ordered_feature_specs.json
 *   preprocessed_bundle/missingness_mask.npy
 *   preprocessed_bundle/step1_log.json
 * The feature-spec JSON is a list of {name, feat_type, base_feat} records;
 * mask columns must match the CSV columns and rows must retain the same order.
 * Step 2 emits beta/C tuning results and passes the Step 1 bundle to Step 3.
 * Step 3 trains its own VAE and sparse Q-table and exports the completed data,
 * retained draws, model, configuration, and Q-learning history.
 *
 * See README.md for launch commands for both deployments.
 */

params.run_id                 = 'local-run'
params.agentic_mode           = 'bedrock' // bedrock, codex, or claude_code
params.reference_pds          = null
params.metadata_uris          = []
params.phase1_manifest_uri    = null
params.step0_metadata_dir     = null
params.aws_region             = 'eu-central-1'
params.model_id               = 'mistral.ministral-3-8b-instruct'
params.python                 = 'python'
params.device                 = null // required CLI value: cpu or gpu
params.cv_config              = "${projectDir}/CV_beta_C_tuning_params.json"
params.training_config        = "${projectDir}/DisBetaVAE_train_val_params.json"
params.publish_dir            = "${projectDir}/runs/nextflow_outputs"

// AWS Batch is the default deployment target; profiles can select UCloud or other.
params.executor               = 'awsbatch' // deployment target: awsbatch, ucloud, or other
params.batch_queue            = 'CHANGE_ME' // placeholder here
params.missing_mechanism      = 'MAR'
params.missing_rate           = 0.20
params.step3_command          = "${params.python} -m VAEQL_plus.step3_training_and_imputation.cli"

params.step0_cpus             = 4
params.step0_memory           = '32 GB'
params.step0_time             = '12h'
params.step1_cpus             = 8
params.step1_memory           = '32 GB'
params.step1_time             = '12h'
params.step2_cpus             = 8
params.step2_memory           = '64 GB'
params.step2_time             = '48h'
params.step3_cpus             = 8
params.step3_memory           = '64 GB'
params.step3_time             = '48h'


def shell_quote(value) {
    def text = value.toString().replace("'", "'\"'\"'")
    return "'${text}'"
}


process STEP0_BEDROCK_METADATA_PROFILING {
    tag "${run_id}:step0"
    queue params.batch_queue
    cpus params.step0_cpus
    memory params.step0_memory
    time params.step0_time
    errorStrategy 'terminate'
    maxRetries 0

    input:
    tuple val(run_id), val(reference_pds), val(metadata_uris), val(phase1_manifest_uri), val(model_id)

    output:
    tuple val(run_id), val(reference_pds), path('feature_types.json'), path('metadata.json'), emit: feature_schema

    stub:
    """
    printf '{}\\n' > feature_types.json
    printf '{}\\n' > metadata.json
    """

    script:
    def metadata_args = (metadata_uris ?: []).collect { "--metadata-uri ${shell_quote(it)}" }.join(' ')
    """
    set -euo pipefail

    ${params.python} -m VAEQL_plus.step0_agentic_metadata_profiling.bedrock_profiling \
        --input-uri ${shell_quote(reference_pds)} \
        --output-uri ${shell_quote(phase1_manifest_uri)} \
        --manifest-path metadata.json \
        --feature-types-path feature_types.json \
        --region-name ${shell_quote(params.aws_region)} \
        --model-id ${shell_quote(model_id)} ${metadata_args}

    test -s feature_types.json
    test -s metadata.json
    """
}


process STEP1_PREPROCESSING {
    tag "${run_id}:step1"
    queue params.batch_queue
    cpus params.step1_cpus
    memory params.step1_memory
    time params.step1_time
    errorStrategy 'terminate'
    maxRetries 0

    input:
    tuple val(run_id), val(reference_pds), path('feature_types.json'), path('metadata.json')

    output:
    tuple val(run_id), val(reference_pds), path('preprocessed_bundle'), emit: preprocessed_artifacts

    stub:
    """
    mkdir -p preprocessed_bundle
    printf 'feature\\n' > preprocessed_bundle/preprocessed.csv
    printf '{}\\n' > preprocessed_bundle/feature_types.json
    cp metadata.json preprocessed_bundle/metadata.json
    printf '[]\\n' > preprocessed_bundle/ordered_feature_specs.json
    touch preprocessed_bundle/missingness_mask.npy
    printf '{}\\n' > preprocessed_bundle/step1_log.json
    """

    script:
    """
    set -euo pipefail
    test -s feature_types.json
    mkdir -p preprocessed_bundle

    ${params.python} -m VAEQL_plus.step1_preprocessing.cli \
        --input-csv ${shell_quote(reference_pds)} \
        --aws-region ${shell_quote(params.aws_region)} \
        --feature-types-json feature_types.json \
        --step0-metadata-json metadata.json \
        --missing-mechanism ${shell_quote(params.missing_mechanism)} \
        --missing-rate ${shell_quote(params.missing_rate)} \
        --output-dir preprocessed_bundle

    test -s preprocessed_bundle/preprocessed.csv
    test -s preprocessed_bundle/feature_types.json
    test -s preprocessed_bundle/metadata.json
    test -s preprocessed_bundle/ordered_feature_specs.json
    test -s preprocessed_bundle/missingness_mask.npy
    test -s preprocessed_bundle/step1_log.json
    """
}


process STEP2_BETA_C_TUNING {
    tag "${run_id}:step2"
    queue params.batch_queue
    cpus params.step2_cpus
    memory params.step2_memory
    time params.step2_time
    accelerator (params.device == 'gpu' ? 1 : null)
    errorStrategy 'terminate'
    maxRetries 0

    input:
    tuple val(run_id), val(reference_pds), path('preprocessed_bundle')
    path cv_config

    output:
    tuple val(run_id), val(reference_pds), path('preprocessed_bundle'), path('beta_analysis.csv'), path('best_beta_C_summary.json'), emit: tuning_artifacts

    stub:
    """
    printf 'beta,C,score\\n' > beta_analysis.csv
    printf '{}\\n' > best_beta_C_summary.json
    """

    script:
    // Step 2 consumes X0, Phi, M, and the feature schema from Step 1 directly.
    def device_env = params.device == 'cpu' ? 'CUDA_VISIBLE_DEVICES="" ' : ''
    """
    set -euo pipefail
    test -s preprocessed_bundle/preprocessed.csv
    test -s preprocessed_bundle/feature_types.json
    test -s preprocessed_bundle/ordered_feature_specs.json
    test -s preprocessed_bundle/missingness_mask.npy
    ${device_env}VAEQL_MAX_CPU_WORKERS=${task.cpus} \
    ${params.python} -m VAEQL_plus.step2_beta_C_tuning.cli \
        --preprocessed_dir preprocessed_bundle \
        --cv_config ${cv_config} \
        --results_path beta_analysis.csv \
        --summary_json best_beta_C_summary.json
    """
}


process STEP3_DRL_TRAINING {
    tag "${run_id}:step3"
    queue params.batch_queue
    cpus params.step3_cpus
    memory params.step3_memory
    time params.step3_time
    accelerator (params.device == 'gpu' ? 1 : null)
    errorStrategy 'terminate'
    maxRetries 0
    publishDir params.publish_dir, mode: 'copy', overwrite: true

    input:
    tuple val(run_id), val(reference_pds), path('preprocessed_bundle'), path('beta_analysis.csv'), path('best_beta_C_summary.json')
    path training_config
    path cv_config

    output:
    tuple val(run_id), path('final_model'), path('run_config'), path('evaluation'), path('q_tables'), path('imputations'), emit: final_artifacts

    stub:
    """
    mkdir -p final_model run_config evaluation q_tables imputations
    touch final_model/model.pt
    printf '{}\\n' > run_config/config.json
    printf '{}\\n' > evaluation/q_learning_summary.json
    touch q_tables/q_table.pt imputations/completed.npy
    """

    script:
    def torch_device = params.device == 'gpu' ? 'cuda' : 'cpu'
    """
    set -euo pipefail
    test -s beta_analysis.csv
    test -s best_beta_C_summary.json
    ${params.step3_command} \
        --device ${shell_quote(torch_device)} \
        --preprocessed-dir preprocessed_bundle \
        --beta-summary best_beta_C_summary.json \
        --training-config ${training_config} \
        --cv-config ${cv_config} \
        --output-dir .

    test -d final_model
    test -d run_config
    test -s evaluation/q_learning_summary.json
    test -s q_tables/q_table.pt
    test -s imputations/completed.npy
    """
}


workflow {
    if (!(params.device?.toString() in ['cpu', 'gpu'])) {
        error 'Select --device cpu or --device gpu to choose the workflow compute mode'
    }
    def agenticMode = params.agentic_mode?.toString()
    if (!(agenticMode in ['bedrock', 'codex', 'claude_code'])) {
        error 'Set --agentic_mode to bedrock, codex, or claude_code'
    }
    def executionTarget = params.executor?.toString()
    if (!(executionTarget in ['awsbatch', 'ucloud', 'other'])) {
        error 'Set --executor to awsbatch, ucloud, or other'
    }
    def referencePds = params.reference_pds?.toString()
    if (!referencePds) {
        error 'reference_pds is required'
    }
    def runId = params.run_id.toString()

    if (executionTarget in ['ucloud', 'other']) {
        if (!new File(referencePds).isAbsolute() || !new File(referencePds).isFile()) {
            error "The ${executionTarget} target requires reference_pds to be an absolute path to a mounted input file"
        }
    } else if (executionTarget == 'awsbatch') {
        if (!referencePds.startsWith('s3://')) {
            error 'The AWS Batch executor requires reference_pds to be an S3 URI'
        }
    }

    def featureSchema
    if (agenticMode == 'bedrock') {
        if (executionTarget != 'awsbatch') {
            error 'agentic_mode bedrock currently requires the awsbatch executor'
        }
        def manifestUri = params.phase1_manifest_uri?.toString()
        if (!manifestUri?.startsWith('s3://')) {
            error 'Set --phase1_manifest_uri to the S3 destination for the Bedrock profile'
        }
        def metadataUris = params.metadata_uris instanceof List
            ? params.metadata_uris
            : (params.metadata_uris ?: '').toString().split(',')*.trim()
        if (!metadataUris || !metadataUris.every { it.toString().startsWith('s3://') }) {
            error 'Set --metadata_uris to one or more comma-separated S3 URIs for PDS documentation'
        }
        def phase1Input = channel.value(tuple(
            runId, referencePds, metadataUris, manifestUri, params.model_id.toString()
        ))
        featureSchema = STEP0_BEDROCK_METADATA_PROFILING(phase1Input).feature_schema
    } else {
        def metadataDir = params.step0_metadata_dir?.toString()
        if (!metadataDir) {
            error "--step0_metadata_dir is required when agentic_mode is ${agenticMode}"
        }
        def schemaFile = file(metadataDir).resolve('feature_types.json')
        def metadataFile = file(metadataDir).resolve('metadata.json')
        if (!java.nio.file.Files.isRegularFile(schemaFile) ||
            !java.nio.file.Files.isRegularFile(metadataFile)) {
            error '--step0_metadata_dir must contain metadata.json and feature_types.json'
        }
        featureSchema = channel.value(tuple(runId, referencePds, schemaFile, metadataFile))
    }

    preprocessed = STEP1_PREPROCESSING(featureSchema)

    cv_config = channel.value(file(params.cv_config, checkIfExists: true))
    tuning = STEP2_BETA_C_TUNING(preprocessed, cv_config)

    training_config = channel.value(file(params.training_config, checkIfExists: true))
    STEP3_DRL_TRAINING(tuning, training_config, cv_config)
}
