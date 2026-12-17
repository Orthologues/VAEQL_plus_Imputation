#########################################################
# Author: Jiawei Zhao
# Email1: jiz@sdu.dk
# Email2: jwz.student.bmc.lu@gmail.com
# Date: 2026-08-02
# Description: Boilerplate tests for AWS Batch Step 0 feature profiling.
# Development: Mainly written with GPT-5.6 Luna-XHigh on Codex, with Jiawei Zhao's human
# review and revisions. Human review of the profiling output remains necessary.
#########################################################
"""Step 0 output examples.

``feature_types.json`` is the preprocessing schema consumed by Step 1::

    {
      "all_feats": ["age"],
      "real_val_feats": ["age"],
      "pos_real_val_feats": [],
      "count_feats": [],
      "ord_feats": {},
      "bi_feats": {},
      "cat_feats": {}
    }

``metadata.json`` retains the profiling model and evidence for human review::

    {
      "source_s3_uri": "s3://pds/raw/trial.csv",
      "source_reference": "s3://pds/raw/trial.csv",
      "model_id": "provider.model-id",
      "profiling_backend": "bedrock",
      "profile_status": "pending_human_review",
      "human_review_required": true,
      "classification_confidence_threshold": 0.8,
      "metadata_s3_uris": ["s3://pds/dictionary.pdf"],
      "schema_summary": {
        "source_file": "trial.csv",
        "summary_library": "pandas",
        "sampled_rows": 2,
        "features": [{
          "source_feature": "age",
          "pandas_dtype": "int64",
          "sampled_non_missing": 2,
          "sampled_missing": 0,
          "sampled_unique": 2,
          "numeric_parse_rate": 1.0
        }]
      },
      "features": [{
        "source_feature": "age",
        "inferred_type": "continuous",
        "num_levels": null,
        "categories": null,
        "raw_to_canonical": null,
        "missing_value_codes": [],
        "evidence": "The dictionary defines age as a numerical measurement.",
        "confidence": 0.9,
        "confidence_review_required": false
      }],
      "feature_types": {"all_feats": ["age"], "real_val_feats": ["age"],
        "pos_real_val_feats": [], "count_feats": [], "ord_feats": {},
        "bi_feats": {}, "cat_feats": {}}
    }
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from VAEQL_plus.step0_agentic_metadata_profiling.bedrock_profiling import (
    DEFAULT_MODEL_ID,
    BedrockFeatureTypeProfiler,
    BedrockMetadataProfiler,
    submit_feature_type_profiling_job,
)
from VAEQL_plus.step0_agentic_metadata_profiling.codex_profiling import profile_with_codex
from VAEQL_plus.util.AWS_Batch_interface import SSE_CUSTOMER_KEY_ENV_VAR, AWS_Batch_Interface


class FakeBatchClient:
    def __init__(self) -> None:
        self.submitted: dict = {}

    def submit_job(self, **request):
        self.submitted = request
        return {"jobId": "step0-job"}


def test_summarize_csv_without_raw_value_examples(tmp_path) -> None:
    source = tmp_path / "trial.csv"
    source.write_text("age,ecog\n61,1\n62,2\n", encoding="utf-8")

    summary = BedrockMetadataProfiler.summarize_raw_data_with_pandas(source)

    assert summary["sampled_rows"] == 2
    assert summary["features"][0]["source_feature"] == "age"
    assert "sampled_values" not in json.dumps(summary)


def test_parse_profile_response_requires_all_source_features() -> None:
    response = json.dumps(
        {
            "features": [
                {
                    "source_feature": "age",
                    "inferred_type": "continuous",
                    "raw_to_canonical": None,
                    "confidence": 0.9,
                }
            ]
        }
    )

    with pytest.raises(ValueError, match="omitted source features"):
        BedrockFeatureTypeProfiler.parse_profile_response(response, ["age", "ecog"])


def test_parse_profile_response_requires_raw_to_canonical_or_null() -> None:
    response = json.dumps({
        "features": [{
            "source_feature": "arm",
            "inferred_type": "categorical",
            "categories": ["1", "2"],
            "raw_to_canonical": {"1": "Control", "2": "Treatment"},
            "confidence": 0.9,
        }]
    })

    feature = BedrockFeatureTypeProfiler.parse_profile_response(response, ["arm"])[0]
    assert feature["raw_to_canonical"] == {"1": "Control", "2": "Treatment"}

    response_without_mapping = json.dumps({
        "features": [{
            "source_feature": "arm",
            "inferred_type": "categorical",
            "categories": ["1", "2"],
            "confidence": 0.9,
        }]
    })
    with pytest.raises(ValueError, match="must include raw_to_canonical"):
        BedrockFeatureTypeProfiler.parse_profile_response(response_without_mapping, ["arm"])

    response_with_null = json.dumps({
        "features": [{
            "source_feature": "age",
            "inferred_type": "continuous",
            "raw_to_canonical": None,
            "confidence": 0.9,
        }]
    })
    feature = BedrockFeatureTypeProfiler.parse_profile_response(response_with_null, ["age"])[0]
    assert feature["raw_to_canonical"] is None


def test_profile_manifest_requires_human_review() -> None:
    manifest = BedrockMetadataProfiler.build_profile_manifest(
        source_s3_uri="s3://pds/raw/trial.csv",
        model_id=DEFAULT_MODEL_ID,
        schema_summary={"features": []},
        features=[],
    )

    assert manifest["human_review_required"] is True
    assert manifest["profile_status"] == "pending_human_review"


def test_submit_step0_job_forwards_s3_uris_and_key() -> None:
    client = FakeBatchClient()
    batch = AWS_Batch_Interface(client=client)

    response = submit_feature_type_profiling_job(
        batch,
        job_name="trial-step0",
        job_queue="cpu-queue",
        job_definition="bedrock-profile",
        input_s3_uri="s3://pds/raw/trial.csv",
        output_s3_uri="s3://pds/metadata/trial.json",
        metadata_s3_uris=("s3://pds/metadata/dictionary.md",),
        sse_customer_key_b64="encoded-key",
    )

    assert response == {"jobId": "step0-job"}
    assert client.submitted["containerOverrides"]["command"] == [
        "python",
        "-m",
        "VAEQL_plus.step0_agentic_metadata_profiling.bedrock_profiling",
        "--input-uri",
        "s3://pds/raw/trial.csv",
        "--output-uri",
        "s3://pds/metadata/trial.json",
        "--manifest-path",
        "metadata.json",
        "--feature-types-path",
        "feature_types.json",
        "--metadata-uri",
        "s3://pds/metadata/dictionary.md",
        "--model-id",
        DEFAULT_MODEL_ID,
    ]
    assert client.submitted["containerOverrides"]["environment"] == [
        {"name": SSE_CUSTOMER_KEY_ENV_VAR, "value": "encoded-key"}
    ]


def test_step0_reads_a_mountpoint_path_and_writes_metadata_and_schema(tmp_path) -> None:
    source = tmp_path / "trial.csv"
    source.write_text("age\n61\n62\n", encoding="utf-8")
    feature_types_path = tmp_path / "phase1" / "feature_types.json"
    metadata_path = feature_types_path.with_name("metadata.json")
    writes: list[dict] = []

    class FakeS3:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        @staticmethod
        def parse_s3_uri(uri: str) -> tuple[str, str]:
            assert uri == "s3://pds/metadata/trial.json"
            return "pds", "metadata/trial.json"

        def write_json_metadata(self, payload, bucket: str, key: str) -> str:
            writes.append(payload)
            return f"s3://{bucket}/{key}"

    class FakeBedrock:
        def converse(self, **request):
            assert request["modelId"] == DEFAULT_MODEL_ID
            prompt = request["messages"][0]["content"][0]["text"]
            assert '"source_feature": "age"' in prompt
            assert "numeric_min" not in prompt
            profile = json.dumps({
                "features": [{
                    "source_feature": "age",
                    "inferred_type": "continuous",
                    "raw_to_canonical": None,
                    "evidence": "The dictionary describes age as a numerical measurement.",
                    "confidence": 0.9,
                }]
            })
            return {"output": {"message": {"content": [{"text": profile}]}}, "stopReason": "end_turn"}

    profiler = BedrockFeatureTypeProfiler(client=FakeBedrock())
    step0_profiler = BedrockMetadataProfiler(
        model_id=DEFAULT_MODEL_ID,
        s3_interface=FakeS3(),
        profiler=profiler,
    )

    output_uri = step0_profiler.run(
        None,
        "s3://pds/metadata/trial.json",
        input_path=source,
        manifest_path=metadata_path,
        feature_types_path=feature_types_path,
    )

    assert output_uri == "s3://pds/metadata/trial.json"
    review_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert review_metadata == writes[0]
    assert review_metadata["features"][0]["inferred_type"] == "continuous"
    assert review_metadata["features"][0]["evidence"]
    assert writes[0]["source_reference"] == "mountpoint://trial.csv"
    assert writes[0]["source_s3_uri"] is None
    schema = json.loads(feature_types_path.read_text(encoding="utf-8"))
    assert schema["real_val_feats"] == ["age"]
    assert schema == writes[0]["feature_types"]


def test_local_codex_writes_step1_bundle_from_documentation(tmp_path, monkeypatch) -> None:
    document = tmp_path / "dictionary.md"
    document.write_text("status: 0 = absent, 1 = present", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "unused-test-key")

    def fake_codex(command, **kwargs):
        assert "OPENAI_API_KEY" not in kwargs["env"]
        if command[1:3] == ["login", "status"]:
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="Logged in using ChatGPT")
        assert document.read_text() in kwargs["input"]
        response_path = Path(command[command.index("--output-last-message") + 1])
        response_path.write_text(json.dumps({
            "features": [{
                "source_feature": "status", "inferred_type": "binary",
                "categories": ["0", "1"], "raw_to_canonical": None,
                "confidence": 0.9,
            }]
        }), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_codex)
    profile_with_codex([document], tmp_path / "phase1")
    schema = json.loads((tmp_path / "phase1/feature_types.json").read_text())
    manifest = json.loads((tmp_path / "phase1/metadata.json").read_text())
    assert schema["bi_feats"] == {"status": ["0", "1"]}
    assert manifest["profiling_backend"] == "codex"
    assert manifest["feature_types"] == schema
