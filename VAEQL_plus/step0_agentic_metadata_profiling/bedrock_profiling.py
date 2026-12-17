#########################################################
# Author: Jiawei Zhao
# Email1: jiz@sdu.dk
# Email2: jwz.student.bmc.lu@gmail.com
# Date: 2026-08-02
# Description: Bedrock feature-type profiling from an AWS Batch worker.
# Development: Mainly written with GPT-5.6 Luna-XHigh on Codex, with Jiawei Zhao's human
# review and revisions. Human review of the generated profile and this boilerplate is required.
#########################################################

"""Profile PDS metadata with Amazon Bedrock and write the Step 1 schema.

CLI call tree::

    main()
    ├── ... [argument parsing]
    └── BedrockMetadataProfiler(...).run(...)
        ├── summarize_raw_data_with_pandas(...)
        ├── build_metadata_bundle(...)
        │   ├── _pdf_to_markdown(...)
        │   ├── _word_to_markdown(...)
        │   │   └── _markdown_table(...)
        │   ├── _excel_to_markdown(...)
        │   │   └── _markdown_table(...)
        │   └── summarize_raw_data_with_pandas(...)  [for .dat metadata]
        ├── BedrockFeatureTypeProfiler.profile(...)
        │   ├── build_profiling_prompt(...)
        │   ├── _generate_text(...)
        │   └── parse_profile_response(...)
        ├── build_profile_manifest(...)
        │   └── build_feature_types(...)
        └── locally_write_json_metadata(...)  [optional local outputs]

The separate ``submit_feature_type_profiling_job(...)`` helper submits this
worker to AWS Batch; it is not called by the CLI ``main()`` path.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from VAEQL_plus.util.AWS_Batch_interface import (
    SSE_CUSTOMER_KEY_ENV_VAR,
    AWS_Batch_Interface,
)
from VAEQL_plus.util.AWS_S3_interface import AWS_S3_Interface


# Constants
DEFAULT_MODEL_ID = "mistral.ministral-3-8b-instruct"
CLASSIFICATION_CONFIDENCE_THRESHOLD = 0.8
# Bedrock Runtime model IDs supporting Converse in the configured eu-central-1 region.
ALTERNATIVE_MODEL_IDS = {
    "mistral.ministral-3-14b-instruct",
    "google.gemma-3-12b-it",
}
JOB_MODULE = "VAEQL_plus.step0_agentic_metadata_profiling.bedrock_profiling"
ALLOWED_INFERRED_TYPES = {
    "continuous",
    "positive_continuous",
    "count",
    "binary",
    "categorical",
    "ordinal",
}
_TEXT_METADATA_SUFFIXES = {".csv", ".json", ".md", ".tex", ".txt", ".yaml", ".yml"}


# the two primary classes for the workflow
class BedrockFeatureTypeProfiler:
    """Invoke a Bedrock model with the Batch job role and validate its response."""

    @staticmethod
    def build_profiling_prompt(
        schema_summary: Mapping[str, Any] | None,
        metadata_bundle: Sequence[Mapping[str, Any]] = (),
    ) -> str:
        """Describe the shared profiling output for Bedrock and local Codex."""
        
        example = """{
  "features": [
    {
      "source_feature": "example_arm",
      "inferred_type": "categorical",
      "categories": ["1", "2", "3"],
      "raw_to_canonical": {"1": "Control", "2": "Treatment A", "3": "Treatment B"},
      "missing_value_codes": ["99"],
      "evidence": "The codebook defines three unordered arms and marks 99 as missing.",
      "confidence": 0.96
    },
    {
      "source_feature": "example_severity",
      "inferred_type": "ordinal",
      "num_levels": 3,
      "raw_to_canonical": null,
      "evidence": "The codebook orders the levels as low, intermediate, and high.",
      "confidence": 0.94
    }
  ]
}"""

        metadata_example = r"""[
  {
    "file_name": "example_dictionary.docx",
    "content": "## Table 1\n| Variable | Codes |\n| --- | --- |\n| example_severity | 1=Low, 2=Intermediate, 3=High |",
    "content_truncated": false
  }
]"""

        evidence_fields = ("file_name", "content", "content_truncated")
        
        prompt_metadata = [
            {key: item[key] for key in evidence_fields if key in item}
            for item in metadata_bundle
        ]
        
        return (
            "Treat the supplied documents as evidence. "
            "Search for the dictionary for variable definitions, value labels, and missing codes within these documents. "
            "Use aggregate statistics of the underlying clinical dataset, when available in the supplied metadata, alongside dictionary evidence to identify feature types and assess confidence. "
            "Return only a JSON object with a features array. Include one entry per column in the schema summary, using "
            "its exact raw name as source_feature. If no schema summary is supplied, use the "
            "documented dataset columns. "
            "If neither a variable dictionary nor aggregate statistics are present in the supplied evidence, mark each feature as unresolved and explain that classification evidence is unavailable.\n"
            "Choose 'inferred_type' from 'continuous', 'positive_continuous', 'count', 'binary', "
            "'categorical', and 'ordinal'. A dictionary name ending in '_yrX' "
            "uses 'X' as a year placeholder and can match multiple dataset columns, such as "
            "'measure_yr1' and 'measure_yr2'. Fill each matched column's exact name into its 'source_feature'. "
            "Integer codes can represent unordered "
            "groups, ordered levels, or event counts. Classify measured durations and composite "
            "scores recorded on numeric scales as numerical features, choosing 'continuous' or "
            "'positive_continuous' according to their support; use 'count' only for nonnegative "
            "integer counts. For an ordinal feature, give the total documented 'num_levels'. For a binary "
            "or categorical feature, list the distinct raw codes as strings in categories. Every feature "
            "must include 'raw_to_canonical'. Use a non-empty object to map raw codes to documented "
            "labels when needed, and JSON null when no mapping applies. Never omit this key or use an empty object. "
            "Also report explicit missing codes in 'missing_value_codes' and keep documented levels such "
            "as 'unknown' or 'pending' in categories unless designated as missing. "
            "Assign 'unresolved' to patient or record identifiers, free text, or insufficient "
            "or conflicting evidence. "
            "Give brief evidence citing the source document and table when available, "
            "and confidence from 0 to 1. Confidence below 0.80 is flagged for additional human "
            "review by the parser.\n\n"
            f"Example JSON output with fictional columns:\n{example}\n\n"
            f"Example prompt_metadata input with fictional evidence:\n{metadata_example}\n\n"
            "Each document includes a 'content_truncated' flag. If true, its content was clipped "
            "at the per-file character limit and may omit evidence; false means it was not clipped "
            "by that limit. Use the source file and 'source_columns' for context when available, "
            "and choose the dictionary "
            "section that matches the dataset.\n\n"
            "Input evidence:\n"
            + json.dumps(
                {
                    "pandas_metadata_summary": schema_summary,
                    "approved_non_raw_metadata": prompt_metadata,
                },
                ensure_ascii=True,
                sort_keys=True,
            )
        )

    @staticmethod
    def parse_profile_response(
        response_text: str,
        source_features: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Validate the SLM JSON response before it reaches preprocessing."""
        start = response_text.find("{")
        end = response_text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("SLM response did not contain a JSON object")
        try:
            payload = json.loads(response_text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError("SLM response did not contain valid JSON") from exc

        raw_features = payload.get("features") if isinstance(payload, dict) else None
        if not isinstance(raw_features, list):
            raise ValueError("SLM response must contain a `features` list")

        expected = set(source_features) if source_features is not None else None
        normalized: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in raw_features:
            if not isinstance(item, dict):
                raise ValueError("Each profiled feature must be a JSON object")
            source_feature = item.get("source_feature")
            inferred_type = item.get("inferred_type")
            if not isinstance(source_feature, str) or not source_feature.strip():
                raise ValueError("Each profile must specify a non-empty source_feature")
            if expected is not None and source_feature not in expected:
                raise ValueError(f"Unknown source feature from SLM: {source_feature!r}")
            if source_feature in seen:
                raise ValueError(f"Duplicate source feature from SLM: {source_feature!r}")
            if inferred_type == "unresolved":
                evidence = item.get("evidence") or "No supporting definition was returned"
                raise ValueError(f"Feature {source_feature!r} requires human review: {evidence}")
            if not isinstance(inferred_type, str) or inferred_type not in ALLOWED_INFERRED_TYPES:
                raise ValueError(f"Unsupported inferred_type for {source_feature!r}")
            if "raw_to_canonical" not in item:
                raise ValueError(
                    f"Feature {source_feature!r} must include raw_to_canonical "
                    "and use null when no mapping applies"
                )
            raw_to_canonical = item["raw_to_canonical"]
            if raw_to_canonical is not None and (
                not isinstance(raw_to_canonical, dict)
                or not raw_to_canonical
                or not all(
                    isinstance(raw_code, str)
                    and raw_code
                    and isinstance(label, str)
                    and label
                    for raw_code, label in raw_to_canonical.items()
                )
            ):
                raise ValueError(
                    f"raw_to_canonical for {source_feature!r} must be null or a "
                    "non-empty mapping of strings"
                )
            confidence = item.get("confidence")
            if not isinstance(confidence, (int, float)) or not 0 <= float(confidence) <= 1:
                raise ValueError(f"Invalid confidence for {source_feature!r}")
            confidence = float(confidence)
            seen.add(source_feature)
            normalized.append(
                {
                    "source_feature": source_feature,
                    "inferred_type": inferred_type,
                    "num_levels": item.get("num_levels"),
                    "categories": item.get("categories"),
                    "raw_to_canonical": raw_to_canonical,
                    "missing_value_codes": item.get("missing_value_codes", []),
                    "evidence": item.get("evidence", ""),
                    "confidence": confidence,
                    "confidence_review_required": confidence < CLASSIFICATION_CONFIDENCE_THRESHOLD,
                }
            )

        missing = expected - seen if expected is not None else set()
        if missing:
            raise ValueError(f"SLM response omitted source features: {sorted(missing)!r}")
        if not normalized:
            raise ValueError("The profiling response contains no features")
        return normalized

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        region_name: str | None = None,
        max_new_tokens: int = 8192,
        client: Any | None = None,
    ) -> None:
        if not model_id:
            raise ValueError("model_id must be non-empty")
        if max_new_tokens < 4096:
            raise ValueError("max_new_tokens must be at least 4096")
        self.model_id = model_id
        self.region_name = region_name
        self.max_new_tokens = max_new_tokens
        self.client = client

    def _generate_text(self, prompt: str) -> str:
        """Call Bedrock Runtime through the worker's AWS credential chain.

        Input: ``{"prompt": "Classify age."}``.
        Bedrock request: ``{"modelId": "mistral...", "messages": [{"role": "user", "content": [{"text": "Classify age."}]}]}``.
        Output response: ``{"stopReason": "end_turn", "output": {"message": {"content": [{"text": "..."}]}}}``.
        Returns the response text, such as ``"{\"features\": []}"``.
        """
        if self.client is None:
            import boto3
            from botocore.config import Config

            # Botocore's read_timeout is in seconds; allow X seconds for agentic response generation.
            self.client = boto3.client(
                "bedrock-runtime",
                region_name=self.region_name,
                config=Config(read_timeout=600, retries={"mode": "standard"}),
            )
        response = self.client.converse(
            modelId=self.model_id,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            # Temperature ranges from 0.0 to 1.0; 0.0 reduces sampling randomness for consistent profiling.
            inferenceConfig={"maxTokens": self.max_new_tokens, "temperature": 0.0},
        )
        if response["stopReason"] not in {"end_turn", "stop_sequence"}:
            raise RuntimeError(f"Bedrock profiling stopped with {response['stopReason']!r}")
        # The blocks don’t let the model exceed `max_new_tokens` tokens
        return "".join(
            block["text"]
            for block in response["output"]["message"]["content"]
            if "text" in block
        )

    def profile(
        self,
        schema_summary: Mapping[str, Any],
        metadata_bundle: Sequence[Mapping[str, Any]] = (),
    ) -> list[dict[str, Any]]:
        """Profile columns in groups to stay within the default model's output limit.

        Input: ``{"schema_summary": {"features": [{"source_feature": "age"}]}, "metadata_bundle": []}``.
        Output: ``[{"source_feature": "age", "inferred_type": "continuous"}]``.
        """
        columns = schema_summary["features"]
        if not columns:
            raise ValueError("The source table contains no features")
        source_columns = [column["source_feature"] for column in columns]
        features: list[dict[str, Any]] = []
        columns_per_request = 40
        for start in range(0, len(columns), columns_per_request):
            batch = columns[start : start + columns_per_request]
            source_features = [item["source_feature"] for item in batch]
            prompt = self.build_profiling_prompt(
                {**schema_summary, "source_columns": source_columns, "features": batch},
                metadata_bundle,
            )
            features.extend(self.parse_profile_response(self._generate_text(prompt), source_features))
        return features


def build_feature_types(features: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compile validated profiles into the schema used by Step 1.

    Input: ``[{"source_feature": "age", "inferred_type": "continuous"}]``.
    Output: ``{"all_feats": ["age"], "real_val_feats": ["age"], "pos_real_val_feats": [], "count_feats": [], "ord_feats": {}, "bi_feats": {}, "cat_feats": {}}``.
    """
    numeric_types = {
        "continuous": "real_val_feats",
        "positive_continuous": "pos_real_val_feats",
        "count": "count_feats",
    }
    schema: dict[str, Any] = {
        "all_feats": [],
        "real_val_feats": [],
        "pos_real_val_feats": [],
        "count_feats": [],
        "ord_feats": {},
        "bi_feats": {},
        "cat_feats": {},
    }
    for feature in features:
        name, inferred_type = feature["source_feature"], feature["inferred_type"]
        schema["all_feats"].append(name)
        if inferred_type in numeric_types:
            schema[numeric_types[inferred_type]].append(name)
        elif inferred_type == "ordinal":
            levels = feature.get("num_levels")
            if type(levels) is not int or levels < 2:
                raise ValueError(f"Ordinal feature {name!r} needs at least two documented levels")
            schema["ord_feats"][name] = levels
        else:
            categories = feature.get("categories")
            if (
                not isinstance(categories, list)
                or not all(isinstance(value, str) and value for value in categories)
                or len(set(categories)) != len(categories)
            ):
                raise ValueError(f"Feature {name!r} needs distinct raw category labels")
            if inferred_type == "binary" and len(categories) == 2:
                schema["bi_feats"][name] = categories
            elif inferred_type == "categorical" and len(categories) >= 3:
                schema["cat_feats"][name] = categories
            else:
                raise ValueError(f"Category count does not match the feature type for {name!r}")
    return schema


class BedrockMetadataProfiler:
    """Coordinate S3 input, Bedrock profiling, and manifest output."""

    @staticmethod
    def _markdown_table(rows: Sequence[Sequence[Any]]) -> str:
        """Render bounded tabular values as a Markdown table.

        Input example: ``{"rows": [["Feature", "Definition"], ["age", "Years"]]}``.
        Output example: ``"| Feature | Definition |\\n| --- | --- |\\n| age | Years |"``.
        """
        if not rows:
            return "_Empty table._"
        width = max(len(row) for row in rows)
        normalized_rows = [list(row) + [""] * (width - len(row)) for row in rows]

        def cell(value: Any) -> str:
            """Escape one value for a Markdown table cell.

            Input example: ``{"value": "A|B"}``.
            Output example: ``"A\\|B"``.
            """
            return str(value if value is not None else "").replace("|", "\\|").replace("\n", "<br>")

        header = [cell(value) for value in normalized_rows[0]]
        separator = ["---"] * width
        body = [[cell(value) for value in row] for row in normalized_rows[1:]]
        lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(separator) + " |"]
        lines.extend("| " + " | ".join(row) + " |" for row in body)
        return "\n".join(lines)


    @staticmethod
    def _pdf_to_markdown(path: Path) -> str:
        """Extract readable PDF text with page numbers for citations.

        Input example: ``{"path": "dictionary.pdf"}``.
        Output example: ``"## Page 1\\nAge: participant age in years"``.
        """
        try:
            import fitz
        except ModuleNotFoundError as exc:
            raise RuntimeError("python library 'pymupdf' is required to normalize PDF metadata") from exc

        lines: list[str] = []
        with fitz.open(str(path)) as document:
            for page_number, page in enumerate(document, start=1):
                if page_text := page.get_text("text").strip():
                    lines.extend((f"## Page {page_number}", page_text))
        return "\n\n".join(lines)

    @staticmethod
    def _word_to_markdown(path: Path) -> str:
        """Convert a ``.doc`` or ``.docx`` file to UTF-8-decoded plain text.

        Input example: ``{"path": "dictionary.docx"}``.
        Output example: ``"Age is recorded in years. Code: 1=adult, 2=child."``.
        """
        try:
            import textract
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "python library 'textract' is required to normalize .doc and .docx files into plain text"
            ) from exc
        return textract.process(str(path)).decode("utf-8", errors="replace")

    @staticmethod
    def _excel_to_markdown(
        path: Path,
        *,
        max_rows: int,
    ) -> str:
        """Render each worksheet as a Markdown table.

        Input example: ``{"path": "dictionary.xlsx", "max_rows": 1024}``.
        Output example: ``"## Sheet1\\n| Feature | Definition |\\n| --- | --- |\\n| age | Years |"``.
        """
        import pandas as pd

        sheets = pd.read_excel(
            path, sheet_name=None, header=None, nrows=max_rows, dtype=str, keep_default_na=False
        )
        lines: list[str] = []
        for sheet_name, frame in sheets.items():
            rows = frame.values.tolist()
            if not rows:
                continue
            lines.extend((f"## Sheet {sheet_name}", BedrockMetadataProfiler._markdown_table(rows)))
        return "\n\n".join(lines)

    @staticmethod
    def summarize_raw_data_with_pandas(
        path: str | Path,
        *,
        max_rows: int = 1024,
    ) -> dict[str, Any]:
        """Build a sanitized Pandas summary without sending raw rows to the SLM.

        Input example: ``{"path": "trial.csv", "max_rows": 256}``.
        Output excerpt: ``{"source_file": "trial.csv", "features": [{"source_feature": "age", "sampled_numeric_summary": {"min": 18.0, "max": 85.0, "mean": 52.0, "std": 14.2, "q05": 27.0, "q95": 73.0, "q025": 23.0, "q975": 78.0}}]}``.
        """
        if max_rows < 1:
            raise ValueError("max_rows must be greater than zero")
        input_path = Path(path)
        if not input_path.is_file():
            raise FileNotFoundError(input_path)

        try:
            import pandas as pd
        except ModuleNotFoundError as exc: 
            raise RuntimeError("'pandas' is required for the Step 0 metadata summary") from exc

        suffix = input_path.suffix.strip().lower()
        if suffix == ".json":
            frame = pd.read_json(input_path)
        elif suffix in {".xls", ".xlsx"}:
            frame = pd.read_excel(input_path, nrows=max_rows)
        elif suffix == ".sas7bdat":
            with pd.read_sas(input_path, format="sas7bdat", iterator=True) as reader:
                frame = reader.read(max_rows)
        elif suffix == ".dat":
            try:
                frame = pd.read_csv(input_path, sep=None, engine="python", nrows=max_rows)
            except (csv.Error, UnicodeDecodeError, pd.errors.ParserError, ValueError) as text_error:
                for sas_format in ("sas7bdat", "xport"):
                    try:
                        with pd.read_sas(
                            input_path, format=sas_format, iterator=True
                        ) as reader:
                            frame = reader.read(max_rows)
                        break
                    except Exception:
                        continue
                else:
                    raise ValueError(
                        f"Could not read {input_path} as delimited text, SAS7BDAT, or XPORT"
                    ) from text_error
        else:
            frame = pd.read_csv(input_path, nrows=max_rows)
        frame = frame.head(max_rows)

        columns: list[dict[str, Any]] = []
        for name in frame.columns:
            series = frame[name]
            non_missing = int(series.notna().sum())
            numeric = pd.to_numeric(series, errors="coerce")
            numeric_non_missing = int(numeric.notna().sum())
            unique_count = int(series.nunique(dropna=True))
            column: dict[str, Any] = {
                "source_feature": str(name),
                "pandas_dtype": str(series.dtype),
                "sampled_non_missing": non_missing,
                "sampled_missing": int(series.isna().sum()),
                "sampled_unique": unique_count,
                "numeric_parse_rate": round(numeric_non_missing / non_missing, 8)
                if non_missing
                else 0.0,
            }

            if non_missing and numeric_non_missing == non_missing:
                numeric_values = numeric.dropna()
                numeric_summary = {
                    "min": float(numeric_values.min()),
                    "max": float(numeric_values.max()),
                    "mean": float(numeric_values.mean()),
                    "std": float(numeric_values.std()) if non_missing > 1 else None,
                }
                if unique_count > 20:
                    numeric_summary["q05"] = float(numeric_values.quantile(0.05))
                    numeric_summary["q95"] = float(numeric_values.quantile(0.95))
                if unique_count > 40:
                    numeric_summary["q025"] = float(numeric_values.quantile(0.025))
                    numeric_summary["q975"] = float(numeric_values.quantile(0.975))
                column["sampled_numeric_summary"] = numeric_summary

            columns.append(column)

        return {
            "source_file": input_path.name,
            "sampled_rows": int(len(frame)),
            "features": columns,
        }

    @staticmethod
    def build_metadata_bundle(
        metadata_paths: Sequence[str | Path],
        *,
        max_chars_per_file: int = 50_000,
        max_rows: int = 1024,
    ) -> list[dict[str, Any]]:
        """Read approved metadata as text for the profiling prompt.

        ``max_chars_per_file`` caps extracted text per file, and ``max_rows``
        caps rows read from tabular files. These are fixed limits, not inferred
        from the input.

        Input example: ``{"metadata_paths": ["dictionary.pdf"], "max_chars_per_file": 50000, "max_rows": 1024}``.
        Output example: ``[{"file_name": "dictionary.pdf", "content": "...", "content_truncated": false}]``.
        """
        if max_chars_per_file < 1024:
            raise ValueError("`max_chars_per_file` must be at least 1024")
        if max_rows < 100:
            raise ValueError("`max_rows` must be at least 100")

        bundle: list[dict[str, Any]] = []
        for metadata_path in metadata_paths:
            path = Path(metadata_path)
            if not path.is_file():
                raise FileNotFoundError(path)
            suffix = path.suffix.lower()
            if suffix == ".pdf":
                content = BedrockMetadataProfiler._pdf_to_markdown(path)
            elif suffix in {".doc", ".docx"}:
                content = BedrockMetadataProfiler._word_to_markdown(path)
            elif suffix in {".xls", ".xlsx"}:
                content = BedrockMetadataProfiler._excel_to_markdown(
                    path, max_rows=max_rows,
                )
            elif suffix == ".dat":
                try:
                    summary = BedrockMetadataProfiler.summarize_raw_data_with_pandas(
                        path, max_rows=max_rows
                    )
                except (OSError, ValueError):
                    continue
                content = json.dumps(summary, ensure_ascii=True)
            elif suffix in _TEXT_METADATA_SUFFIXES:
                with path.open(encoding="utf-8", errors="replace") as stream:
                    content = stream.read(max_chars_per_file + 1)
            else:
                continue
            if content.strip():
                bundle.append({
                    "file_name": path.name,
                    "content": content[:max_chars_per_file],
                    "content_truncated": len(content) > max_chars_per_file,
                })
        return bundle

    @staticmethod
    def build_profile_manifest(
        *,
        source_s3_uri: str | None = None,
        source_reference: str | None = None,
        model_id: str | None,
        schema_summary: Mapping[str, Any],
        features: Sequence[Mapping[str, Any]],
        metadata_s3_uris: Sequence[str] = (),
        profiling_backend: str = "bedrock",
    ) -> dict[str, Any]:
        """Build the pending-human-review profile manifest.

        Input: ``{"source_s3_uri": "s3://pds/trial.csv", "model_id": "mistral...", "features": [{"source_feature": "age", "inferred_type": "continuous"}]}``.
        Output excerpt: ``{"model_id": "mistral...", "profile_status": "pending_human_review", "human_review_required": true, "features": [{"source_feature": "age", "inferred_type": "continuous"}], "feature_types": {"all_feats": ["age"]}}``.
        """
        if not source_s3_uri and not source_reference:
            raise ValueError("`source_s3_uri` or `source_reference` must be provided")
        return {
            "source_s3_uri": source_s3_uri,
            "source_reference": source_reference or source_s3_uri,
            "model_id": model_id,
            "profiling_backend": profiling_backend,
            "profile_status": "pending_human_review",
            "human_review_required": True,
            "classification_confidence_threshold": CLASSIFICATION_CONFIDENCE_THRESHOLD,
            "metadata_s3_uris": list(metadata_s3_uris),
            "schema_summary": dict(schema_summary),
            "features": [dict(feature) for feature in features],
            "feature_types": build_feature_types(features),
        }

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        region_name: str | None = None,
        max_rows: int = 1024,
        s3_interface: AWS_S3_Interface | None = None,
        profiler: BedrockFeatureTypeProfiler | None = None,
    ) -> None:
        """Configure profiling and storage dependencies.

        Input: ``{"model_id": "mistral...", "region_name": "eu-central-1", "max_rows": 256}``.
        Output: ``None``; the profiler instance stores these settings.
        """
        if not model_id:
            raise ValueError("model_id must be non-empty")
        if max_rows < 100:
            raise ValueError("`max_rows` must be at least 100")
        self.model_id = model_id
        self.region_name = region_name
        self.max_rows = max_rows
        self.s3_interface = s3_interface
        self.profiler = profiler

    def run(
        self,
        input_s3_uri: str | None,
        output_s3_uri: str,
        *,
        input_path: str | Path | None = None,
        metadata_s3_uris: Sequence[str] = (),
        metadata_paths: Sequence[str | Path] = (),
        manifest_path: str | Path,
        feature_types_path: str | Path,
    ) -> str:
        """Profile the table and write the review manifest and Step 1 schema.

        Input: either ``{"metadata_s3_uris": ["s3://pds/dictionary.pdf"]}`` or ``{"metadata_paths": ["/mnt/docs/profile.xlsx"]}``, along with the table and output arguments.
        Returns ``"s3://pds/metadata/trial.json"``; writes the manifest and feature schema to their required local paths.
        """
        if (input_s3_uri is None) == (input_path is None):
            raise ValueError("provide exactly one of `input_s3_uri` or `input_path`")
        if metadata_s3_uris and metadata_paths:
            raise ValueError("provide metadata through `metadata_s3_uris` or `metadata_paths`, not both")

        s3 = self.s3_interface
        output_is_s3 = output_s3_uri.startswith("s3://")
        needs_s3 = input_s3_uri is not None or output_is_s3 or bool(metadata_s3_uris)
        
        if s3 is None and needs_s3:
            sse_customer_key_b64 = os.environ.get(SSE_CUSTOMER_KEY_ENV_VAR)
            if not sse_customer_key_b64:
                raise RuntimeError(
                    f"{SSE_CUSTOMER_KEY_ENV_VAR} must be set when Step 0 reads or writes S3"
                )
            s3 = AWS_S3_Interface(
                sse_customer_key_b64=sse_customer_key_b64,
                region_name=self.region_name,
            )
            self.s3_interface = s3

        if output_is_s3:
            if s3 is None:
                raise RuntimeError("S3 access is required for an S3 manifest destination")
            output_bucket, output_key = s3.parse_s3_uri(output_s3_uri)
            input_uris = [input_s3_uri, *metadata_s3_uris]
            if any(
                s3.parse_s3_uri(uri) == (output_bucket, output_key)
                for uri in input_uris if uri is not None
            ):
                raise ValueError("The manifest destination must differ from all input S3 objects")
        else:
            # Expand a leading ~ in the local output path.
            output_path = Path(output_s3_uri).expanduser()
        # Resolve local/S3 inputs, profile the table with its metadata documents,
        # write the manifest and optional Step 1 schema, then clean up temporary downloads.
        with tempfile.TemporaryDirectory(prefix="vaeql_step0_") as temp_dir:
            temp_dir_path = Path(temp_dir)
            if input_path is not None:
                local_input_path = Path(input_path)
            elif input_s3_uri is not None and s3 is not None:
                _, input_key = s3.parse_s3_uri(input_s3_uri)
                local_input_path = s3.download_file(
                    input_s3_uri,
                    temp_dir_path / "input" / Path(input_key).name,
                )
            else:
                raise RuntimeError("S3 access is required for an S3 input")

            local_metadata_paths = [Path(path).expanduser() for path in metadata_paths]
            # Path.resolve() converts a path to an absolute, normalized path
            if input_path is not None and any(
                path.resolve() == local_input_path.resolve() for path in local_metadata_paths
            ):
                raise ValueError("The raw input table must not also be passed as metadata")

            downloaded_metadata_paths: list[Path] = []
            for index, metadata_uri in enumerate(metadata_s3_uris):
                # Keep the source table separate; CSV metadata is read as prompt text,
                # which could expose raw patient rows as document evidence.
                if input_s3_uri is not None and metadata_uri == input_s3_uri:
                    raise ValueError("`metadata_s3_uris` must exclude the raw input URI")
                if s3 is None:
                    raise RuntimeError("S3 access is required for S3 metadata inputs")
                _, metadata_key = s3.parse_s3_uri(metadata_uri)
                downloaded_metadata_paths.append(
                    s3.download_file(
                        metadata_uri,
                        temp_dir_path / f"metadata_{index}" / Path(metadata_key).name,
                    )
                )

            schema_summary = self.summarize_raw_data_with_pandas(
                local_input_path,
                max_rows=self.max_rows,
            )
            metadata_bundle = self.build_metadata_bundle(
                [*downloaded_metadata_paths, *local_metadata_paths],
                max_rows=self.max_rows,
            )
            profiler = self.profiler
            if profiler is None:
                profiler = BedrockFeatureTypeProfiler(model_id=self.model_id, region_name=self.region_name)
            features = profiler.profile(schema_summary, metadata_bundle)
            manifest = self.build_profile_manifest(
                source_s3_uri=input_s3_uri,
                source_reference=(
                    f"mountpoint://{local_input_path.name}"
                    if input_path is not None
                    else input_s3_uri
                ),
                model_id=self.model_id,
                schema_summary=schema_summary,
                features=features,
                metadata_s3_uris=metadata_s3_uris,
            )
            local_manifest_path = Path(manifest_path).expanduser()
            local_feature_types_path = Path(feature_types_path).expanduser()
            # The manifest is the full review-metadata JSON; feature_types.json
            # is only the preprocessing schema consumed by Step 1.
            if output_is_s3:
                output_uri = s3.write_json_metadata(manifest, output_bucket, output_key)
            else:
                if output_path.resolve() != local_manifest_path.resolve():
                    locally_write_json_metadata(output_path, manifest)
                output_uri = str(output_path.resolve())
            # Keep a local manifest artifact for the workflow, unless the
            # primary local destination already is that artifact.
            locally_write_json_metadata(local_manifest_path, manifest)
            locally_write_json_metadata(
                local_feature_types_path, manifest["feature_types"]
            )
            return output_uri

    def submit(
        self,
        batch: AWS_Batch_Interface,
        *,
        job_name: str,
        job_queue: str,
        job_definition: str,
        output_s3_uri: str,
        input_s3_uri: str | None = None,
        input_path: str | Path | None = None,
        metadata_s3_uris: Sequence[str] | None = (),
        metadata_paths: Sequence[str | Path] | None = (),
        sse_customer_key_b64: str | None = None,
        retry_attempts: int | None = 1,
        timeout_seconds: int | None = None,
    ) -> dict[str, Any]:
        """Submit a worker with permission to call Bedrock and access S3.

        Input example: ``{"job_name": "trial-step0", "job_queue": "queue-test0", "job_definition": "bedrock-profile", "output_s3_uri": "s3://pds/metadata/trial.json", "metadata_s3_uris": ["s3://pds/metadata/dictionary.pdf"]}``.
        Exactly one non-empty metadata source sequence is required.
        Output example: ``{"jobId": "batch-job-id"}``.
        """
        if (input_s3_uri is None) == (input_path is None):
            raise ValueError("provide exactly one of input_s3_uri or input_path")
        metadata_s3_uris = tuple(metadata_s3_uris or ())
        metadata_paths = tuple(metadata_paths or ())
        if bool(metadata_s3_uris) == bool(metadata_paths):
            raise ValueError(
                "provide exactly one non-empty metadata source: "
                "`metadata_s3_uris` or `metadata_paths`"
            )
        if input_s3_uri is not None:
            AWS_S3_Interface.parse_s3_uri(input_s3_uri)
        AWS_S3_Interface.parse_s3_uri(output_s3_uri)

        input_arguments = (
            ["--input-uri", input_s3_uri]
            if input_s3_uri
            else ["--input-path", str(input_path)]
        )
        arguments = [*input_arguments, "--output-uri", output_s3_uri]
        arguments.extend(("--manifest-path", "metadata.json"))
        arguments.extend(("--feature-types-path", "feature_types.json"))
        for metadata_uri in metadata_s3_uris:
            arguments.extend(("--metadata-uri", metadata_uri))
        for metadata_path in metadata_paths:
            arguments.extend(("--metadata-path", str(metadata_path)))
        arguments.extend(("--model-id", self.model_id))
        return batch.submit_training_step(
            job_name=job_name,
            job_queue=job_queue,
            job_definition=job_definition,
            step_module=JOB_MODULE,
            arguments=arguments,
            sse_customer_key_b64=sse_customer_key_b64,
            retry_attempts=retry_attempts,
            timeout_seconds=timeout_seconds,
        )


def locally_write_json_metadata(path: Path, payload: Mapping[str, Any]) -> None:
    """Write a JSON object to a UTF-8 file.

    Input example: ``{"path": "phase1/metadata.json", "payload": {"model_id": "mistral..."}}``.
    Output: no return value; the file contains ``{"model_id": "mistral..."}``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")


def submit_feature_type_profiling_job(
    batch: AWS_Batch_Interface,
    *,
    job_name: str,
    job_queue: str,
    job_definition: str,
    output_s3_uri: str,
    input_s3_uri: str | None = None,
    input_path: str | Path | None = None,
    metadata_s3_uris: Sequence[str] | None = (),
    metadata_paths: Sequence[str | Path] | None = (),
    model_id: str = DEFAULT_MODEL_ID,
    sse_customer_key_b64: str | None = None,
    retry_attempts: int | None = 1,
    timeout_seconds: int | None = None,
) -> dict[str, Any]:
    """Submit the Bedrock profiling worker to AWS Batch.

    Input example: ``{"job_name": "trial-step0", "job_queue": "queue-test0", "job_definition": "bedrock-profile", "output_s3_uri": "s3://pds/metadata/trial.json", "metadata_paths": ["/mnt/docs/dictionary.pdf"]}``.
    Provide exactly one non-empty metadata source sequence.
    Output example: ``{"jobId": "batch-job-id"}``.
    """
    return BedrockMetadataProfiler(model_id=model_id).submit(
        batch,
        job_name=job_name,
        job_queue=job_queue,
        job_definition=job_definition,
        output_s3_uri=output_s3_uri,
        input_s3_uri=input_s3_uri,
        input_path=input_path,
        metadata_s3_uris=metadata_s3_uris,
        metadata_paths=metadata_paths,
        sse_customer_key_b64=sse_customer_key_b64,
        retry_attempts=retry_attempts,
        timeout_seconds=timeout_seconds,
    )


def main() -> None:
    """Run the Step 0 feature-profiling CLI.

    Supply exactly one raw-table source: ``--input-uri`` for an S3 object or
    ``--input-path`` for a mounted/local file. They are alternative access
    routes to the same table, so providing both would make the input ambiguous.
    Supply supporting documents with repeatable ``--metadata-uri`` (S3) or
    ``--metadata-path`` (local/mounted); choose one source type per run.

    Input example: ``{"--input-uri": "s3://pds/trial.csv", "--metadata-path": "/mnt/docs/dictionary.pdf", "--output-uri": "s3://pds/metadata/trial.json", "--manifest-path": "metadata.json", "--feature-types-path": "feature_types.json", "--model-id": "mistral..."}``.
    Output files (abbreviated): ``{"metadata.json": {"model_id": "mistral...", "features": [{"source_feature": "age", "inferred_type": "continuous"}]}, "feature_types.json": {"all_feats": ["age"], "real_val_feats": ["age"]}}``.
    """
    parser = argparse.ArgumentParser(description="Profile PDS feature types with Amazon Bedrock")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--input-uri", help="SSE-C-protected input S3 URI")
    input_group.add_argument(
        "--input-path",
        help="Mounted PDS input path available to the AWS Batch worker",
    )
    metadata_group = parser.add_mutually_exclusive_group()
    metadata_group.add_argument(
        "--metadata-uri",
        action="append",
        default=[],
        help="Approved non-raw metadata S3 URI; repeat for multiple files",
    )
    metadata_group.add_argument(
        "--metadata-path",
        type=Path,
        action="append",
        default=[],
        help="Approved metadata file path visible to this worker; repeat for multiple files",
    )
    parser.add_argument(
        "--output-uri",
        required=True,
        help="SSE-C-protected S3 URI or local path for the review manifest",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        required=True,
        help="Required local copy of the review metadata",
    )
    parser.add_argument(
        "--feature-types-path",
        type=Path,
        required=True,
        help="Required local Step 1 feature schema",
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Bedrock model ID")
    parser.add_argument("--region-name", default=None)
    parser.add_argument("--max-rows", type=int, default=1024)
    args = parser.parse_args()
    BedrockMetadataProfiler(
        model_id=args.model_id,
        region_name=args.region_name,
        max_rows=args.max_rows,
    ).run(
        args.input_uri,
        args.output_uri,
        input_path=args.input_path,
        metadata_s3_uris=args.metadata_uri,
        metadata_paths=args.metadata_path,
        manifest_path=args.manifest_path,
        feature_types_path=args.feature_types_path,
    )


if __name__ == "__main__":
    main()
