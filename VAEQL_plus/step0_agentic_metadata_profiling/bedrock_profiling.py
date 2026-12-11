#########################################################
# Author: Jiawei Zhao
# Email1: jiz@sdu.dk
# Email2: jwz.student.bmc.lu@gmail.com
# Date: 2026-08-02
# Description: Bedrock feature-type profiling from an AWS Batch worker.
# Development: Mainly written with GPT-5.6 Luna-XHigh on Codex, with Jiawei Zhao's human
# review and revisions. Human review of the generated profile and this boilerplate is required.
#########################################################

"""Profile PDS metadata with Amazon Bedrock and write the Step 1 schema."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from VAEQL_plus.util.AWS_Batch_interface import (
    SSE_CUSTOMER_KEY_ENV_VAR,
    AWS_Batch_Interface,
)
from VAEQL_plus.util.AWS_S3_interface import AWS_S3_Interface


# Constants
DEFAULT_MODEL_NAME = "mistral.ministral-3-8b-instruct"
CLASSIFICATION_CONFIDENCE_THRESHOLD = 0.8
# Bedrock Runtime model IDs supporting Converse in the configured eu-central-1 region.
ALTERNATIVE_MODEL_NAMES = {
    "mistral.ministral-3-14b-instruct",
    "google.gemma-3-12b-it",
}
JOB_MODULE = "VAEQL_plus.step0_agentic_metadata_profiling.bedrock_profiling"
ALLOWED_MODEL_TYPES = {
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
      "model_type": "categorical",
      "categories": ["1", "2", "3"],
      "raw_to_canonical": {"1": "Control", "2": "Treatment A", "3": "Treatment B"},
      "missing_value_codes": ["99"],
      "evidence": "The codebook defines three unordered arms and marks 99 as missing.",
      "confidence": 0.96
    },
    {
      "source_feature": "example_severity",
      "model_type": "ordinal",
      "num_levels": 3,
      "raw_to_canonical": null,
      "evidence": "The codebook orders the levels as low, intermediate, and high.",
      "confidence": 0.94
    }
  ]
}"""

        metadata_example = """[
  {
    "file_name": "example_dictionary.docx",
    "feature_rows": [
      {
        "source_feature": "treatment_arm",
        "section": "Trial data dictionary",
        "table_number": 1,
        "headings": ["Variable", "SAS variable name", "SAS variable label"],
        "cells": ["Treatment group", "arm", "1=Placebo, 2=Active treatment"]
      }
    ]
  },
  {
    "file_name": "example_notes.txt",
    "content": "Participants were followed for five years.",
    "content_truncated": false
  },
  {
    "file_name": "example_image_only.pdf",
    "content": null,
    "content_note": "Binary metadata content is not included in this text prompt."
  }
]"""

        evidence_fields = ("file_name", "feature_rows", "content", "content_truncated", "content_note")
        
        prompt_metadata = [
            {key: item[key] for key in evidence_fields if key in item}
            for item in metadata_bundle
        ]
        
        return (
            "Treat the supplied documents as evidence. "
            "Search for the dictionary for variable definitions, value labels, and missing codes within these documents. "
            "Use aggregate statistics of the underlying clinical dataset, when available in the supplied metadata, alongside dictionary evidence to identify feature types and assess confidence. "
            "Return only a JSON object with a features array. Include one entry per column in the schema summary, using "
            "its exact raw name as source_feature. "
            "If neither a variable dictionary nor aggregate statistics are present in the supplied evidence, mark each feature as unresolved and explain that classification evidence is unavailable.\n"
            "Choose 'model_type' from 'continuous', 'positive_continuous', 'count', 'binary', "
            "'categorical', and 'ordinal'. Each 'feature_rows' entry pairs the original table headings "
            "with the corresponding cells in the same positions. A dictionary name ending in '_yrX' "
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
            "Matched dictionary rows appear under feature_rows with their original headings and cells. "
            "Text-only metadata appears under content.\n\n"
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
            model_type = item.get("model_type")
            if not isinstance(source_feature, str) or not source_feature.strip():
                raise ValueError("Each profile must specify a non-empty source_feature")
            if expected is not None and source_feature not in expected:
                raise ValueError(f"Unknown source feature from SLM: {source_feature!r}")
            if source_feature in seen:
                raise ValueError(f"Duplicate source feature from SLM: {source_feature!r}")
            if model_type == "unresolved":
                evidence = item.get("evidence") or "No supporting definition was returned"
                raise ValueError(f"Feature {source_feature!r} requires human review: {evidence}")
            if not isinstance(model_type, str) or model_type not in ALLOWED_MODEL_TYPES:
                raise ValueError(f"Unsupported model_type for {source_feature!r}")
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
                    "model_type": model_type,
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
        model_name: str = DEFAULT_MODEL_NAME,
        region_name: str | None = None,
        max_new_tokens: int = 8192,
        client: Any | None = None,
    ) -> None:
        if not model_name:
            raise ValueError("model_name must be non-empty")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be greater than zero")
        self.model_name = model_name
        self.region_name = region_name
        self.max_new_tokens = max_new_tokens
        self.client = client

    def _generate_text(self, prompt: str) -> str:
        """Call Bedrock Runtime through the worker's AWS credential chain."""
        if self.client is None:
            import boto3
            from botocore.config import Config

            self.client = boto3.client(
                "bedrock-runtime",
                region_name=self.region_name,
                config=Config(read_timeout=600, retries={"mode": "standard"}),
            )
        response = self.client.converse(
            modelId=self.model_name,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": self.max_new_tokens, "temperature": 0.0},
        )
        if response["stopReason"] not in {"end_turn", "stop_sequence"}:
            raise RuntimeError(f"Bedrock profiling stopped with {response['stopReason']!r}")
        return "".join(
            block["text"]
            for block in response["output"]["message"]["content"]
            if "text" in block
        )

    @staticmethod
    def _dictionary_feature_rows(
        table: Mapping[str, Any],
        source_names: Mapping[str, str],
        yearly_names: Mapping[str, list[str]],
    ) -> list[dict[str, Any]]:
        """Find the variable-name column without assuming dictionary headings."""
        headings, *rows = table["rows"]
        matches_by_column: dict[int, list[tuple[str, list[str]]]] = {}
        for cells in rows:
            for column, value in enumerate(cells):
                key = value.casefold()
                names = [source_names[key]] if key in source_names else yearly_names.get(key, [])
                for name in names:
                    matches_by_column.setdefault(column, []).append((name, cells))

        # Preserve ties so the model can interpret the original headings and cells.
        counts = {
            column: len({name for name, _ in matches})
            for column, matches in matches_by_column.items()
        }
        most_matches = max(counts.values(), default=0)
        return [
            {
                "source_feature": name,
                "section": table["section"],
                "table_number": table["table_number"],
                "headings": headings,
                "cells": cells,
            }
            for column, matches in matches_by_column.items()
            if counts[column] == most_matches
            for name, cells in matches
        ]

    @classmethod
    def select_metadata_for_source_table(
        cls,
        schema_summary: Mapping[str, Any],
        metadata_bundle: Sequence[Mapping[str, Any]],
    ) -> list[Mapping[str, Any]]:
        """Match documents to one input table using its file name and full header."""
        source_names = {
            column["source_feature"].casefold(): column["source_feature"]
            for column in schema_summary["features"]
        }
        source_stem = Path(schema_summary.get("source_file") or "").stem.casefold()
        yearly_names: dict[str, list[str]] = {}
        for key, name in source_names.items():
            prefix, marker, year = key.rpartition("_yr")
            if marker and year.isdecimal():
                yearly_names.setdefault(f"{prefix}{marker}x", []).append(name)

        metadata: list[Mapping[str, Any]] = []
        dictionary_sections: list[tuple[set[str], dict[str, Any]]] = []
        unmatched_dictionaries: list[Mapping[str, Any]] = []
        for item in metadata_bundle:
            if profile_tables := item.get("profile_tables"):
                feature_rows = []
                for table in profile_tables:
                    headings, *rows = table["rows"]
                    for cells in rows:
                        profiled_file, column = cells[:2]
                        name = source_names.get(column.casefold())
                        if name is None or Path(profiled_file).stem.casefold() != source_stem:
                            continue
                        feature_rows.append({
                            "source_feature": name,
                            "section": table["section"],
                            "table_number": table["table_number"],
                            "headings": headings,
                            "cells": cells,
                        })
                if feature_rows:
                    metadata.append({"file_name": item["file_name"], "feature_rows": feature_rows})
                continue

            tables = item.get("tables", ())
            if not tables:
                metadata.append(item)
                continue

            rows_by_section: dict[str, list[dict[str, Any]]] = {}
            for table in tables:
                rows = cls._dictionary_feature_rows(table, source_names, yearly_names)
                if rows:
                    rows_by_section.setdefault(table["section"], []).extend(rows)
            if not rows_by_section:
                unmatched_dictionaries.append(item)
            for rows in rows_by_section.values():
                names = {row["source_feature"] for row in rows}
                dictionary_sections.append((names, {"file_name": item["file_name"], "feature_rows": rows}))

        # Omit sections that only repeat a subset of a better match. Keep complementary
        # rows and competing definitions for review across dictionary editions.
        if dictionary_sections:
            metadata.extend(
                evidence for names, evidence in dictionary_sections
                if not any(names < other_names for other_names, _ in dictionary_sections)
            )
        else:
            metadata.extend(unmatched_dictionaries)
        return metadata

    def profile(
        self,
        schema_summary: Mapping[str, Any],
        metadata_bundle: Sequence[Mapping[str, Any]] = (),
    ) -> list[dict[str, Any]]:
        """Profile columns in groups to stay within the default model's output limit."""
        columns = schema_summary["features"]
        if not columns:
            raise ValueError("The source table contains no features")
        source_metadata = self.select_metadata_for_source_table(schema_summary, metadata_bundle)
        features: list[dict[str, Any]] = []
        columns_per_request = 40
        for start in range(0, len(columns), columns_per_request):
            batch = columns[start : start + columns_per_request]
            source_features = [item["source_feature"] for item in batch]
            batch_names = set(source_features)
            batch_metadata = []
            for item in source_metadata:
                if "feature_rows" not in item:
                    batch_metadata.append(item)
                    continue
                rows = [
                    row for row in item["feature_rows"]
                    if row["source_feature"] in batch_names
                ]
                if rows:
                    batch_metadata.append({**item, "feature_rows": rows})
            prompt = self.build_profiling_prompt(
                {**schema_summary, "features": batch}, batch_metadata
            )
            features.extend(self.parse_profile_response(self._generate_text(prompt), source_features))
        return features


def build_feature_types(features: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compile the validated profiles into the schema used by Step 1."""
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
        name, model_type = feature["source_feature"], feature["model_type"]
        schema["all_feats"].append(name)
        if model_type in numeric_types:
            schema[numeric_types[model_type]].append(name)
        elif model_type == "ordinal":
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
            if model_type == "binary" and len(categories) == 2:
                schema["bi_feats"][name] = categories
            elif model_type == "categorical" and len(categories) >= 3:
                schema["cat_feats"][name] = categories
            else:
                raise ValueError(f"Category count does not match the feature type for {name!r}")
    return schema


class BedrockMetadataProfiler:
    """Coordinate S3 input, Bedrock profiling, and manifest output."""

    @staticmethod
    def _write_attachment(
        data: bytes,
        *,
        output_dir: Path | None,
        file_name: str,
    ) -> Path | None:
        """Write one extracted image when normalized output is requested."""
        if output_dir is None:
            return None
        attachment_dir = output_dir / "assets"
        attachment_dir.mkdir(parents=True, exist_ok=True)
        attachment_path = attachment_dir / file_name
        attachment_path.write_bytes(data)
        return attachment_path

    @staticmethod
    def _write_normalized_file(
        content: str,
        *,
        output_dir: Path | None,
        file_name: str,
    ) -> Path | None:
        """Write one normalized metadata file when an output directory is supplied."""
        if output_dir is None:
            return None
        output_dir.mkdir(parents=True, exist_ok=True)
        normalized_path = output_dir / file_name
        normalized_path.write_text(content, encoding="utf-8")
        return normalized_path

    @staticmethod
    def _markdown_table(rows: Sequence[Sequence[Any]]) -> str:
        """Render bounded tabular values as a Markdown table."""
        if not rows:
            return "_Empty table._"
        width = max(len(row) for row in rows)
        normalized_rows = [list(row) + [""] * (width - len(row)) for row in rows]

        def cell(value: Any) -> str:
            return str(value if value is not None else "").replace("|", "\\|").replace("\n", "<br>")

        header = [cell(value) for value in normalized_rows[0]]
        separator = ["---"] * width
        body = [[cell(value) for value in row] for row in normalized_rows[1:]]
        lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(separator) + " |"]
        lines.extend("| " + " | ".join(row) + " |" for row in body)
        return "\n".join(lines)

    @staticmethod
    def _pdf_to_markdown(
        path: Path,
        *,
        output_dir: Path | None,
        file_prefix: str,
    ) -> tuple[str, list[Path]]:
        """Extract PDF text and embedded images into Markdown attachments."""
        try:
            import fitz
        except ModuleNotFoundError as exc:  # pragma: no cover - optional converter
            raise RuntimeError("pymupdf is required to normalize PDF metadata") from exc

        lines = [f"# {path.stem}"]
        image_paths: list[Path] = []
        with fitz.open(str(path)) as document:
            for page_number, page in enumerate(document, start=1):
                lines.extend((f"\n## Page {page_number}", page.get_text("text").strip()))
                for image_number, image_info in enumerate(page.get_images(full=True)):
                    image = document.extract_image(image_info[0])
                    extension = image.get("ext", "png")
                    image_name = f"{file_prefix}_page{page_number}_{image_number}.{extension}"
                    image_path = BedrockMetadataProfiler._write_attachment(
                        image["image"],
                        output_dir=output_dir,
                        file_name=image_name,
                    )
                    if image_path is None:
                        lines.append(f"_Embedded image {image_name} was not materialized._")
                    else:
                        image_paths.append(image_path)
                        lines.append(f"![{image_name}](assets/{image_name})")
        return "\n".join(lines), image_paths

    @staticmethod
    def _word_to_markdown(
        path: Path,
        *,
        output_dir: Path | None,
        file_prefix: str,
    ) -> tuple[str, list[Path], list[dict[str, Any]]]:
        """Extract Word content in document order and retain original table cells."""
        if path.suffix.lower() == ".doc":
            try:
                import textract
            except ModuleNotFoundError as exc:  # pragma: no cover - optional converter
                raise RuntimeError(
                    "textract is required to normalize legacy .doc metadata"
                ) from exc
            content = textract.process(str(path)).decode("utf-8", errors="replace")
            return f"# {path.stem}\n\n{content}", [], []

        try:
            from docx import Document
            from docx.opc.constants import RELATIONSHIP_TYPE as RT
            from docx.text.paragraph import Paragraph
        except ModuleNotFoundError as exc:  # pragma: no cover - optional converter
            raise RuntimeError("python-docx is required to normalize .docx metadata") from exc

        document = Document(str(path))
        lines = [f"# {path.stem}"]
        tables: list[dict[str, Any]] = []
        section = ""
        table_number = 0
        for block in document.iter_inner_content():
            if isinstance(block, Paragraph):
                if block.text.strip():
                    section = block.text.strip()
                    lines.append(section)
                continue

            table_number += 1
            rows = [
                [""] * row.grid_cols_before
                + [cell.text.strip() for cell in row.cells]
                + [""] * row.grid_cols_after
                for row in block.rows
            ]
            lines.extend((f"\n## Table {table_number}", BedrockMetadataProfiler._markdown_table(rows)))
            if rows:
                tables.append({
                    "table_number": table_number,
                    "section": section,
                    "rows": rows,
                })

        image_paths: list[Path] = []
        for image_number, relationship in enumerate(document.part.rels.values()):
            if relationship.reltype != RT.IMAGE:
                continue
            image_part = relationship.target_part
            extension = Path(str(image_part.partname)).suffix.lstrip(".") or "png"
            image_name = f"{file_prefix}_image{image_number}.{extension}"
            image_path = BedrockMetadataProfiler._write_attachment(
                image_part.blob,
                output_dir=output_dir,
                file_name=image_name,
            )
            if image_path is None:
                lines.append(f"_Embedded image {image_name} was not materialized._")
            else:
                image_paths.append(image_path)
                lines.append(f"![{image_name}](assets/{image_name})")
        return "\n".join(lines), image_paths, tables

    @staticmethod
    def _excel_to_markdown(
        path: Path,
        *,
        output_dir: Path | None,
        file_prefix: str,
        max_rows: int,
    ) -> tuple[str, list[Path], list[dict[str, Any]]]:
        """Render Excel metadata and retain only aggregate fields from PDS profiles."""
        lines = [f"# {path.stem}"]
        image_paths: list[Path] = []
        profile_tables: list[dict[str, Any]] = []

        def append_sheet(title: str, table_number: int, rows: list[list[Any]]) -> None:
            headings = {
                str(value).strip().casefold(): index
                for index, value in enumerate(rows[0] if rows else [])
            }
            if {"file name", "column", "n", "nmiss", "nnonmiss"} <= headings.keys():
                # The PDS aggregate profile also has a Sample column containing example values.
                aggregate_fields = (
                    "file name", "column", "type", "format", "n", "nmiss", "nnonmiss",
                    "pctmissing", "min", "max", "mean", "std",
                )
                indices = [headings[field] for field in aggregate_fields if field in headings]
                rows = [
                    [str(row[index]).strip() if row[index] is not None else "" for index in indices]
                    for row in rows
                ]
                profile_tables.append({"section": title, "table_number": table_number, "rows": rows})
            lines.extend((f"\n## Sheet {title}", BedrockMetadataProfiler._markdown_table(rows)))

        if path.suffix.lower() == ".xlsx":
            try:
                from openpyxl import load_workbook
            except ModuleNotFoundError as exc:  # pragma: no cover - optional converter
                raise RuntimeError("openpyxl is required to normalize .xlsx metadata") from exc
            workbook = load_workbook(path, data_only=True, read_only=False)
            for sheet_number, worksheet in enumerate(workbook.worksheets, start=1):
                rows = [
                    list(row)
                    for row in worksheet.iter_rows(
                        values_only=True, max_row=min(max_rows, worksheet.max_row)
                    )
                ]
                append_sheet(worksheet.title, sheet_number, rows)
                for image_number, image in enumerate(getattr(worksheet, "_images", ())):
                    extension = getattr(image, "format", None) or "png"
                    image_name = f"{file_prefix}_sheet{sheet_number}_{image_number}.{extension}"
                    image_path = BedrockMetadataProfiler._write_attachment(
                        image._data(),
                        output_dir=output_dir,
                        file_name=image_name,
                    )
                    if image_path is not None:
                        image_paths.append(image_path)
                        lines.append(f"![{image_name}](assets/{image_name})")
            workbook.close()
            return "\n".join(lines), image_paths, profile_tables

        try:
            import pandas as pd
        except ModuleNotFoundError as exc:  # pragma: no cover - project dependency
            raise RuntimeError("pandas is required to normalize .xls metadata") from exc
        try:
            sheets = pd.read_excel(path, sheet_name=None, nrows=max_rows)
        except ImportError as exc:  # pragma: no cover - optional converter
            raise RuntimeError("xlrd is required to normalize legacy .xls metadata") from exc
        for sheet_number, (sheet_name, frame) in enumerate(sheets.items(), start=1):
            rows = [list(frame.columns)] + frame.astype(object).where(frame.notna(), "").values.tolist()
            append_sheet(sheet_name, sheet_number, rows)
        return "\n".join(lines), image_paths, profile_tables

    @staticmethod
    def _dat_to_json(path: Path, *, max_rows: int) -> str:
        """Emit metadata-only JSON for a delimited or opaque `.dat` file."""
        try:
            import pandas as pd
        except ModuleNotFoundError as exc:  # pragma: no cover - project dependency
            raise RuntimeError("pandas is required to normalize .dat metadata") from exc
        try:
            frame = pd.read_csv(path, sep=None, engine="python", nrows=max_rows)
            columns = [
                {
                    "name": str(name),
                    "pandas_dtype": str(frame[name].dtype),
                    "sampled_missing": int(frame[name].isna().sum()),
                    "sampled_unique": int(frame[name].nunique(dropna=True)),
                }
                for name in frame.columns
            ]
            payload = {
                "source_file": path.name,
                "format": "dat",
                "summary_library": "pandas",
                "sampled_rows": int(len(frame)),
                "columns": columns,
            }
        except (OSError, UnicodeDecodeError, ValueError, pd.errors.ParserError):
            payload = {
                "source_file": path.name,
                "format": "dat",
                "size_bytes": path.stat().st_size,
                "parse_status": "opaque_or_unsupported",
            }
        return json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2)

    @staticmethod
    def summarize_raw_data_with_pandas(
        path: str | Path,
        *,
        max_rows: int = 256,
    ) -> dict[str, Any]:
        """Build a sanitized Pandas summary without sending raw rows to the SLM."""
        if max_rows < 1:
            raise ValueError("max_rows must be greater than zero")
        input_path = Path(path)
        if not input_path.is_file():
            raise FileNotFoundError(input_path)

        try:
            import pandas as pd
        except ModuleNotFoundError as exc:  # pragma: no cover - Batch image dependency
            raise RuntimeError("pandas is required for the Step 0 metadata summary") from exc

        suffix = input_path.suffix.lower()
        if suffix == ".json":
            frame = pd.read_json(input_path)
        elif suffix in {".xls", ".xlsx"}:
            frame = pd.read_excel(input_path, nrows=max_rows)
        elif suffix == ".sas7bdat":
            with pd.read_sas(input_path, format="sas7bdat", iterator=True) as reader:
                frame = reader.read(max_rows)
        else:
            frame = pd.read_csv(input_path, nrows=max_rows)
        frame = frame.head(max_rows)

        columns: list[dict[str, Any]] = []
        for name in frame.columns:
            series = frame[name]
            non_missing = int(series.notna().sum())
            numeric = pd.to_numeric(series, errors="coerce")
            numeric_non_missing = int(numeric.notna().sum())
            column: dict[str, Any] = {
                "source_feature": str(name),
                "pandas_dtype": str(series.dtype),
                "sampled_non_missing": non_missing,
                "sampled_missing": int(series.isna().sum()),
                "sampled_unique": int(series.nunique(dropna=True)),
                "numeric_parse_rate": round(numeric_non_missing / non_missing, 8)
                if non_missing
                else 0.0,
            }
            columns.append(column)

        return {
            "source_file": input_path.name,
            "summary_library": "pandas",
            "sampled_rows": int(len(frame)),
            "features": columns,
        }

    summarize_tabular_file = summarize_raw_data_with_pandas

    @staticmethod
    def build_metadata_bundle(
        metadata_paths: Sequence[str | Path],
        *,
        source_uris: Sequence[str] = (),
        max_chars_per_file: int = 20_000,
        max_rows: int = 256,
        output_dir: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        """Build the approved non-raw metadata bundle for the SLM prompt."""
        if max_chars_per_file < 1:
            raise ValueError("max_chars_per_file must be greater than zero")
        if max_rows < 1:
            raise ValueError("max_rows must be greater than zero")
        if source_uris and len(source_uris) != len(metadata_paths):
            raise ValueError("source_uris must align one-to-one with metadata_paths")

        normalized_dir = Path(output_dir) if output_dir is not None else None
        bundle: list[dict[str, Any]] = []
        for index, raw_path in enumerate(metadata_paths):
            path = Path(raw_path)
            if not path.is_file():
                raise FileNotFoundError(path)
            item: dict[str, Any] = {
                "source_uri": source_uris[index] if source_uris else None,
                "file_name": Path(source_uris[index]).name if source_uris else path.name,
                "size_bytes": path.stat().st_size,
            }
            suffix = path.suffix.lower()
            image_paths: list[Path] = []
            normalized_file_name: str | None = None
            if suffix == ".pdf":
                content, image_paths = BedrockMetadataProfiler._pdf_to_markdown(
                    path,
                    output_dir=normalized_dir,
                    file_prefix=f"metadata_{index}",
                )
                normalized_file_name = f"{index:03d}_{path.stem}.md"
            elif suffix in {".doc", ".docx"}:
                content, image_paths, tables = BedrockMetadataProfiler._word_to_markdown(
                    path,
                    output_dir=normalized_dir,
                    file_prefix=f"metadata_{index}",
                )
                if tables:
                    item["tables"] = tables
                normalized_file_name = f"{index:03d}_{path.stem}.md"
            elif suffix in {".xls", ".xlsx"}:
                content, image_paths, profile_tables = BedrockMetadataProfiler._excel_to_markdown(
                    path,
                    output_dir=normalized_dir,
                    file_prefix=f"metadata_{index}",
                    max_rows=max_rows,
                )
                if profile_tables:
                    item["profile_tables"] = profile_tables
                normalized_file_name = f"{index:03d}_{path.stem}.md"
            elif suffix == ".dat":
                content = BedrockMetadataProfiler._dat_to_json(path, max_rows=max_rows)
                normalized_file_name = f"{index:03d}_{path.stem}.json"
            elif suffix in _TEXT_METADATA_SUFFIXES:
                with path.open(encoding="utf-8", errors="replace") as stream:
                    content = stream.read(max_chars_per_file + 1)
            else:
                content = None

            if content is None:
                item["content"] = None
                item["content_note"] = "Binary metadata content is not included in this text prompt."
            else:
                item["content"] = content[:max_chars_per_file]
                item["content_truncated"] = len(content) > max_chars_per_file
                if normalized_file_name is not None:
                    normalized_path = BedrockMetadataProfiler._write_normalized_file(
                        content,
                        output_dir=normalized_dir,
                        file_name=normalized_file_name,
                    )
                    if normalized_path is not None:
                        item["normalized_path"] = str(normalized_path)
                if image_paths:
                    item["image_paths"] = [str(image_path) for image_path in image_paths]
            bundle.append(item)
        return bundle

    @staticmethod
    def build_profile_manifest(
        *,
        source_s3_uri: str | None = None,
        source_reference: str | None = None,
        model_name: str,
        schema_summary: Mapping[str, Any],
        features: Sequence[Mapping[str, Any]],
        metadata_s3_uris: Sequence[str] = (),
        profiling_backend: str = "bedrock",
    ) -> dict[str, Any]:
        """Build the pending-human-review profile manifest."""
        if not source_s3_uri and not source_reference:
            raise ValueError("source_s3_uri or source_reference must be provided")
        return {
            "schema_version": "0.1",
            "source_s3_uri": source_s3_uri,
            "source_reference": source_reference or source_s3_uri,
            "model_name": model_name,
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
        model_name: str = DEFAULT_MODEL_NAME,
        region_name: str | None = None,
        max_rows: int = 256,
        s3_interface: AWS_S3_Interface | None = None,
        profiler: BedrockFeatureTypeProfiler | None = None,
    ) -> None:
        if not model_name:
            raise ValueError("model_name must be non-empty")
        if max_rows < 1:
            raise ValueError("max_rows must be greater than zero")
        self.model_name = model_name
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
        input_copy_path: str | Path | None = None,
        metadata_s3_uris: Sequence[str] = (),
        manifest_path: str | Path | None = None,
        feature_types_path: str | Path | None = None,
    ) -> str:
        """Run Step 0 and write its review manifest to S3 or a local path.

        S3 reads and writes use the configured SSE-C customer key. A local
        output path supports runs whose input and artifacts live on mounted
        storage, such as UCloud.
        """
        if (input_s3_uri is None) == (input_path is None):
            raise ValueError("provide exactly one of input_s3_uri or input_path")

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
            output_path = Path(output_s3_uri).expanduser()
        with tempfile.TemporaryDirectory(prefix="vaeql_step0_") as temp_dir:
            if input_path is not None:
                local_input_path = Path(input_path)
                if not local_input_path.is_file():
                    raise FileNotFoundError(local_input_path)
                source_file = local_input_path.name
            else:
                if s3 is None:
                    raise RuntimeError("S3 access is required for an S3 input")
                _, input_key = s3.parse_s3_uri(input_s3_uri or "")
                source_file = Path(input_key).name
                input_suffix = Path(input_key).suffix.lower() or ".csv"
                local_input_path = s3.download_file(
                    input_s3_uri or "",
                    Path(temp_dir) / f"pds_trial_input{input_suffix}",
                )

            metadata_paths: list[Path] = []
            for index, metadata_uri in enumerate(metadata_s3_uris):
                if input_s3_uri is not None and metadata_uri == input_s3_uri:
                    raise ValueError("metadata_s3_uris must exclude the raw input URI")
                if s3 is None:
                    raise RuntimeError("S3 access is required for S3 metadata inputs")
                _, metadata_key = s3.parse_s3_uri(metadata_uri)
                metadata_suffix = Path(metadata_key).suffix.lower() or ".metadata"
                metadata_paths.append(
                    s3.download_file(
                        metadata_uri,
                        Path(temp_dir) / f"metadata_{index}{metadata_suffix}",
                    )
                )

            schema_summary = self.summarize_raw_data_with_pandas(
                local_input_path,
                max_rows=self.max_rows,
            )
            schema_summary["source_file"] = source_file
            metadata_bundle = self.build_metadata_bundle(
                metadata_paths,
                source_uris=metadata_s3_uris,
                max_rows=self.max_rows,
            )
            # S3 locations belong in the manifest and are not needed by Bedrock.
            prompt_metadata = [
                {key: value for key, value in item.items() if key != "source_uri"}
                for item in metadata_bundle
            ]
            profiler = self.profiler
            if profiler is None:
                profiler = BedrockFeatureTypeProfiler(model_name=self.model_name, region_name=self.region_name)
            features = profiler.profile(schema_summary, prompt_metadata)
            manifest = self.build_profile_manifest(
                source_s3_uri=input_s3_uri,
                source_reference=(
                    f"mountpoint://{local_input_path.name}"
                    if input_path is not None
                    else input_s3_uri
                ),
                model_name=self.model_name,
                schema_summary=schema_summary,
                features=features,
                metadata_s3_uris=metadata_s3_uris,
            )
            serialized_manifest = json.dumps(
                manifest, ensure_ascii=True, sort_keys=True, indent=2
            ) + "\n"
            if output_is_s3:
                output_uri = s3.write_json_metadata(manifest, output_bucket, output_key)
            else:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(serialized_manifest, encoding="utf-8")
                output_uri = str(output_path.resolve())
            if manifest_path is not None:
                local_manifest_path = Path(manifest_path)
                local_manifest_path.parent.mkdir(parents=True, exist_ok=True)
                local_manifest_path.write_text(serialized_manifest, encoding="utf-8")
            if feature_types_path is not None:
                write_metadata_json(Path(feature_types_path), manifest["feature_types"])
            if input_copy_path is not None:
                input_copy = Path(input_copy_path)
                input_copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(local_input_path, input_copy)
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
        metadata_s3_uris: Sequence[str] = (),
        sse_customer_key_b64: str | None = None,
        retry_attempts: int | None = 1,
        timeout_seconds: int | None = None,
    ) -> dict[str, Any]:
        """Submit a worker with permission to call Bedrock and access S3."""
        if (input_s3_uri is None) == (input_path is None):
            raise ValueError("provide exactly one of input_s3_uri or input_path")
        if input_s3_uri is not None:
            AWS_S3_Interface.parse_s3_uri(input_s3_uri)
        AWS_S3_Interface.parse_s3_uri(output_s3_uri)

        input_arguments = (
            ["--input-uri", input_s3_uri]
            if input_s3_uri
            else ["--input-path", str(input_path)]
        )
        arguments = [*input_arguments, "--output-uri", output_s3_uri]
        for metadata_uri in metadata_s3_uris:
            arguments.extend(("--metadata-uri", metadata_uri))
        arguments.extend(("--model-name", self.model_name))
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


def write_metadata_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")


def run_feature_type_profiling(
    input_s3_uri: str | None,
    output_s3_uri: str,
    *,
    input_path: str | Path | None = None,
    input_copy_path: str | Path | None = None,
    metadata_s3_uris: Sequence[str] = (),
    model_name: str = DEFAULT_MODEL_NAME,
    region_name: str | None = None,
    max_rows: int = 256,
    manifest_path: str | Path | None = None,
    feature_types_path: str | Path | None = None,
) -> str:
    """Run the Bedrock profiling worker."""
    return BedrockMetadataProfiler(
        model_name=model_name,
        region_name=region_name,
        max_rows=max_rows,
    ).run(
        input_s3_uri,
        output_s3_uri,
        input_path=input_path,
        input_copy_path=input_copy_path,
        metadata_s3_uris=metadata_s3_uris,
        manifest_path=manifest_path,
        feature_types_path=feature_types_path,
    )


def submit_feature_type_profiling_job(
    batch: AWS_Batch_Interface,
    *,
    job_name: str,
    job_queue: str,
    job_definition: str,
    output_s3_uri: str,
    input_s3_uri: str | None = None,
    input_path: str | Path | None = None,
    metadata_s3_uris: Sequence[str] = (),
    model_name: str = DEFAULT_MODEL_NAME,
    sse_customer_key_b64: str | None = None,
    retry_attempts: int | None = 1,
    timeout_seconds: int | None = None,
) -> dict[str, Any]:
    """Submit the Bedrock profiling worker to AWS Batch."""
    return BedrockMetadataProfiler(model_name=model_name).submit(
        batch,
        job_name=job_name,
        job_queue=job_queue,
        job_definition=job_definition,
        output_s3_uri=output_s3_uri,
        input_s3_uri=input_s3_uri,
        input_path=input_path,
        metadata_s3_uris=metadata_s3_uris,
        sse_customer_key_b64=sse_customer_key_b64,
        retry_attempts=retry_attempts,
        timeout_seconds=timeout_seconds,
    )


def main() -> None:
    """Run the Step 0 feature-profiling entry point."""
    parser = argparse.ArgumentParser(description="Profile PDS feature types with Amazon Bedrock")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--input-uri", help="SSE-C-protected input S3 URI")
    input_group.add_argument(
        "--input-path",
        help="Mounted PDS input path available to the AWS Batch worker",
    )
    parser.add_argument(
        "--input-copy-path",
        default=None,
        help="Optional local copy of an S3 input for downstream workflow tasks",
    )
    parser.add_argument(
        "--output-uri",
        required=True,
        help="SSE-C-protected S3 URI or local path for the review manifest",
    )
    parser.add_argument("--manifest-path", default=None, help="Optional local copy of the manifest for workflow channels")
    parser.add_argument("--feature-types-path", help="Optional local Step 1 feature schema")
    parser.add_argument(
        "--metadata-uri",
        action="append",
        default=[],
        help="Approved non-raw metadata S3 URI; repeat for multiple files",
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME, help="Bedrock model ID")
    parser.add_argument("--region-name", default=None)
    parser.add_argument("--max-rows", type=int, default=256)
    args = parser.parse_args()
    run_feature_type_profiling(
        args.input_uri,
        args.output_uri,
        input_path=args.input_path,
        input_copy_path=args.input_copy_path,
        metadata_s3_uris=args.metadata_uri,
        model_name=args.model_name,
        region_name=args.region_name,
        max_rows=args.max_rows,
        manifest_path=args.manifest_path,
        feature_types_path=args.feature_types_path,
    )


if __name__ == "__main__":
    main()
