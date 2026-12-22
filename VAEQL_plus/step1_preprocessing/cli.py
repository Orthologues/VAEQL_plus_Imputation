"""Command-line entry point for Step 1 tabular preprocessing.

Call tree::

    main()
    ├── parse_args()
    ├── _read_input_csv()
    │   └── _s3_interface() → AWS_S3_Interface.download_file()  [S3 input]
    ├── FeaturesTypeDict.create()
    ├── FeaturePreprocessor(...).preprocess()
    │   ├── _validate_columns()
    │   ├── _build_preprocessed_dataframe()
    │   │   ├── preprocess_*_features() → _transform_*(...) or _row_index()
    │   ├── _apply_prefill_and_pyampute()
    │   │   └── _compute_placeholder_values()  [source-missing cells]
    │   ├── _fill_amputed_placeholders()
    │   │   └── _compute_placeholder_values()  [newly amputed cells]
    │   └── _build_ordered_feature_ordered_feats()
    ├── write the model-input matrix, mask, and ordered feature specifications
    ├── copy Step 0's feature_types.json into the bundle
    ├── retain Step 0's metadata.json when it is available
    ├── write step1_log.json into the bundle
    └── _upload_output_bundle() → AWS_S3_Interface.upload_file()  [S3 output]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..conf.feat_types import FeaturesTypeDict
from .feat_preprocessor import FeaturePreprocessor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess a tabular CSV and write the Step 1 bundle used by Steps 2 and 3."
    )
    parser.add_argument("--input-csv", required=True, help="Local CSV path or SSE-C S3 URI")
    parser.add_argument("--aws-region", help="AWS region for S3 input")
    parser.add_argument("--feature-types-json", type=Path, required=True)
    parser.add_argument(
        "--step0-metadata-json",
        type=Path,
        help="Optional Step 0 profiling manifest to retain in the output bundle",
    )
    parser.add_argument(
        "--missing-mechanism",
        choices=("MCAR", "MAR", "MNAR"),
        required=True,
    )
    parser.add_argument("--missing-rate", type=float, required=True)
    output_group = parser.add_mutually_exclusive_group(required=True)
    output_group.add_argument(
        "--output-dir",
        type=Path,
        help="Local directory for the Step 1 output bundle; Nextflow manages artifact publication",
    )
    output_group.add_argument(
        "--output-uri",
        help="SSE-C-protected S3 prefix under which to upload the Step 1 output bundle",
    )
    args = parser.parse_args()
    if (args.input_csv.startswith("s3://") or args.output_uri is not None) and not args.aws_region:
        parser.error("--aws-region is required when an input or output uses S3")
    if args.output_uri is not None:
        from ..util.AWS_S3_interface import AWS_S3_Interface
        try:
            AWS_S3_Interface.parse_s3_uri(args.output_uri)
        except ValueError as exc:
            parser.error(f"--output-uri must be an S3 prefix: {exc}")
    return args


def _read_input_csv(source: str, aws_region: str | None) -> pd.DataFrame:
    if not source.startswith("s3://"):
        return pd.read_csv(source)

    s3 = _s3_interface(aws_region)
    with tempfile.TemporaryDirectory(prefix="vaeql_step1_") as temp_dir:
        local_csv = s3.download_file(source, Path(temp_dir) / "raw_input.csv")
        return pd.read_csv(local_csv)


def _s3_interface(aws_region: str | None):
    from ..util.AWS_Batch_interface import SSE_CUSTOMER_KEY_ENV_VAR
    from ..util.AWS_S3_interface import AWS_S3_Interface

    key = os.environ.get(SSE_CUSTOMER_KEY_ENV_VAR)
    if not key:
        raise RuntimeError(f"{SSE_CUSTOMER_KEY_ENV_VAR} is required for S3 input or output")
    return AWS_S3_Interface(sse_customer_key_b64=key, region_name=aws_region)


def _write_output_bundle(
    output_dir: Path,
    model_input: np.ndarray,
    feature_specs: list[Any],
    feature_types_path: Path,
    step0_metadata_path: Path | None,
    missingness_mask: np.ndarray,
    step1_log: dict[str, Any],
) -> None:
    """Write the placeholder-filled, synthetically amputed model-input bundle.

    The aligned mask marks observed cells as 0, source-missing cells as 1,
    and newly amputed cells as 2. This bundle does not contain a separate
    unamputated reference matrix. The Step 0 profiling manifest is copied when
    its path is available.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = [spec.name for spec in feature_specs]
    pd.DataFrame(model_input, columns=columns).to_csv(output_dir / "preprocessed.csv", index=False)
    np.save(output_dir / "missingness_mask.npy", missingness_mask, allow_pickle=False)
    schema_copy = output_dir / "feature_types.json"
    if feature_types_path.resolve() != schema_copy.resolve():
        shutil.copyfile(feature_types_path, schema_copy)
    if step0_metadata_path is not None:
        metadata_copy = output_dir / "metadata.json"
        if step0_metadata_path.resolve() != metadata_copy.resolve():
            shutil.copyfile(step0_metadata_path, metadata_copy)
    with (output_dir / "ordered_feature_specs.json").open("w", encoding="utf-8") as file:
        json.dump([spec._asdict() for spec in feature_specs], file, indent=2)
    with (output_dir / "step1_log.json").open("w", encoding="utf-8") as file:
        json.dump(step1_log, file, indent=2)


def _upload_output_bundle(
    output_dir: Path,
    output_uri: str,
    aws_region: str | None,
) -> None:
    s3 = _s3_interface(aws_region)
    output_bucket, output_prefix = s3.parse_s3_uri(output_uri)
    output_prefix = output_prefix.rstrip("/")
    for artifact_path in sorted(output_dir.iterdir()):
        if artifact_path.is_file():
            s3.upload_file(
                source_file_path=artifact_path,
                output_bucket=output_bucket,
                output_object_path=f"{output_prefix}/{artifact_path.name}",
            )


def main() -> None:
    args = parse_args()
    step0_metadata_path = args.step0_metadata_json
    if step0_metadata_path is None:
        sibling_metadata_path = args.feature_types_json.with_name("metadata.json")
        if sibling_metadata_path.is_file():
            step0_metadata_path = sibling_metadata_path
    if step0_metadata_path is not None and not step0_metadata_path.is_file():
        raise FileNotFoundError(step0_metadata_path)

    raw_data = _read_input_csv(args.input_csv, args.aws_region)
    feature_dict = FeaturesTypeDict.create(str(args.feature_types_json))
    if set(raw_data.columns) != feature_dict["all_feats"]:
        raise ValueError("The CSV header and feature schema must cover the same columns")
    preprocessor = FeaturePreprocessor(
        feat_dict=feature_dict,
        missing_mechanism=args.missing_mechanism,
        missing_rate=args.missing_rate,
        input_df=raw_data,
    )
    tensor, feature_specs = preprocessor.preprocess()
    # This is X0 after feature transforms, synthetic amputation, and placeholder filling.
    model_input = tensor.detach().cpu().numpy()
    if preprocessor.missingness_mask is None:
        raise RuntimeError("Preprocessing completed without producing a missingness mask.")

    step1_log = {
        "rows": int(model_input.shape[0]),
        "columns": int(model_input.shape[1]),
        "preprocessing_config": {
            "missing_mechanism": args.missing_mechanism,
            "missing_rate": args.missing_rate,
        },
        "mask_counts": {
            str(mask_type): int(np.count_nonzero(preprocessor.missingness_mask == mask_type))
            for mask_type in (0, 1, 2)
        },
    }
    if args.output_dir is not None:
        step1_log["output_dir"] = str(args.output_dir)
        _write_output_bundle(
            args.output_dir,
            model_input,
            feature_specs,
            args.feature_types_json,
            step0_metadata_path,
            preprocessor.missingness_mask,
            step1_log,
        )
    else:
        step1_log["output_uri"] = args.output_uri
        with tempfile.TemporaryDirectory(prefix="vaeql_step1_output_") as temp_dir:
            local_output_dir = Path(temp_dir) / "step1_bundle"
            _write_output_bundle(
                local_output_dir,
                model_input,
                feature_specs,
                args.feature_types_json,
                step0_metadata_path,
                preprocessor.missingness_mask,
                step1_log,
            )
            _upload_output_bundle(
                local_output_dir,
                args.output_uri,
                args.aws_region,
            )


if __name__ == "__main__":
    main()
