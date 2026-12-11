"""Command-line entry point for Step 1 tabular preprocessing."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..conf.feat_types import FeaturesTypeDict
from .feat_preprocessor import FeaturePreprocessor


def _jsonable_feature_dict(feature_dict: FeaturesTypeDict) -> dict[str, Any]:
    """Convert the set-based feature schema to stable JSON values."""
    result: dict[str, Any] = {}
    for key, value in feature_dict.items():
        if isinstance(value, set):
            result[key] = sorted(value)
        elif isinstance(value, dict):
            result[key] = {
                name: sorted(categories) if isinstance(categories, set) else categories
                for name, categories in sorted(value.items())
            }
        else:
            result[key] = value
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess a tabular CSV and write the Step 1 bundle used by Steps 2 and 3."
    )
    parser.add_argument("--input-csv", required=True, help="Local CSV path or SSE-C S3 URI")
    parser.add_argument("--aws-region", help="AWS region for S3 input")
    parser.add_argument("--feature-types-json", type=Path, required=True)
    parser.add_argument(
        "--missing-mechanism",
        choices=("MCAR", "MAR", "MNAR"),
        required=True,
    )
    parser.add_argument("--missing-rate", type=float, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _read_input_csv(source: str, aws_region: str | None) -> pd.DataFrame:
    if not source.startswith("s3://"):
        return pd.read_csv(source)

    from ..util.AWS_Batch_interface import SSE_CUSTOMER_KEY_ENV_VAR
    from ..util.AWS_S3_interface import AWS_S3_Interface

    key = os.environ.get(SSE_CUSTOMER_KEY_ENV_VAR)
    if not key:
        raise RuntimeError(f"{SSE_CUSTOMER_KEY_ENV_VAR} is required for S3 input")
    s3 = AWS_S3_Interface(sse_customer_key_b64=key, region_name=aws_region)
    with tempfile.TemporaryDirectory(prefix="vaeql_step1_") as scratch:
        local_csv = s3.download_file(source, Path(scratch) / "raw_input.csv")
        return pd.read_csv(local_csv)


def main() -> None:
    args = parse_args()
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
    matrix = tensor.detach().cpu().numpy()
    if preprocessor.missingness_mask is None:
        raise RuntimeError("Preprocessing completed without producing a missingness mask.")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = [spec.name for spec in feature_specs]
    pd.DataFrame(matrix, columns=columns).to_csv(output_dir / "preprocessed.csv", index=False)
    np.save(output_dir / "missingness_mask.npy", preprocessor.missingness_mask, allow_pickle=False)
    with (output_dir / "feature_dict.json").open("w", encoding="utf-8") as file:
        json.dump(_jsonable_feature_dict(feature_dict), file, indent=2)
    with (output_dir / "ordered_feature_specs.json").open("w", encoding="utf-8") as file:
        json.dump([spec._asdict() for spec in feature_specs], file, indent=2)

    print(json.dumps({
        "output_dir": str(output_dir),
        "rows": int(matrix.shape[0]),
        "columns": int(matrix.shape[1]),
        "mask_counts": {
            str(mask_type): int(np.count_nonzero(preprocessor.missingness_mask == mask_type))
            for mask_type in (0, 1, 2)
        },
    }, indent=2))


if __name__ == "__main__":
    main()
