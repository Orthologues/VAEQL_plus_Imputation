"""Prepare a Step 0 metadata bundle locally using a ChatGPT Codex sign-in."""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

from .bedrock_profiling import (
    BedrockFeatureTypeProfiler,
    BedrockMetadataProfiler,
    write_metadata_json,
)


def profile_with_codex(
    documents: Sequence[Path],
    output_dir: Path,
    *,
    input_path: Path | None = None,
    model_name: str | None = None,
) -> None:
    """Profile one dataset from approved documents and an optional column summary."""
    if input_path is not None and any(path.resolve() == input_path.resolve() for path in documents):
        raise ValueError("Pass the raw dataset through input_path only")
    metadata = BedrockMetadataProfiler.build_metadata_bundle(documents)
    if not metadata or any(not item["content"] for item in metadata):
        raise ValueError("Provide data dictionaries with readable text or spreadsheet content")

    schema_summary = None
    source_features = None
    if input_path is not None:
        schema_summary = BedrockMetadataProfiler.summarize_tabular_file(input_path)
        source_features = [column["source_feature"] for column in schema_summary["features"]]
        if not source_features:
            raise ValueError("The source table contains no features")
        metadata = BedrockFeatureTypeProfiler.select_metadata_for_source_table(schema_summary, metadata)
    prompt = (
        "Use only the supplied column summaries and documentation. Return the JSON "
        "directly without calling tools.\n\n"
        + BedrockFeatureTypeProfiler.build_profiling_prompt(schema_summary, metadata)
    )

    env = os.environ.copy()
    for name in ("OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_ACCESS_TOKEN"):
        env.pop(name, None)

    try:
        login = subprocess.run(
            ["codex", "login", "status"], env=env, capture_output=True, text=True
        )
    except FileNotFoundError as exc:
        raise RuntimeError("Install the Codex CLI and sign in with ChatGPT using codex login") from exc
    if login.returncode or "logged in using chatgpt" not in (login.stdout + login.stderr).lower():
        raise RuntimeError("Sign in to the local Codex CLI with ChatGPT using codex login")

    with tempfile.TemporaryDirectory(prefix="vaeql_codex_profile_") as workspace:
        response_path = Path(workspace) / "response.json"
        command = [
            "codex", "exec", "--ephemeral", "--skip-git-repo-check",
            "--sandbox", "read-only", "--cd", workspace,
            "-c", 'model_provider="openai"',
            "--output-last-message", str(response_path),
        ]
        if model_name is not None:
            command.extend(("--model", model_name))
        result = subprocess.run(
            [*command, "-"], input=prompt, env=env, capture_output=True, text=True
        )
        if result.returncode or not response_path.is_file():
            raise RuntimeError(f"Local Codex profiling did not produce a response (exit {result.returncode})")
        features = BedrockFeatureTypeProfiler.parse_profile_response(
            response_path.read_text(encoding="utf-8"), source_features
        )

    manifest = BedrockMetadataProfiler.build_profile_manifest(
        source_reference=f"local-table://{input_path.name}" if input_path is not None else "local-documents",
        model_name=model_name or "codex-configured-model",
        schema_summary={**(schema_summary or {}), "documents": [path.name for path in documents]},
        features=features,
        profiling_backend="codex",
    )
    write_metadata_json(output_dir / "manifest.json", manifest)
    write_metadata_json(output_dir / "feature_types.json", manifest["feature_types"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare PDS feature metadata with local Codex")
    parser.add_argument("--document", type=Path, action="append", required=True)
    parser.add_argument("--input-path", type=Path, help="Source table used to match the supplied documents")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", help="Optional model enabled for your Codex subscription")
    args = parser.parse_args()
    profile_with_codex(args.document, args.output_dir, input_path=args.input_path, model_name=args.model)


if __name__ == "__main__":
    main()
