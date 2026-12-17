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
    locally_write_json_metadata,
)


def profile_with_codex(
    documents: Sequence[Path],
    output_dir: Path,
    *,
    input_path: Path | None = None,
    model_id: str | None = None,
) -> None:
    """Profile one dataset from approved documents and an optional column summary."""
    # Prevent the raw dataset from also being sent as metadata document text.
    if input_path is not None and any(path.resolve() == input_path.resolve() for path in documents):
        raise ValueError("Pass the raw dataset through input_path only")
    schema_summary = None
    source_features = None
    if input_path is not None:
        schema_summary = BedrockMetadataProfiler.summarize_raw_data_with_pandas(input_path)
        source_features = [column["source_feature"] for column in schema_summary["features"]]
        if not source_features:
            raise ValueError("The source table contains no features")
    metadata = BedrockMetadataProfiler.build_metadata_bundle(documents)
    if not metadata:
        raise ValueError("Provide data dictionaries or aggregate statistics in readable documents")
    
    prompt = (
        "Use only the supplied column summaries and documentation. Return the JSON "
        "directly without calling tools.\n\n"
        + BedrockFeatureTypeProfiler.build_profiling_prompt(schema_summary, metadata)
    )

    env = os.environ.copy()
    # Require the cached ChatGPT login; do not pass inherited credentials to Codex.
    for name in ("OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_ACCESS_TOKEN"):
        env.pop(name, None)

    try:
        login = subprocess.run(
            ["codex", "login", "status"], env=env, capture_output=True, text=True
        )
    except FileNotFoundError as exc:
        raise RuntimeError("Install the Codex CLI and sign in with ChatGPT using codex login") from exc
    login_output = (login.stdout + login.stderr).strip().lower()
    if login.returncode or "logged in using chatgpt" not in login_output:
        raise RuntimeError("Sign in to the local Codex CLI with ChatGPT using codex login")

    with tempfile.TemporaryDirectory(prefix="vaeql_codex_profile_") as workspace:
        response_path = Path(workspace) / "response.json"
        command = [
            "codex", "exec", "--ephemeral", "--skip-git-repo-check",
            "--sandbox", "read-only", "--cd", workspace,
            "-c", 'model_provider="openai"',
            "--output-last-message", str(response_path),
        ]
        if model_id is not None:
            command.extend(("--model", model_id))
        result = subprocess.run(
            # "-" tells Codex to read the prompt from standard input
            [*command, "-"], input=prompt, env=env, capture_output=True, text=True
        )
        if result.returncode or not response_path.is_file():
            raise RuntimeError(f"Local Codex profiling did not produce a response (exit {result.returncode})")
        features = BedrockFeatureTypeProfiler.parse_profile_response(
            response_path.read_text(encoding="utf-8"), source_features
        )

    manifest = BedrockMetadataProfiler.build_profile_manifest(
        source_reference=f"local-table://{input_path.name}" if input_path is not None else "local-documents",
        model_id=model_id,
        schema_summary={**(schema_summary or {}), "documents": [path.name for path in documents]},
        features=features,
        profiling_backend="codex",
    )
    locally_write_json_metadata(output_dir / "metadata.json", manifest)
    locally_write_json_metadata(output_dir / "feature_types.json", manifest["feature_types"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare PDS feature metadata with local Codex")
    parser.add_argument("--document", type=Path, action="append", required=True)
    parser.add_argument("--input-path", type=Path, help="Source table used to match the supplied documents")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", help="Optional model identifier enabled for your Codex subscription")
    args = parser.parse_args()
    profile_with_codex(args.document, args.output_dir, input_path=args.input_path, model_id=args.model_id)


if __name__ == "__main__":
    main()
