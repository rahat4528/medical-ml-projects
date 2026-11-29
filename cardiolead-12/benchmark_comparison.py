"""Compare fold-10 PTB-XL test results against sourced benchmark reference numbers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import yaml

BENCHMARK_TASKS = ("superdiagnostic", "subdiagnostic", "rhythm", "all")


def build_comparison_table(
    results_dir: Path,
    reference_path: Path,
) -> str:
    """Build a markdown comparison table for tasks present in the PTB-XL benchmark paper."""
    with Path(reference_path).open("r", encoding="utf-8") as f:
        ref_data: Dict[str, Any] = yaml.safe_load(f)["tasks"]

    lines = [
        "| Task | Fold-10 Macro AUROC | Reference Macro AUROC | Source | Verify |",
        "| :--- | :---: | :---: | :--- | :---: |",
    ]
    for task in BENCHMARK_TASKS:
        entry = ref_data.get(task, {})
        ref_score = entry.get("reference_macro_auroc")
        source = entry.get("source", "Unspecified")
        verify_flag = "verify before publishing" if entry.get("verify", True) else "verified"

        metrics_file = Path(results_dir) / f"test_metrics_{task}.json"
        if metrics_file.exists():
            data = json.loads(metrics_file.read_text(encoding="utf-8"))
            our_score = f"{data['macro_auroc']:.4f}"
        else:
            our_score = "not run yet"

        ref_str = f"{ref_score:.4f}" if isinstance(ref_score, (int, float)) else "null"
        lines.append(f"| `{task}` | {our_score} | {ref_str} | {source} | {verify_flag} |")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare cardiolead-12 results to PTB-XL benchmark.")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument(
        "--reference",
        type=str,
        default=str(Path(__file__).with_name("benchmark_reference.yaml")),
    )
    args = parser.parse_args()
    print(build_comparison_table(Path(args.results_dir), Path(args.reference)))


if __name__ == "__main__":
    main()
