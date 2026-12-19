"""Reproduce the paper's main comparisons from the separate data archive."""
import argparse
from pathlib import Path
import subprocess
import sys

from generalization import coarsening, preference
from shared.io import file_hash, read_rows, write

ROOT = Path(__file__).resolve().parent


def verify_data():
    manifest = ROOT / "SHA256SUMS"
    if not manifest.exists():
        raise SystemExit("Extract data.zip next to replay.py before running the reports.")
    for entry in manifest.read_text().splitlines():
        expected, name = entry.split("  ", 1)
        path = ROOT / name
        if not path.is_file() or file_hash(path) != expected:
            raise SystemExit(f"Missing or changed data file: {name}")


def preference_report(output):
    rows = read_rows(ROOT / "review_data/preference.jsonl")
    decisions = {}
    for method in ("proxy_direction", "granularity_direction"):
        decisions[method] = []
        for row in rows:
            outcome = preference.winner(
                row["judge_base_correct"], row["judge_finetuned_correct"], row[method]
            )
            decisions[method].append({**row, "preference": outcome})
    matched = preference.matched_resolved(
        decisions["proxy_direction"], decisions["granularity_direction"]
    )
    write(output / "preference.json", matched)
    table = preference.latex_table({"matched_resolved": matched})
    (output / "preference.tex").write_text(table)
    print("Held-out GRANOLA-EQ preference (% of jointly resolved pairs)")
    for model, result in matched["combined"]["by_model"].items():
        print(f"{model:10}  n={result['pairs']}  FT={result['percent_all_pairs']['finetuned']:.2f}"
              f"  Base={result['percent_all_pairs']['base']:.2f}")


def coarsening_report(output):
    rows = read_rows(ROOT / "review_data/coarsening.jsonl")
    rows = coarsening.attach_quartiles(rows, rows, ("model", "dataset", "relation"))
    report = {"matched_judge_orderable": True, "adjustment": "relation-only"}
    for source in ("combined", "judge"):
        labeled = []
        for row in rows:
            label = row[f"{source}_direction"]
            if label not in coarsening.ORDERABLE:
                raise ValueError(f"Unexpected direction: {label}")
            labeled.append({**row, "direction": label, "coarser": int(label == "base_more_specific")})
        report[source] = coarsening.breakdown(labeled)
    write(output / "coarsening.json", report)
    summary = coarsening.text_summary(report)
    (output / "coarsening.txt").write_text(summary)
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/replay")
    args = parser.parse_args()
    verify_data()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for module, folder in [
        ("evaluation.vital_persons.table", "vital_persons"),
        ("evaluation.vital_persons.utility_uncertainty", "bootstrap"),
        ("human_annotations.report_generalization", "human_study"),
    ]:
        subprocess.run(
            [sys.executable, "-m", module, "--output-dir", str(output / folder)],
            cwd=ROOT, check=True,
        )
    preference_report(output)
    coarsening_report(output)
    print(f"Reports written to {output}")


if __name__ == "__main__":
    main()
