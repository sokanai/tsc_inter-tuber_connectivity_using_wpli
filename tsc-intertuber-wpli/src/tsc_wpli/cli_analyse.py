from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .primary_analysis import (
    build_pair_statistics,
    build_patient_statistics,
    build_primary_pair_data,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the prespecified primary wPLI group analyses from a private manifest."
    )
    parser.add_argument("--manifest", required=True, type=Path, help="Private studies.csv manifest.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--write-pair-data",
        action="store_true",
        help="Write extracted pair-level observations as a compressed CSV.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.manifest.exists():
        raise FileNotFoundError(args.manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pair_data, audit = build_primary_pair_data(args.manifest)
    pair_statistics = build_pair_statistics(pair_data)
    patient_values, patient_statistics = build_patient_statistics(pair_data)

    pair_statistics.to_csv(args.output_dir / "primary_pair_statistics.csv", index=False)
    patient_statistics.to_csv(args.output_dir / "primary_patient_statistics.csv", index=False)
    patient_values.to_csv(args.output_dir / "patient_medians.csv", index=False)
    audit.to_csv(args.output_dir / "input_audit.csv", index=False)

    if args.write_pair_data:
        pair_data.to_csv(args.output_dir / "pair_data.csv.gz", index=False, compression="gzip")

    with pd.ExcelWriter(args.output_dir / "primary_wpli_statistics.xlsx", engine="openpyxl") as writer:
        pair_statistics.to_excel(writer, index=False, sheet_name="Pair_level_tests")
        patient_statistics.to_excel(writer, index=False, sheet_name="Patient_level_tests")
        patient_values.to_excel(writer, index=False, sheet_name="Patient_medians")
        audit.to_excel(writer, index=False, sheet_name="Input_audit")

    print(f"Saved primary wPLI outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
