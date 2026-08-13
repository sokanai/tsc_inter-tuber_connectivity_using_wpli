from __future__ import annotations

import argparse
from pathlib import Path

from .connectivity import (
    BANDSET_A,
    BANDSET_B,
    build_epochs,
    compute_band_wpli,
    crop_segment,
    distance_adjust_wpli,
    load_bipolar_edf,
    pairwise_distances,
    preprocess_raw,
    read_midpoint_coordinates,
    write_wpli_workbook,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute band-limited wPLI and distance-adjusted wPLI from bipolar SEEG."
    )
    parser.add_argument("--edf", required=True, type=Path, help="Private bipolar EDF file.")
    parser.add_argument(
        "--coordinates",
        required=True,
        type=Path,
        help="Private TSV of bipolar-channel midpoint coordinates (name, x, y, z).",
    )
    parser.add_argument("--subject-id", required=True, help="Deidentified subject/study label for local outputs.")
    parser.add_argument("--output", required=True, type=Path, help="Output XLSX workbook.")
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--duration-sec", type=float, default=1200.0)
    parser.add_argument("--epoch-sec", type=float, default=10.0)
    parser.add_argument("--step-sec", type=float, default=5.0)
    parser.add_argument("--highpass", type=float, default=0.5)
    parser.add_argument("--lowpass", type=float, default=300.0)
    parser.add_argument("--notch-base", type=float, default=60.0)
    parser.add_argument("--multitaper-bandwidth", type=float, default=2.0)
    parser.add_argument("--method", choices=["wpli", "wpli2_debiased"], default="wpli")
    parser.add_argument("--coordinate-units", choices=["auto", "mm", "m"], default="auto")
    parser.add_argument("--min-distance-pairs", type=int, default=20)
    parser.add_argument(
        "--skip-filtering",
        action="store_true",
        help="Use only when the EDF has already undergone the study filtering procedure.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.edf.exists():
        raise FileNotFoundError(args.edf)
    if not args.coordinates.exists():
        raise FileNotFoundError(args.coordinates)

    raw = load_bipolar_edf(args.edf)
    if not args.skip_filtering:
        raw = preprocess_raw(
            raw,
            highpass=args.highpass,
            lowpass=args.lowpass,
            notch_base=args.notch_base,
        )
    segment = crop_segment(raw, start_sec=args.start_sec, duration_sec=args.duration_sec)
    epochs = build_epochs(
        segment,
        epoch_length_sec=args.epoch_sec,
        step_sec=args.step_sec,
    )

    bandset_a_raw = compute_band_wpli(
        epochs,
        BANDSET_A,
        method=args.method,
        multitaper_bandwidth=args.multitaper_bandwidth,
    )
    bandset_b_raw = compute_band_wpli(
        epochs,
        BANDSET_B,
        method=args.method,
        multitaper_bandwidth=args.multitaper_bandwidth,
    )

    coordinates = read_midpoint_coordinates(args.coordinates, units=args.coordinate_units)
    distances = pairwise_distances(list(epochs.ch_names), coordinates)
    bandset_a_adjusted, r2_a = distance_adjust_wpli(
        bandset_a_raw,
        distances,
        min_valid_pairs=args.min_distance_pairs,
    )
    bandset_b_adjusted, r2_b = distance_adjust_wpli(
        bandset_b_raw,
        distances,
        min_valid_pairs=args.min_distance_pairs,
    )

    metadata: dict[str, object] = {
        "subject_id": args.subject_id,
        "input_edf_basename": args.edf.name,
        "coordinate_file_basename": args.coordinates.name,
        "sampling_frequency_hz": float(segment.info["sfreq"]),
        "n_channels": len(epochs.ch_names),
        "n_epochs": len(epochs),
        "epoch_length_sec": args.epoch_sec,
        "step_sec": args.step_sec,
        "start_sec": args.start_sec,
        "duration_sec": args.duration_sec,
        "connectivity_method": args.method,
        "multitaper_bandwidth_hz": args.multitaper_bandwidth,
        "distance_model": "wPLI ~ log(Euclidean distance)",
        "distance_units": "mm",
        "min_valid_pairs_for_distance_model": args.min_distance_pairs,
    }
    metadata.update({f"distance_R2_bandset_A_{band}": value for band, value in r2_a.items()})
    metadata.update({f"distance_R2_bandset_B_{band}": value for band, value in r2_b.items()})

    write_wpli_workbook(
        args.output,
        bandset_a_raw=bandset_a_raw,
        bandset_b_raw=bandset_b_raw,
        distances=distances,
        bandset_a_adjusted=bandset_a_adjusted,
        bandset_b_adjusted=bandset_b_adjusted,
        metadata=metadata,
    )
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
