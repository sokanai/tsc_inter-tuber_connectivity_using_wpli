from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Mapping
import warnings

import mne
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


@dataclass(frozen=True)
class BandSpec:
    name: str
    fmin: float
    fmax: float


BANDSET_A: tuple[BandSpec, ...] = (
    BandSpec("Delta", 0.5, 3.9),
    BandSpec("Theta", 4.0, 7.9),
    BandSpec("Alpha", 8.0, 13.9),
    BandSpec("Beta", 14.0, 29.9),
    BandSpec("Gamma", 30.0, 79.9),
    BandSpec("HFA", 80.0, 299.9),
)

BANDSET_B: tuple[BandSpec, ...] = (
    BandSpec("Slow", 0.5, 13.9),
    BandSpec("Fast", 14.0, 79.9),
    BandSpec("HFA", 80.0, 299.9),
)


def normalise_channel(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().upper().replace(" ", "")


def load_bipolar_edf(path: Path) -> mne.io.BaseRaw:
    raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
    picks = [index for index, name in enumerate(raw.ch_names) if "-" in name]
    if not picks:
        raise RuntimeError(
            "No bipolar channels were found. Expected bipolar labels containing '-'."
        )
    raw.pick(picks)
    return raw


def preprocess_raw(
    raw: mne.io.BaseRaw,
    *,
    highpass: float = 0.5,
    lowpass: float = 300.0,
    notch_base: float = 60.0,
    drop_flat_variance: float = 1e-20,
) -> mne.io.BaseRaw:
    """Apply the filtering used before wPLI estimation in the study workflow."""
    processed = raw.copy()
    sfreq = float(processed.info["sfreq"])
    nyquist = sfreq / 2.0

    notch_freqs = np.arange(notch_base, nyquist - 1e-6, notch_base)
    if notch_freqs.size:
        processed.notch_filter(
            freqs=notch_freqs,
            picks="all",
            method="spectrum_fit",
            verbose=False,
        )

    supported_lowpass = min(lowpass, 0.9 * nyquist)
    if supported_lowpass <= highpass:
        raise ValueError(
            f"Sampling frequency {sfreq:g} Hz cannot support the requested filter range."
        )
    processed.filter(
        l_freq=highpass,
        h_freq=supported_lowpass,
        picks="all",
        method="iir",
        verbose=False,
    )

    data = processed.get_data()
    variances = np.var(data, axis=1)
    bad_indices = np.where(~np.isfinite(variances) | (variances < drop_flat_variance))[0]
    if bad_indices.size:
        processed.drop_channels([processed.ch_names[index] for index in bad_indices])

    return processed


def crop_segment(
    raw: mne.io.BaseRaw,
    *,
    start_sec: float = 0.0,
    duration_sec: float = 1200.0,
) -> mne.io.BaseRaw:
    if start_sec < 0 or duration_sec <= 0:
        raise ValueError("start_sec must be >= 0 and duration_sec must be > 0.")
    stop_sec = start_sec + duration_sec
    available = raw.n_times / float(raw.info["sfreq"])
    if stop_sec > available + 1e-6:
        raise ValueError(
            f"Requested segment ends at {stop_sec:.3f} s, but recording duration is "
            f"{available:.3f} s."
        )
    return raw.copy().crop(tmin=start_sec, tmax=stop_sec, include_tmax=False)


def build_epochs(
    raw: mne.io.BaseRaw,
    *,
    epoch_length_sec: float = 10.0,
    step_sec: float = 5.0,
) -> mne.Epochs:
    sfreq = float(raw.info["sfreq"])
    window = int(round(epoch_length_sec * sfreq))
    hop = int(round(step_sec * sfreq))
    if window <= 0 or hop <= 0:
        raise ValueError("epoch_length_sec and step_sec must be positive.")

    starts = np.arange(0, raw.n_times - window + 1, hop, dtype=int)
    if starts.size == 0:
        raise RuntimeError("Recording is too short for the requested epoching parameters.")

    continuous = raw.get_data()
    epoched = np.stack([continuous[:, start : start + window] for start in starts], axis=0)
    return mne.EpochsArray(epoched, info=raw.info.copy(), verbose=False)


def _supported_bands(
    bands: tuple[BandSpec, ...],
    sfreq: float,
) -> tuple[BandSpec, ...]:
    """Keep prespecified bands only when the complete band is below Nyquist."""
    nyquist = sfreq / 2.0
    supported: list[BandSpec] = []
    for band in bands:
        if band.fmax >= nyquist:
            warnings.warn(
                f"Skipping {band.name} ({band.fmin}-{band.fmax} Hz): "
                f"Nyquist frequency is {nyquist:g} Hz."
            )
            continue
        supported.append(band)
    return tuple(supported)


def compute_band_wpli(
    epochs: mne.Epochs,
    bands: tuple[BandSpec, ...],
    *,
    method: str = "wpli",
    multitaper_bandwidth: float = 2.0,
) -> pd.DataFrame:
    """Compute band-averaged wPLI for every unique bipolar-channel pair."""
    try:
        from mne_connectivity import spectral_connectivity_epochs
    except ImportError as error:
        raise ImportError(
            "mne-connectivity is required. Install the project with `pip install -e .`."
        ) from error

    channel_names = list(epochs.ch_names)
    if len(channel_names) < 2:
        raise RuntimeError("At least two bipolar channels are required.")

    pairs = list(combinations(range(len(channel_names)), 2))
    first = np.asarray([pair[0] for pair in pairs], dtype=int)
    second = np.asarray([pair[1] for pair in pairs], dtype=int)

    frames: list[pd.DataFrame] = []
    for band in _supported_bands(bands, float(epochs.info["sfreq"])):
        connectivity = spectral_connectivity_epochs(
            epochs,
            method=method,
            mode="multitaper",
            fmin=band.fmin,
            fmax=band.fmax,
            faverage=True,
            mt_bandwidth=multitaper_bandwidth,
            indices=(first, second),
            verbose=False,
        )
        values = np.asarray(connectivity.get_data())
        while values.ndim > 1:
            values = np.nanmean(values, axis=-1)
        values = values.reshape(-1).astype(float)
        values[~np.isfinite(values)] = np.nan

        frames.append(
            pd.DataFrame(
                {
                    "Chan_A": [channel_names[i] for i, _ in pairs],
                    "Chan_B": [channel_names[j] for _, j in pairs],
                    "wPLI": values,
                    "Band": band.name,
                    "fmin": band.fmin,
                    "fmax": band.fmax,
                }
            )
        )

    if not frames:
        return pd.DataFrame(columns=["Chan_A", "Chan_B", "wPLI", "Band", "fmin", "fmax"])
    return pd.concat(frames, ignore_index=True)


def read_midpoint_coordinates(
    path: Path,
    *,
    units: str = "auto",
) -> pd.DataFrame:
    """Read bipolar-channel midpoint coordinates and return coordinates in millimetres."""
    table = pd.read_csv(path, sep="\t")
    column_map = {str(column).strip().lower(): column for column in table.columns}
    required = {"name", "x", "y", "z"}
    if not required.issubset(column_map):
        missing = sorted(required - set(column_map))
        raise ValueError(f"Coordinate file is missing columns: {missing}")

    result = table[
        [column_map["name"], column_map["x"], column_map["y"], column_map["z"]]
    ].copy()
    result.columns = ["name", "x", "y", "z"]
    result["name"] = result["name"].map(normalise_channel)
    for column in ["x", "y", "z"]:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result = result.dropna(subset=["x", "y", "z"]).drop_duplicates("name", keep="first")

    if units not in {"auto", "mm", "m"}:
        raise ValueError("units must be one of: auto, mm, m")
    if units == "m":
        scale = 1000.0
    elif units == "mm":
        scale = 1.0
    else:
        median_abs = float(np.nanmedian(np.abs(result[["x", "y", "z"]].to_numpy())))
        scale = 1000.0 if median_abs < 10.0 else 1.0
    result[["x", "y", "z"]] *= scale
    return result


def pairwise_distances(
    channel_names: list[str],
    coordinates: pd.DataFrame,
) -> pd.DataFrame:
    coordinate_map = {
        row["name"]: np.asarray([row["x"], row["y"], row["z"]], dtype=float)
        for _, row in coordinates.iterrows()
    }
    rows: list[dict[str, object]] = []
    normalised_names = [normalise_channel(name) for name in channel_names]
    for i, j in combinations(range(len(channel_names)), 2):
        a = normalised_names[i]
        b = normalised_names[j]
        if a in coordinate_map and b in coordinate_map:
            distance = float(np.linalg.norm(coordinate_map[a] - coordinate_map[b]))
        else:
            distance = np.nan
        rows.append({"Chan_A": channel_names[i], "Chan_B": channel_names[j], "Distance": distance})
    return pd.DataFrame(rows)


def distance_adjust_wpli(
    wpli: pd.DataFrame,
    distances: pd.DataFrame,
    *,
    min_valid_pairs: int = 20,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Residualise wPLI against log Euclidean distance separately within each band."""
    output = wpli.merge(distances, on=["Chan_A", "Chan_B"], how="left")
    output["wPLI_adj"] = np.nan
    output["wPLI_adj_z"] = np.nan
    r_squared: dict[str, float] = {}

    for band, indices in output.groupby("Band", sort=False).groups.items():
        indices = list(indices)
        subset = output.loc[indices]
        valid = (
            np.isfinite(subset["Distance"].to_numpy(dtype=float))
            & (subset["Distance"].to_numpy(dtype=float) > 0)
            & np.isfinite(subset["wPLI"].to_numpy(dtype=float))
        )
        if int(valid.sum()) < min_valid_pairs:
            r_squared[str(band)] = np.nan
            continue

        valid_indices = subset.index[valid]
        x = np.log(output.loc[valid_indices, "Distance"].to_numpy(dtype=float)).reshape(-1, 1)
        y = output.loc[valid_indices, "wPLI"].to_numpy(dtype=float)
        model = LinearRegression().fit(x, y)
        residuals = y - model.predict(x)
        output.loc[valid_indices, "wPLI_adj"] = residuals

        mean = float(np.mean(residuals))
        sd = float(np.std(residuals, ddof=1))
        if np.isfinite(sd) and sd > 0:
            output.loc[valid_indices, "wPLI_adj_z"] = (residuals - mean) / sd
        r_squared[str(band)] = float(model.score(x, y))

    return output, r_squared


def write_wpli_workbook(
    output_path: Path,
    *,
    bandset_a_raw: pd.DataFrame,
    bandset_b_raw: pd.DataFrame,
    distances: pd.DataFrame,
    bandset_a_adjusted: pd.DataFrame,
    bandset_b_adjusted: pd.DataFrame,
    metadata: Mapping[str, object],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    meta_table = pd.DataFrame(list(metadata.items()), columns=["key", "value"])
    with pd.ExcelWriter(output_path, engine="xlsxwriter") as writer:
        bandset_a_raw.to_excel(writer, sheet_name="Bandset_A_raw", index=False)
        bandset_b_raw.to_excel(writer, sheet_name="Bandset_B_raw", index=False)
        distances.to_excel(writer, sheet_name="Distances", index=False)
        bandset_a_adjusted.to_excel(writer, sheet_name="Bandset_A_adj", index=False)
        bandset_b_adjusted.to_excel(writer, sheet_name="Bandset_B_adj", index=False)
        meta_table.to_excel(writer, sheet_name="Meta", index=False)
