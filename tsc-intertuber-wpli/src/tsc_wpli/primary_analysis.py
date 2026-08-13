from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class SourceBand:
    display: str
    sheet: str
    source_band: str


PRIMARY_BANDS: tuple[SourceBand, ...] = (
    SourceBand("Slow", "Bandset_B_adj", "SLOW"),
    SourceBand("Beta", "Bandset_A_adj", "BETA"),
    SourceBand("Gamma", "Bandset_A_adj", "GAMMA"),
    SourceBand("HFA", "Bandset_A_adj", "HFA"),
)

SURGICAL_COMPARISONS: tuple[str, ...] = (
    "Resected-AllPreservedTuber",
    "Resected-ContralateralPreservedTuber",
    "Resected-IpsilateralPreservedTuber",
    "Within-Resected",
    "Preserved-Preserved",
)

ES_COMPARISONS: tuple[str, ...] = ("Cross-hemispheric", "Intrahemispheric")
CM_COMPARISON = "CM-IpsilateralTuber"

REQUIRED_MANIFEST_COLUMNS = {
    "subject_id",
    "study_id",
    "wpli_file",
    "channel_file",
    "outcome_group",
    "es_history",
    "use_surgical",
    "use_es_intertuber",
    "use_cm",
}

REQUIRED_CHANNEL_COLUMNS = {
    "channel",
    "side",
    "bad",
    "lesion",
    "resected",
    "samehemi_res",
    "contrahemi",
    "cm",
}


def normalise_channel(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().upper().replace(" ", "")


def _as_bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if pd.isna(value):
        return False
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return True
    if text in {"0", "false", "no", "n", ""}:
        return False
    raise ValueError(f"Cannot interpret boolean value: {value!r}")


def _normalise_es(value: object) -> str:
    text = str(value).strip().upper().replace("−", "-")
    if text in {"ES+", "+", "1", "YES", "TRUE"}:
        return "ES+"
    if text in {"ES-", "-", "0", "NO", "FALSE"}:
        return "ES-"
    return ""


def _normalise_outcome(value: object) -> str:
    text = str(value).strip().lower()
    if text == "good":
        return "Good"
    if text == "poor":
        return "Poor"
    return ""


def _resolve_path(value: object, base_directory: Path) -> Path:
    path = Path(str(value))
    if not path.is_absolute():
        path = base_directory / path
    return path.resolve()


def load_manifest(path: Path) -> pd.DataFrame:
    manifest = pd.read_csv(path)
    manifest.columns = [str(column).strip().lower() for column in manifest.columns]
    missing = sorted(REQUIRED_MANIFEST_COLUMNS - set(manifest.columns))
    if missing:
        raise ValueError(f"Manifest is missing required columns: {missing}")

    manifest["subject_id"] = manifest["subject_id"].astype(str).str.strip()
    manifest["study_id"] = manifest["study_id"].astype(str).str.strip()
    manifest["outcome_group"] = manifest["outcome_group"].map(_normalise_outcome)
    manifest["es_history"] = manifest["es_history"].map(_normalise_es)
    for column in ["use_surgical", "use_es_intertuber", "use_cm"]:
        manifest[column] = manifest[column].map(_as_bool)

    for analysis_column in ["use_surgical", "use_es_intertuber", "use_cm"]:
        selected = manifest.loc[manifest[analysis_column]].copy()
        duplicates = selected["subject_id"].duplicated(keep=False)
        if duplicates.any():
            duplicate_subjects = sorted(selected.loc[duplicates, "subject_id"].unique())
            raise ValueError(
                f"A subject cannot contribute more than one study to {analysis_column}: "
                f"{duplicate_subjects}"
            )

    if (manifest.loc[manifest["use_surgical"], "outcome_group"] == "").any():
        raise ValueError("Every surgical-analysis row must define outcome_group as Good or Poor.")
    if (manifest.loc[manifest["use_es_intertuber"] | manifest["use_cm"], "es_history"] == "").any():
        raise ValueError("Every ES-analysis row must define es_history as ES+ or ES-.")

    return manifest


def load_channels(path: Path) -> pd.DataFrame:
    channels = pd.read_csv(path)
    channels.columns = [str(column).strip().lower() for column in channels.columns]
    missing = sorted(REQUIRED_CHANNEL_COLUMNS - set(channels.columns))
    if missing:
        raise ValueError(f"Channel annotation file {path} is missing columns: {missing}")

    channels["channel_norm"] = channels["channel"].map(normalise_channel)
    channels["side"] = channels["side"].astype(str).str.upper().str.strip()
    for column in ["bad", "lesion", "resected", "samehemi_res", "contrahemi", "cm"]:
        channels[column] = pd.to_numeric(channels[column], errors="coerce").fillna(0).astype(int)

    if "electrode" in channels.columns:
        channels["electrode_stem"] = channels["electrode"].astype(str).str.strip().str.upper()
    else:
        channels["electrode_stem"] = channels["channel_norm"].map(infer_electrode_stem)

    return channels.drop_duplicates("channel_norm", keep="first")


def infer_electrode_stem(bipolar_label: object) -> str:
    label = normalise_channel(bipolar_label)
    first_contact = label.split("-", 1)[0]
    match = re.match(r"^(.+?)(\d+)$", first_contact)
    return match.group(1) if match else first_contact


def read_band_table(workbook: Path, band: SourceBand) -> pd.DataFrame:
    try:
        table = pd.read_excel(workbook, sheet_name=band.sheet)
    except ValueError:
        return pd.DataFrame()
    table.columns = [str(column).strip() for column in table.columns]
    table = table.loc[:, ~table.columns.duplicated()].copy()
    required = {"Chan_A", "Chan_B", "Band", "wPLI_adj_z"}
    if not required.issubset(table.columns):
        return pd.DataFrame()

    table["Band_norm"] = (
        table["Band"].astype(str).str.strip().str.upper().str.replace(" ", "", regex=False)
    )
    table = table.loc[table["Band_norm"].eq(band.source_band)].copy()
    if table.empty:
        return table

    table["Chan_A_norm"] = table["Chan_A"].map(normalise_channel)
    table["Chan_B_norm"] = table["Chan_B"].map(normalise_channel)
    table["Value"] = pd.to_numeric(table["wPLI_adj_z"], errors="coerce")
    table = table.dropna(subset=["Value"]).copy()
    table["Pair_key"] = [
        "||".join(sorted((a, b)))
        for a, b in zip(table["Chan_A_norm"], table["Chan_B_norm"])
    ]
    return table


def _surgical_channel_sets(channels: pd.DataFrame) -> dict[str, set[str]]:
    non_bad = channels["bad"].eq(0)
    lesion = channels["lesion"].eq(1)
    resected = channels["resected"].eq(1)
    return {
        "resected": set(channels.loc[non_bad & resected, "channel_norm"]),
        "preserved_all": set(channels.loc[non_bad & lesion & ~resected, "channel_norm"]),
        "preserved_ipsilateral": set(
            channels.loc[non_bad & lesion & ~resected & channels["samehemi_res"].eq(1), "channel_norm"]
        ),
        "preserved_contralateral": set(
            channels.loc[non_bad & lesion & ~resected & channels["contrahemi"].eq(1), "channel_norm"]
        ),
    }


def extract_surgical_pairs(
    table: pd.DataFrame,
    channels: pd.DataFrame,
    comparison: str,
) -> pd.DataFrame:
    sets = _surgical_channel_sets(channels)
    a = table["Chan_A_norm"]
    b = table["Chan_B_norm"]
    resected = sets["resected"]

    if comparison == "Resected-AllPreservedTuber":
        other = sets["preserved_all"]
        mask = (a.isin(resected) & b.isin(other)) | (b.isin(resected) & a.isin(other))
    elif comparison == "Resected-ContralateralPreservedTuber":
        other = sets["preserved_contralateral"]
        mask = (a.isin(resected) & b.isin(other)) | (b.isin(resected) & a.isin(other))
    elif comparison == "Resected-IpsilateralPreservedTuber":
        other = sets["preserved_ipsilateral"]
        mask = (a.isin(resected) & b.isin(other)) | (b.isin(resected) & a.isin(other))
    elif comparison == "Within-Resected":
        mask = a.isin(resected) & b.isin(resected)
    elif comparison == "Preserved-Preserved":
        preserved = sets["preserved_all"]
        mask = a.isin(preserved) & b.isin(preserved)
    else:
        raise ValueError(f"Unknown surgical comparison: {comparison}")

    return table.loc[mask].drop_duplicates("Pair_key", keep="first").copy()


def extract_es_intertuber_pairs(table: pd.DataFrame, channels: pd.DataFrame) -> pd.DataFrame:
    eligible = channels.loc[channels["bad"].eq(0) & channels["lesion"].eq(1)].copy()
    eligible_set = set(eligible["channel_norm"])
    side_map = eligible.set_index("channel_norm")["side"].to_dict()
    stem_map = eligible.set_index("channel_norm")["electrode_stem"].to_dict()

    selected = table.loc[
        table["Chan_A_norm"].isin(eligible_set) & table["Chan_B_norm"].isin(eligible_set)
    ].copy()
    selected["Side_A"] = selected["Chan_A_norm"].map(side_map)
    selected["Side_B"] = selected["Chan_B_norm"].map(side_map)
    selected["Stem_A"] = selected["Chan_A_norm"].map(stem_map)
    selected["Stem_B"] = selected["Chan_B_norm"].map(stem_map)
    selected = selected.loc[
        selected["Stem_A"].notna()
        & selected["Stem_B"].notna()
        & selected["Stem_A"].ne("")
        & selected["Stem_B"].ne("")
        & selected["Stem_A"].ne(selected["Stem_B"])
        & selected["Side_A"].isin(["L", "R"])
        & selected["Side_B"].isin(["L", "R"])
    ].copy()
    selected["Comparison"] = np.where(
        selected["Side_A"].eq(selected["Side_B"]),
        "Intrahemispheric",
        "Cross-hemispheric",
    )
    return selected.drop_duplicates("Pair_key", keep="first")


def extract_cm_pairs(table: pd.DataFrame, channels: pd.DataFrame) -> pd.DataFrame:
    non_bad = channels["bad"].eq(0)
    cm_channels = channels.loc[non_bad & channels["cm"].eq(1), ["channel_norm", "side"]].copy()
    tuber_channels = channels.loc[
        non_bad & channels["lesion"].eq(1), ["channel_norm", "side"]
    ].copy()
    if cm_channels.empty or tuber_channels.empty:
        return pd.DataFrame(columns=table.columns)

    selected_frames: list[pd.DataFrame] = []
    for _, cm_row in cm_channels.iterrows():
        cm_channel = cm_row["channel_norm"]
        side = cm_row["side"]
        ipsilateral_tubers = set(
            tuber_channels.loc[tuber_channels["side"].eq(side), "channel_norm"]
        )
        if not ipsilateral_tubers:
            continue
        mask = (
            table["Chan_A_norm"].eq(cm_channel) & table["Chan_B_norm"].isin(ipsilateral_tubers)
        ) | (
            table["Chan_B_norm"].eq(cm_channel) & table["Chan_A_norm"].isin(ipsilateral_tubers)
        )
        selected_frames.append(table.loc[mask].copy())

    if not selected_frames:
        return pd.DataFrame(columns=table.columns)
    return pd.concat(selected_frames, ignore_index=True).drop_duplicates("Pair_key", keep="first")


def benjamini_hochberg(p_values: Iterable[float]) -> np.ndarray:
    values = np.asarray(list(p_values), dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    valid = np.isfinite(values)
    if not valid.any():
        return adjusted
    p = values[valid]
    order = np.argsort(p)
    ranked = p[order]
    n = ranked.size
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    restored = np.empty_like(q)
    restored[order] = q
    adjusted[valid] = restored
    return adjusted


def rank_biserial(target: np.ndarray, reference: np.ndarray) -> float:
    target = np.asarray(target, dtype=float)
    reference = np.asarray(reference, dtype=float)
    target = target[np.isfinite(target)]
    reference = reference[np.isfinite(reference)]
    if target.size == 0 or reference.size == 0:
        return np.nan
    u_value, _ = stats.mannwhitneyu(target, reference, alternative="two-sided")
    return float(2.0 * u_value / (target.size * reference.size) - 1.0)


def _summary(values: np.ndarray) -> tuple[int, float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0, np.nan, np.nan, np.nan
    return (
        int(values.size),
        float(np.median(values)),
        float(np.percentile(values, 25)),
        float(np.percentile(values, 75)),
    )


def build_pair_statistics(pair_data: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    group_definition = {
        "Surgical outcome": ("Poor", "Good"),
        "ES inter-tuber": ("ES+", "ES-"),
        "CM-to-tuber": ("ES+", "ES-"),
    }

    for (analysis, comparison, band), subset in pair_data.groupby(
        ["Analysis", "Comparison", "Band"], sort=False
    ):
        target_group, reference_group = group_definition[analysis]
        target = subset.loc[subset["Group"].eq(target_group), "Value"].to_numpy(dtype=float)
        reference = subset.loc[subset["Group"].eq(reference_group), "Value"].to_numpy(dtype=float)
        n_target, median_target, q1_target, q3_target = _summary(target)
        n_reference, median_reference, q1_reference, q3_reference = _summary(reference)
        if n_target and n_reference:
            u_value, p_value = stats.mannwhitneyu(target, reference, alternative="two-sided")
            rbc = rank_biserial(target, reference)
        else:
            u_value, p_value, rbc = np.nan, np.nan, np.nan

        rows.append(
            {
                "Analysis": analysis,
                "Comparison": comparison,
                "Band": band,
                "Target_group": target_group,
                "Reference_group": reference_group,
                "Target_n_pairs": n_target,
                "Reference_n_pairs": n_reference,
                "Target_n_subjects": int(subset.loc[subset["Group"].eq(target_group), "Subject"].nunique()),
                "Reference_n_subjects": int(subset.loc[subset["Group"].eq(reference_group), "Subject"].nunique()),
                "Target_median": median_target,
                "Target_Q1": q1_target,
                "Target_Q3": q3_target,
                "Reference_median": median_reference,
                "Reference_Q1": q1_reference,
                "Reference_Q3": q3_reference,
                "MWU_U": float(u_value) if np.isfinite(u_value) else np.nan,
                "P_raw": float(p_value) if np.isfinite(p_value) else np.nan,
                "RBC_target_minus_reference": rbc,
            }
        )

    result = pd.DataFrame(rows)
    result["P_FDR"] = np.nan
    for analysis, indices in result.groupby("Analysis", sort=False).groups.items():
        indices = list(indices)
        result.loc[indices, "P_FDR"] = benjamini_hochberg(result.loc[indices, "P_raw"])
    return result


def build_patient_statistics(pair_data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    patient_values = (
        pair_data.groupby(
            ["Analysis", "Subject", "Study", "Group", "Comparison", "Band"],
            sort=False,
        )
        .agg(Patient_median=("Value", "median"), n_pairs=("Value", "size"))
        .reset_index()
    )

    rows: list[dict[str, object]] = []
    group_definition = {
        "Surgical outcome": ("Poor", "Good"),
        "ES inter-tuber": ("ES+", "ES-"),
        "CM-to-tuber": ("ES+", "ES-"),
    }
    for (analysis, comparison, band), subset in patient_values.groupby(
        ["Analysis", "Comparison", "Band"], sort=False
    ):
        target_group, reference_group = group_definition[analysis]
        target = subset.loc[subset["Group"].eq(target_group), "Patient_median"].to_numpy(dtype=float)
        reference = subset.loc[subset["Group"].eq(reference_group), "Patient_median"].to_numpy(dtype=float)
        n_target, median_target, q1_target, q3_target = _summary(target)
        n_reference, median_reference, q1_reference, q3_reference = _summary(reference)
        if n_target and n_reference:
            u_value, p_value = stats.mannwhitneyu(target, reference, alternative="two-sided")
            rbc = rank_biserial(target, reference)
        else:
            u_value, p_value, rbc = np.nan, np.nan, np.nan

        rows.append(
            {
                "Analysis": analysis,
                "Comparison": comparison,
                "Band": band,
                "Target_group": target_group,
                "Reference_group": reference_group,
                "Target_n_subjects": n_target,
                "Reference_n_subjects": n_reference,
                "Target_median": median_target,
                "Target_Q1": q1_target,
                "Target_Q3": q3_target,
                "Reference_median": median_reference,
                "Reference_Q1": q1_reference,
                "Reference_Q3": q3_reference,
                "MWU_U": float(u_value) if np.isfinite(u_value) else np.nan,
                "P_raw": float(p_value) if np.isfinite(p_value) else np.nan,
                "RBC_target_minus_reference": rbc,
            }
        )

    result = pd.DataFrame(rows)
    result["P_FDR"] = np.nan
    for analysis, indices in result.groupby("Analysis", sort=False).groups.items():
        indices = list(indices)
        result.loc[indices, "P_FDR"] = benjamini_hochberg(result.loc[indices, "P_raw"])
    return patient_values, result


def build_primary_pair_data(manifest_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = load_manifest(manifest_path)
    base_directory = manifest_path.resolve().parent
    frames: list[pd.DataFrame] = []
    audit_rows: list[dict[str, object]] = []

    for _, study in manifest.iterrows():
        wpli_file = _resolve_path(study["wpli_file"], base_directory)
        channel_file = _resolve_path(study["channel_file"], base_directory)
        if not wpli_file.exists():
            raise FileNotFoundError(wpli_file)
        if not channel_file.exists():
            raise FileNotFoundError(channel_file)
        channels = load_channels(channel_file)

        for band in PRIMARY_BANDS:
            band_table = read_band_table(wpli_file, band)
            if band_table.empty:
                audit_rows.append(
                    {
                        "subject_id": study["subject_id"],
                        "study_id": study["study_id"],
                        "band": band.display,
                        "status": "band unavailable",
                    }
                )
                continue

            if study["use_surgical"]:
                for comparison in SURGICAL_COMPARISONS:
                    selected = extract_surgical_pairs(band_table, channels, comparison)
                    if not selected.empty:
                        frames.append(
                            pd.DataFrame(
                                {
                                    "Analysis": "Surgical outcome",
                                    "Subject": study["subject_id"],
                                    "Study": study["study_id"],
                                    "Group": study["outcome_group"],
                                    "Comparison": comparison,
                                    "Band": band.display,
                                    "Chan_A": selected["Chan_A_norm"].to_numpy(),
                                    "Chan_B": selected["Chan_B_norm"].to_numpy(),
                                    "Value": selected["Value"].to_numpy(dtype=float),
                                }
                            )
                        )

            if study["use_es_intertuber"]:
                selected = extract_es_intertuber_pairs(band_table, channels)
                for comparison in ES_COMPARISONS:
                    subset = selected.loc[selected["Comparison"].eq(comparison)]
                    if not subset.empty:
                        frames.append(
                            pd.DataFrame(
                                {
                                    "Analysis": "ES inter-tuber",
                                    "Subject": study["subject_id"],
                                    "Study": study["study_id"],
                                    "Group": study["es_history"],
                                    "Comparison": comparison,
                                    "Band": band.display,
                                    "Chan_A": subset["Chan_A_norm"].to_numpy(),
                                    "Chan_B": subset["Chan_B_norm"].to_numpy(),
                                    "Value": subset["Value"].to_numpy(dtype=float),
                                }
                            )
                        )

            if study["use_cm"]:
                selected = extract_cm_pairs(band_table, channels)
                if not selected.empty:
                    frames.append(
                        pd.DataFrame(
                            {
                                "Analysis": "CM-to-tuber",
                                "Subject": study["subject_id"],
                                "Study": study["study_id"],
                                "Group": study["es_history"],
                                "Comparison": CM_COMPARISON,
                                "Band": band.display,
                                "Chan_A": selected["Chan_A_norm"].to_numpy(),
                                "Chan_B": selected["Chan_B_norm"].to_numpy(),
                                "Value": selected["Value"].to_numpy(dtype=float),
                            }
                        )
                    )

    if not frames:
        raise RuntimeError("No eligible primary-analysis channel pairs were extracted.")

    pair_data = pd.concat(frames, ignore_index=True)
    pair_data = pair_data.dropna(subset=["Value"]).copy()
    return pair_data, pd.DataFrame(audit_rows)
