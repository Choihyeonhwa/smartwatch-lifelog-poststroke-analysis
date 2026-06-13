# -*- coding: utf-8 -*-
"""
04_integrated_statistics_from_saved_features.py
===============================================

Purpose
-------
Use already-saved participant-level outputs from the separate scripts:

1) survey_outputs/survey_participant_scores.xlsx
2) imu_outputs/subject_imu_features.xlsx
3) hrv_outputs/subject_hrv_features.xlsx

and perform reviewer-ready integrated statistical analyses.

Main principles
---------------
- Main analysis is full-cohort / wearable-valid subset analysis, not small subgroup claims.
- Multiple comparisons are handled using Benjamini-Hochberg FDR correction.
- Age/sex-adjusted regression is provided as a secondary exploratory analysis.
- Institution, age-band, and sex subgroup tests are exported as supplementary exploratory results.
- MVPA is excluded by default because the current active-minute-derived value may exceed 100%.

Outputs
-------
integrated_statistics_outputs/
    integrated_participant_dataset.xlsx
    integrated_statistics_results.xlsx

Recommended manuscript use
--------------------------
Main Results:
    - Use Table 2 for descriptive feature availability.
    - Use "planned_clinical_wearable_corr" or "main_table_candidates" for full-cohort associations,
      only if the associations remain meaningful after FDR correction.
    - Keep subgroup tests in supplementary tables.

Supplementary:
    - subgroup_institution_tests
    - subgroup_age_tests
    - subgroup_sex_tests
    - all_clinical_wearable_corr
"""

import itertools
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# =============================================================================
# User settings
# =============================================================================
SURVEY_XLSX_CANDIDATES = [
    r"survey_outputs\survey_participant_scores.xlsx",
    r"survey_participant_scores.xlsx",
]

IMU_XLSX_CANDIDATES = [
    r"imu_outputs\subject_imu_features.xlsx",
    r"subject_imu_features.xlsx",
]

HRV_XLSX_CANDIDATES = [
    r"hrv_outputs\subject_hrv_features.xlsx",
    r"subject_hrv_features.xlsx",
]

OUT_DIR = Path("integrated_statistics_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_DATASET_XLSX = OUT_DIR / "integrated_participant_dataset.xlsx"
OUT_RESULTS_XLSX = OUT_DIR / "integrated_statistics_results.xlsx"

# Additional CSV exports for effect-size / uncertainty / alternative correction reporting.
# These outputs are intended for exploratory interpretation, not for changing
# correction methods to "find" significance.
OUT_EFFECT_DIR = OUT_DIR / "effect_size_uncertainty_exports"
OUT_EFFECT_DIR.mkdir(parents=True, exist_ok=True)

OUT_CSV_DESCRIPTIVE_UNCERTAINTY = OUT_EFFECT_DIR / "integrated_descriptive_uncertainty.csv"
OUT_CSV_PLANNED_CORR_EFFECTS = OUT_EFFECT_DIR / "planned_clinical_wearable_correlations_effects.csv"
OUT_CSV_ALL_CORR_EFFECTS = OUT_EFFECT_DIR / "all_clinical_wearable_correlations_effects.csv"
OUT_CSV_ADJUSTED_REG_EFFECTS = OUT_EFFECT_DIR / "age_sex_adjusted_regression_effects.csv"
OUT_CSV_SUBGROUP_EFFECTS = OUT_EFFECT_DIR / "subgroup_tests_effects.csv"
OUT_CSV_EXPLORATORY_SIGNALS = OUT_EFFECT_DIR / "exploratory_signals_effectsize_ci.csv"

# Manuscript-focused exports: only outputs that are appropriate to consider for
# the main manuscript or focused supplementary reporting.
OUT_MANUSCRIPT_DIR = OUT_DIR / "manuscript_ready_exports"
OUT_MANUSCRIPT_DIR.mkdir(parents=True, exist_ok=True)

OUT_CSV_MANUSCRIPT_TABLE2 = OUT_MANUSCRIPT_DIR / "MANUSCRIPT_Table2_wearable_summary.csv"
OUT_CSV_MANUSCRIPT_PLANNED_RESULTS = OUT_MANUSCRIPT_DIR / "MANUSCRIPT_planned_clinical_wearable_results.csv"
OUT_CSV_MANUSCRIPT_SAMPLE_SIZE = OUT_MANUSCRIPT_DIR / "MANUSCRIPT_future_sample_size_estimates.csv"
OUT_CSV_MANUSCRIPT_RESULTS_ONLY = OUT_MANUSCRIPT_DIR / "MANUSCRIPT_results_to_consider_only.csv"
OUT_CSV_MANUSCRIPT_SUMMARY = OUT_MANUSCRIPT_DIR / "MANUSCRIPT_summary_counts.csv"

# Simplified manuscript tables: fewer columns for direct manuscript/supplement inspection.
OUT_CSV_MANUSCRIPT_RESULTS_SIMPLE = OUT_MANUSCRIPT_DIR / "MANUSCRIPT_results_simple.csv"
OUT_CSV_MANUSCRIPT_PLANNED_SIMPLE = OUT_MANUSCRIPT_DIR / "MANUSCRIPT_planned_results_simple.csv"
OUT_CSV_MANUSCRIPT_SAMPLE_SIZE_SIMPLE = OUT_MANUSCRIPT_DIR / "MANUSCRIPT_sample_size_simple.csv"

# Supplementary reviewer-response tables.
# S4 addresses reviewer requests for full subgroup test statistics, effect sizes, and FDR values.
# S5 addresses reviewer requests for participant-level monitoring duration and wearable-feature availability.
OUT_CSV_SUPP_TABLE_S4 = OUT_MANUSCRIPT_DIR / "SUPP_Table_S4_full_subgroup_comparisons.csv"
OUT_CSV_SUPP_TABLE_S5 = OUT_MANUSCRIPT_DIR / "SUPP_Table_S5_participant_monitoring_availability.csv"

SITE_MAP = {"d01": "SMC", "d02": "KUAH", "d03": "HPH"}

# Minimum sample sizes
MIN_N_CORR = 8
MIN_N_REG = 12
MIN_N_GROUP_TEST = 3

# Main clinical variables
CLINICAL_VARS = [
    "MoCA-K",
    "K-MMSE-2",
    "FSS",
    "GAD-7",
    "SARC-F",
    "EQ_5D-5L",
    "PSQI-K",
]

# Main wearable variables
# MVPA is intentionally excluded by default.
WEARABLE_VARS = [
    "Walking Speed",
    "Steps/min",
    "cadence_spm",
    "enmo_mean_g",
    "mad_g",
    "HR",
    "RMSSD",
    "SDNN",
    "pNN50",
    "artifact_drop_rate",
]

# Planned analysis pairs.
# This limits the main statistical family and is safer than testing every possible pair.
PLANNED_PAIRS = [
    # Cognition and mobility/activity
    ("MoCA-K", "Walking Speed"),
    ("MoCA-K", "Steps/min"),
    ("MoCA-K", "enmo_mean_g"),
    ("MoCA-K", "mad_g"),
    ("K-MMSE-2", "Walking Speed"),
    ("K-MMSE-2", "Steps/min"),
    ("K-MMSE-2", "enmo_mean_g"),
    ("K-MMSE-2", "mad_g"),

    # Fatigue/frailty/QoL and mobility/activity
    ("FSS", "Walking Speed"),
    ("FSS", "Steps/min"),
    ("FSS", "enmo_mean_g"),
    ("SARC-F", "Walking Speed"),
    ("SARC-F", "Steps/min"),
    ("SARC-F", "enmo_mean_g"),
    ("EQ_5D-5L", "Walking Speed"),
    ("EQ_5D-5L", "Steps/min"),

    # Sleep/mood/fatigue/frailty and autonomic physiology
    ("PSQI-K", "HR"),
    ("PSQI-K", "RMSSD"),
    ("PSQI-K", "SDNN"),
    ("GAD-7", "HR"),
    ("GAD-7", "RMSSD"),
    ("GAD-7", "SDNN"),
    ("FSS", "RMSSD"),
    ("SARC-F", "RMSSD"),
]

VARIABLE_LABELS = {
    "MoCA-K": "Montreal Cognitive Assessment-Korea",
    "K-MMSE-2": "Korea-Mini Mental State Examination-2",
    "FSS": "Fatigue Severity Scale",
    "GAD-7": "Generalized Anxiety Disorder-7",
    "SARC-F": "Strength, Assistance in walking, Rise from a chair, Climb stairs, and Falls",
    "EQ_5D-5L": "EuroQol 5-Dimension 5-Level questionnaire",
    "PSQI-K": "Pittsburgh Sleep Quality Index-Korean version",
    "Walking Speed": "Acceleration-derived estimated walking speed",
    "Steps/min": "Step rate",
    "cadence_spm": "Step cadence",
    "enmo_mean_g": "Euclidean norm minus one",
    "mad_g": "Mean amplitude deviation",
    "HR": "Heart rate",
    "RMSSD": "Root mean square of successive differences",
    "SDNN": "Standard deviation of normal-to-normal intervals",
    "pNN50": "Proportion of successive interval differences >50 ms",
    "artifact_drop_rate": "Proportion of intervals removed during HRV cleaning",
}


# =============================================================================
# Utilities
# =============================================================================
def find_existing(candidates: List[str]) -> Path:
    for p in candidates:
        path = Path(p)
        if path.exists():
            return path
    raise FileNotFoundError("None of these paths exist: " + " | ".join(candidates))


def normalize_subject_id(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower()


def safe_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)


def fdr_bh(pvals: pd.Series) -> pd.Series:
    p = pd.to_numeric(pvals, errors="coerce")
    out = pd.Series(np.nan, index=p.index, dtype=float)
    mask = p.notna()
    if mask.sum() > 0:
        out.loc[mask] = multipletests(p.loc[mask].values, method="fdr_bh")[1]
    return out


def spearman_ci_95(rho: float, n: int) -> Tuple[float, float]:
    if n < 4 or pd.isna(rho) or abs(rho) >= 1:
        return np.nan, np.nan
    z = np.arctanh(rho)
    se = 1 / np.sqrt(n - 3)
    lo, hi = z - 1.96 * se, z + 1.96 * se
    return float(np.tanh(lo)), float(np.tanh(hi))



def bootstrap_ci(
    x: pd.Series,
    stat_func=np.median,
    n_boot: int = 5000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """
    Percentile bootstrap CI for robust descriptive statistics.

    This is useful for skewed participant-level wearable variables where
    median [IQR] is more appropriate than mean ± SD alone.
    """
    x = safe_numeric(x).dropna().to_numpy(dtype=float)
    n = len(x)
    if n < 2:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)
    boot_stats = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sample = rng.choice(x, size=n, replace=True)
        boot_stats[i] = stat_func(sample)

    lo = np.nanpercentile(boot_stats, 100 * alpha / 2)
    hi = np.nanpercentile(boot_stats, 100 * (1 - alpha / 2))
    return float(lo), float(hi)


def mean_ci_95(x: pd.Series) -> Tuple[float, float]:
    """
    t-based 95% CI for the mean.
    Kept as a descriptive uncertainty measure; for skewed variables,
    bootstrap median CI should be emphasized.
    """
    x = safe_numeric(x).dropna()
    n = len(x)
    if n < 2:
        return np.nan, np.nan
    se = x.std(ddof=1) / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, df=n - 1)
    return float(x.mean() - tcrit * se), float(x.mean() + tcrit * se)


def trimmed_mean_10pct_array(x) -> float:
    """
    10% trimmed mean to reduce the influence of extreme values.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan
    return float(stats.trim_mean(x, proportiontocut=0.10))


def add_multiple_corrections(
    df: pd.DataFrame,
    p_col: str = "raw_p",
    family_col: Optional[str] = None,
    prefix: str = "",
) -> pd.DataFrame:
    """
    Add transparent multiple-comparison correction columns.

    Columns include:
    - BH-FDR
    - BY-FDR
    - Holm
    - Bonferroni

    If family_col is provided, BH-FDR and Holm are additionally calculated
    within each conceptual family.
    """
    out = df.copy()
    if out.empty or p_col not in out.columns:
        return out

    p = pd.to_numeric(out[p_col], errors="coerce")
    mask = p.notna()

    col_bh = f"{prefix}p_fdr_bh_global"
    col_by = f"{prefix}p_fdr_by_global"
    col_holm = f"{prefix}p_holm_global"
    col_bonf = f"{prefix}p_bonferroni_global"

    out[col_bh] = np.nan
    out[col_by] = np.nan
    out[col_holm] = np.nan
    out[col_bonf] = np.nan

    if mask.sum() > 0:
        out.loc[mask, col_bh] = multipletests(p.loc[mask].values, method="fdr_bh")[1]
        out.loc[mask, col_by] = multipletests(p.loc[mask].values, method="fdr_by")[1]
        out.loc[mask, col_holm] = multipletests(p.loc[mask].values, method="holm")[1]
        out.loc[mask, col_bonf] = multipletests(p.loc[mask].values, method="bonferroni")[1]

    if family_col is not None and family_col in out.columns:
        col_bh_fam = f"{prefix}p_fdr_bh_by_family"
        col_holm_fam = f"{prefix}p_holm_by_family"
        out[col_bh_fam] = np.nan
        out[col_holm_fam] = np.nan

        for _, idx in out.groupby(family_col, dropna=False).groups.items():
            idx = list(idx)
            fam_p = pd.to_numeric(out.loc[idx, p_col], errors="coerce")
            fam_mask = fam_p.notna()
            valid_idx = fam_p.index[fam_mask]
            if len(valid_idx) > 0:
                out.loc[valid_idx, col_bh_fam] = multipletests(
                    fam_p.loc[valid_idx].values, method="fdr_bh"
                )[1]
                out.loc[valid_idx, col_holm_fam] = multipletests(
                    fam_p.loc[valid_idx].values, method="holm"
                )[1]

    return out


def correlation_effect_category(rho: float) -> str:
    """
    Exploratory effect-size category for Spearman rho.
    """
    if pd.isna(rho):
        return "NA"
    a = abs(float(rho))
    if a < 0.10:
        return "negligible"
    if a < 0.30:
        return "small"
    if a < 0.50:
        return "moderate"
    return "large"


def variance_effect_category(v: float) -> str:
    """
    Exploratory effect-size category for eta-squared / epsilon-squared.
    Approximate thresholds: 0.01 small, 0.06 moderate, 0.14 large.
    """
    if pd.isna(v):
        return "NA"
    v = abs(float(v))
    if v < 0.01:
        return "negligible"
    if v < 0.06:
        return "small"
    if v < 0.14:
        return "moderate"
    return "large"


def standardized_beta_effect_category(beta: float) -> str:
    """
    Exploratory effect-size category for standardized regression beta.
    """
    return correlation_effect_category(beta)



def required_n_for_correlation_effect(
    r: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float:
    """
    Approximate required sample size to detect a correlation of magnitude |r|
    using Fisher z transformation, two-sided alpha, and desired power.

    This is used for future validation planning, not for interpreting the
    current exploratory p-value.
    """
    if pd.isna(r):
        return np.nan
    r = abs(float(r))
    if r <= 0 or r >= 1:
        return np.nan
    z_effect = np.arctanh(r)
    if not np.isfinite(z_effect) or z_effect == 0:
        return np.nan
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_power = stats.norm.ppf(power)
    n = ((z_alpha + z_power) / z_effect) ** 2 + 3
    return float(np.ceil(n))


def required_n_for_standardized_beta_approx(
    beta: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float:
    """
    Approximate validation sample size for a standardized beta by treating the
    standardized effect as correlation-like. This is intentionally labeled as
    approximate because the exact N depends on covariate correlations and model
    design.
    """
    return required_n_for_correlation_effect(beta, alpha=alpha, power=power)


def add_future_sample_size_columns(
    df: pd.DataFrame,
    effect_col: str = "effect_size_value",
    p_family_col: str = "conceptual_family",
    alpha: float = 0.05,
    power: float = 0.80,
) -> pd.DataFrame:
    """
    Add future validation sample-size estimates based on observed effect sizes.

    Columns:
    - required_N_two_sided_alpha_0.05_power_0.80:
      approximate N for a single planned association.
    - required_N_family_bonferroni_power_0.80:
      conservative N using alpha divided by the number of tested pairs in the
      conceptual family.

    These estimates should be reported as planning values, not as evidence that
    the current study was adequately powered.
    """
    out = df.copy()
    if out.empty or effect_col not in out.columns:
        return out

    effects = pd.to_numeric(out[effect_col], errors="coerce").abs()
    out["required_N_two_sided_alpha_0.05_power_0.80"] = [
        required_n_for_correlation_effect(v, alpha=alpha, power=power) for v in effects
    ]

    if p_family_col in out.columns:
        family_sizes = out.groupby(p_family_col, dropna=False)[effect_col].transform(
            lambda x: int(pd.to_numeric(x, errors="coerce").notna().sum())
        )
    else:
        family_sizes = pd.Series(len(out), index=out.index)

    out["conceptual_family_test_count"] = family_sizes.astype("Int64")
    out["family_bonferroni_alpha"] = alpha / out["conceptual_family_test_count"].replace(0, np.nan)
    out["required_N_family_bonferroni_power_0.80"] = [
        required_n_for_correlation_effect(v, alpha=a, power=power)
        if pd.notna(v) and pd.notna(a) else np.nan
        for v, a in zip(effects, out["family_bonferroni_alpha"])
    ]
    return out


def assign_manuscript_use_tier(row: pd.Series) -> str:
    """
    Conservative rule for deciding whether a result is suitable for the main
    manuscript, focused supplementary table, or exploratory archive.
    """
    fdr_global = bool(row.get("bh_fdr_global_lt_0.05", False))
    fdr_family = bool(row.get("bh_fdr_family_lt_0.05", False))
    moderate = bool(row.get("moderate_or_larger_effect", False))
    raw_sig = bool(row.get("raw_p_lt_0.05", False))

    if fdr_global:
        return "main_result_corrected_global_FDR"
    if fdr_family:
        return "main_or_supplement_family_FDR_exploratory"
    if moderate and raw_sig:
        return "main_text_cautious_effect_size_signal"
    if moderate:
        return "supplement_effect_size_signal"
    if raw_sig:
        return "supplement_nominal_only"
    return "do_not_emphasize"


def make_manuscript_ready_results(
    planned_corr_effects: pd.DataFrame,
    adjusted_reg_effects: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Create manuscript-focused outputs.

    This intentionally excludes all-pair exploratory correlations and subgroup
    tests from manuscript candidate tables. Those are kept in supplementary or
    archive outputs because they carry higher multiplicity and overinterpretation
    risk.
    """
    pieces = []

    if planned_corr_effects is not None and not planned_corr_effects.empty:
        pc = planned_corr_effects.copy()
        pc["analysis_type"] = "planned_spearman_correlation"
        pc["p_value_raw"] = pd.to_numeric(pc.get("raw_p"), errors="coerce")
        pc["estimate"] = pd.to_numeric(pc.get("rho"), errors="coerce")
        pc["estimate_metric"] = "Spearman rho"
        pc["estimate_95CI_low"] = pd.to_numeric(pc.get("rho_95CI_low"), errors="coerce")
        pc["estimate_95CI_high"] = pd.to_numeric(pc.get("rho_95CI_high"), errors="coerce")
        pieces.append(pc)

    if adjusted_reg_effects is not None and not adjusted_reg_effects.empty:
        rg = adjusted_reg_effects.copy()
        rg["analysis_type"] = "age_sex_adjusted_regression"
        rg["p_value_raw"] = pd.to_numeric(rg.get("clinical_p"), errors="coerce")
        rg["estimate"] = pd.to_numeric(rg.get("clinical_std_beta"), errors="coerce")
        rg["estimate_metric"] = "standardized beta"
        rg["estimate_95CI_low"] = pd.to_numeric(rg.get("clinical_95CI_low"), errors="coerce")
        rg["estimate_95CI_high"] = pd.to_numeric(rg.get("clinical_95CI_high"), errors="coerce")
        pieces.append(rg)

    if pieces:
        out = pd.concat(pieces, ignore_index=True, sort=False)
    else:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    # Keep only planned clinical-wearable analyses with valid estimates.
    out = out[pd.to_numeric(out.get("estimate"), errors="coerce").notna()].copy()
    out = add_future_sample_size_columns(out, effect_col="effect_size_value")
    out["manuscript_use_tier"] = out.apply(assign_manuscript_use_tier, axis=1)
    out["recommended_location"] = out["manuscript_use_tier"].map({
        "main_result_corrected_global_FDR": "Main Results",
        "main_or_supplement_family_FDR_exploratory": "Main Results cautiously or Supplementary",
        "main_text_cautious_effect_size_signal": "Main text as exploratory effect-size signal",
        "supplement_effect_size_signal": "Supplementary focused effect-size table",
        "supplement_nominal_only": "Supplementary nominal-only table",
        "do_not_emphasize": "Do not emphasize",
    }).fillna("Do not emphasize")

    # Results to consider for manuscript/supplementary reporting.
    result_mask = out["manuscript_use_tier"].isin([
        "main_result_corrected_global_FDR",
        "main_or_supplement_family_FDR_exploratory",
        "main_text_cautious_effect_size_signal",
        "supplement_effect_size_signal",
        "supplement_nominal_only",
    ])
    results_to_consider = out[result_mask].copy()

    # Future validation N table should use planned correlations preferentially.
    sample_size_cols = [
        "analysis_type", "clinical_score", "clinical_label", "wearable_feature", "wearable_label",
        "conceptual_family", "N", "estimate_metric", "estimate", "estimate_95CI_low", "estimate_95CI_high",
        "effect_size_category", "p_value_raw", "p_fdr_bh_global", "p_fdr_bh_by_family",
        "required_N_two_sided_alpha_0.05_power_0.80",
        "conceptual_family_test_count", "family_bonferroni_alpha",
        "required_N_family_bonferroni_power_0.80",
        "manuscript_use_tier", "recommended_location",
    ]
    sample_size = out[[c for c in sample_size_cols if c in out.columns]].copy()
    sample_size = sample_size.sort_values(
        ["analysis_type", "required_N_two_sided_alpha_0.05_power_0.80", "p_value_raw"],
        na_position="last",
    )

    preferred_cols = [
        "analysis_type", "manuscript_use_tier", "recommended_location",
        "clinical_score", "clinical_label", "wearable_feature", "wearable_label",
        "conceptual_family", "N", "test", "estimate_metric", "estimate",
        "estimate_95CI_low", "estimate_95CI_high", "effect_size_category", "effect_direction",
        "p_value_raw", "p_fdr_bh_global", "p_fdr_bh_by_family", "p_holm_global", "p_bonferroni_global",
        "required_N_two_sided_alpha_0.05_power_0.80",
        "required_N_family_bonferroni_power_0.80", "note",
    ]
    keep = [c for c in preferred_cols if c in results_to_consider.columns]
    keep += [c for c in results_to_consider.columns if c not in keep]
    results_to_consider = results_to_consider[keep].sort_values(
        ["manuscript_use_tier", "p_value_raw"],
        na_position="last",
    )

    summary = (
        out.groupby(["analysis_type", "manuscript_use_tier"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["analysis_type", "manuscript_use_tier"])
    )

    return results_to_consider, sample_size, summary


def format_p_value(x, digits: int = 4) -> str:
    """Compact p-value formatting for manuscript-facing tables."""
    try:
        x = float(x)
    except Exception:
        return ""
    if not np.isfinite(x):
        return ""
    if x < 0.001:
        return "<0.001"
    return f"{x:.{digits}f}"


def format_estimate_ci(est, lo, hi, digits: int = 3) -> str:
    """Return estimate (95% CI low to high) as one readable cell."""
    try:
        est = float(est)
        lo = float(lo)
        hi = float(hi)
    except Exception:
        return ""
    if not all(np.isfinite([est, lo, hi])):
        return ""
    return f"{est:.{digits}f} ({lo:.{digits}f} to {hi:.{digits}f})"


def make_simple_manuscript_result_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reduce manuscript candidate results to the columns that are most useful
    for writing Results/Supplementary tables.

    This table intentionally removes diagnostic/internal columns so it can be
    inspected quickly and copied into manuscript tables if needed.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=[
            "priority", "analysis", "clinical_score", "wearable_feature", "N",
            "effect", "effect_size_category", "raw_P", "global_FDR_P",
            "family_FDR_P", "required_N_80power", "required_N_family_corrected_80power",
            "recommended_location", "interpretation"
        ])

    out = df.copy()

    # Human-readable analysis name
    analysis_map = {
        "planned_spearman_correlation": "Spearman correlation",
        "age_sex_adjusted_regression": "Age/sex-adjusted regression",
    }
    out["analysis"] = out.get("analysis_type", "").map(analysis_map).fillna(out.get("analysis_type", ""))

    # Single effect column
    out["effect"] = out.apply(
        lambda r: format_estimate_ci(
            r.get("estimate"), r.get("estimate_95CI_low"), r.get("estimate_95CI_high"), digits=3
        ),
        axis=1,
    )

    # Compact p columns
    out["raw_P"] = out.get("p_value_raw", np.nan).apply(format_p_value)
    out["global_FDR_P"] = out.get("p_fdr_bh_global", np.nan).apply(format_p_value)
    out["family_FDR_P"] = out.get("p_fdr_bh_by_family", np.nan).apply(format_p_value)

    # Compact sample-size columns
    out["required_N_80power"] = pd.to_numeric(
        out.get("required_N_two_sided_alpha_0.05_power_0.80"), errors="coerce"
    ).round(0).astype("Int64")
    out["required_N_family_corrected_80power"] = pd.to_numeric(
        out.get("required_N_family_bonferroni_power_0.80"), errors="coerce"
    ).round(0).astype("Int64")

    # Short priority label
    priority_map = {
        "main_result_corrected_global_FDR": "Corrected main result",
        "main_or_supplement_family_FDR_exploratory": "Family-FDR exploratory",
        "main_text_cautious_effect_size_signal": "Main-text exploratory signal",
        "supplement_effect_size_signal": "Supplement effect-size signal",
        "supplement_nominal_only": "Supplement nominal signal",
        "do_not_emphasize": "Do not emphasize",
    }
    out["priority"] = out.get("manuscript_use_tier", "").map(priority_map).fillna(out.get("manuscript_use_tier", ""))

    def make_interpretation(r):
        tier = str(r.get("manuscript_use_tier", ""))
        direction = str(r.get("effect_direction", ""))
        cat = str(r.get("effect_size_category", ""))
        if "global_FDR" in tier:
            return "Corrected association; eligible for main Results."
        if "family_FDR" in tier:
            return "Family-level corrected exploratory association; report cautiously."
        if "cautious_effect_size" in tier:
            return f"Raw P<0.05 with {cat} {direction} effect; exploratory only."
        if "effect_size_signal" in tier:
            return f"{cat} {direction} effect without corrected significance; supplementary only."
        if "nominal_only" in tier:
            return "Nominal raw-P signal without moderate effect size; supplementary only."
        return "Do not emphasize."

    out["interpretation"] = out.apply(make_interpretation, axis=1)

    simple_cols = [
        "priority",
        "analysis",
        "clinical_score",
        "wearable_feature",
        "N",
        "effect",
        "effect_size_category",
        "raw_P",
        "global_FDR_P",
        "family_FDR_P",
        "required_N_80power",
        "required_N_family_corrected_80power",
        "recommended_location",
        "interpretation",
    ]
    keep = [c for c in simple_cols if c in out.columns]
    out = out[keep].copy()

    sort_cols = [c for c in ["priority", "raw_P"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols, na_position="last")
    return out


def make_simple_sample_size_table(sample_size: pd.DataFrame) -> pd.DataFrame:
    """Create a compact future sample-size table for the manuscript/supplement."""
    if sample_size is None or sample_size.empty:
        return pd.DataFrame(columns=[
            "analysis", "clinical_score", "wearable_feature", "N_current", "observed_effect",
            "required_N_80power", "required_N_family_corrected_80power"
        ])

    out = sample_size.copy()
    analysis_map = {
        "planned_spearman_correlation": "Spearman correlation",
        "age_sex_adjusted_regression": "Age/sex-adjusted regression",
    }
    out["analysis"] = out.get("analysis_type", "").map(analysis_map).fillna(out.get("analysis_type", ""))
    out["observed_effect"] = out.apply(
        lambda r: format_estimate_ci(
            r.get("estimate"), r.get("estimate_95CI_low"), r.get("estimate_95CI_high"), digits=3
        ),
        axis=1,
    )
    out["N_current"] = out.get("N")
    out["required_N_80power"] = pd.to_numeric(
        out.get("required_N_two_sided_alpha_0.05_power_0.80"), errors="coerce"
    ).round(0).astype("Int64")
    out["required_N_family_corrected_80power"] = pd.to_numeric(
        out.get("required_N_family_bonferroni_power_0.80"), errors="coerce"
    ).round(0).astype("Int64")

    simple_cols = [
        "analysis",
        "clinical_score",
        "wearable_feature",
        "N_current",
        "observed_effect",
        "effect_size_category",
        "required_N_80power",
        "required_N_family_corrected_80power",
        "conceptual_family",
    ]
    keep = [c for c in simple_cols if c in out.columns]
    out = out[keep].copy()
    if "required_N_80power" in out.columns:
        out = out.sort_values(["required_N_80power", "clinical_score", "wearable_feature"], na_position="last")
    return out




def _format_number_for_table(x, digits: int = 3) -> str:
    """Format a numeric value for manuscript-facing supplementary tables."""
    try:
        x = float(x)
    except Exception:
        return ""
    if not np.isfinite(x):
        return ""
    return f"{x:.{digits}f}"


def _find_optional_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    """
    Return the first column matching one of several possible names.
    Matching is case-insensitive and ignores spaces, underscores, and hyphens.
    """
    norm = lambda s: str(s).lower().replace(" ", "").replace("_", "").replace("-", "")
    lookup = {norm(c): c for c in df.columns}
    for cand in candidates:
        key = norm(cand)
        if key in lookup:
            return lookup[key]
    return None


def make_supp_table_s4_full_subgroup_comparisons(subgroup_effects: pd.DataFrame) -> pd.DataFrame:
    """
    Create Supplementary Table S4: full exploratory subgroup comparison results.

    This table is intended to satisfy reviewer requests for analysis-specific
    test statistics, degrees of freedom where applicable, effect sizes, raw P
    values, and multiplicity-adjusted P values for all institution-, age-, and
    sex-based subgroup comparisons.
    """
    columns = [
        "Analysis family", "Grouping variable", "Variable", "Variable label",
        "Test", "Groups tested", "N total", "Minimum group N",
        "Test statistic", "Effect size", "Raw P", "FDR-adjusted P",
        "Corrected significance", "Interpretation",
    ]
    if subgroup_effects is None or subgroup_effects.empty:
        return pd.DataFrame(columns=columns)

    df = subgroup_effects.copy()

    family_map = {
        "exploratory_institution_comparison": "Institution-level subgroup comparison",
        "exploratory_age_group_comparison": "Age-band subgroup comparison",
        "exploratory_sex_comparison": "Sex-based subgroup comparison",
    }

    def groups_tested(row: pd.Series) -> str:
        test = str(row.get("test", ""))
        if "Kruskal" in test:
            levels = str(row.get("levels_tested", "")).strip()
            return levels
        if "Mann" in test:
            n_cols = [c for c in row.index if str(c).startswith("N_") and pd.notna(row.get(c))]
            return "; ".join([f"{str(c)[2:]}: {int(row[c])}" for c in n_cols])
        return ""

    def test_statistic(row: pd.Series) -> str:
        name = str(row.get("statistic_name", "statistic"))
        stat = _format_number_for_table(row.get("statistic"), digits=3)
        if not stat:
            return ""
        df_val = row.get("df", np.nan)
        df_txt = ""
        try:
            if pd.notna(df_val):
                df_txt = f"; df={int(df_val)}"
        except Exception:
            pass
        return f"{name}={stat}{df_txt}"

    def effect_size(row: pd.Series) -> str:
        name = str(row.get("effect_size_name", "effect size"))
        val = _format_number_for_table(row.get("effect_size_value", row.get("effect_size", np.nan)), digits=3)
        cat = str(row.get("effect_size_category", "")).strip()
        if not val:
            return ""
        return f"{name}={val}" + (f" ({cat})" if cat and cat != "NA" else "")

    def interpretation(row: pd.Series) -> str:
        raw_p = pd.to_numeric(pd.Series([row.get("raw_p", np.nan)]), errors="coerce").iloc[0]
        fdr_p = pd.to_numeric(pd.Series([row.get("p_fdr_bh_global", row.get("p_fdr_bh", np.nan))]), errors="coerce").iloc[0]
        if pd.notna(fdr_p) and fdr_p < 0.05:
            return "FDR-significant subgroup difference. Interpret cautiously because subgroup analyses were exploratory."
        if pd.notna(raw_p) and raw_p < 0.05:
            return "Nominal raw-P difference only; not FDR-significant."
        return "No statistically significant subgroup difference after FDR correction."

    out = pd.DataFrame({
        "Analysis family": df.get("family", "").map(family_map).fillna(df.get("family", "")),
        "Grouping variable": df.get("grouping", ""),
        "Variable": df.get("variable", ""),
        "Variable label": df.get("variable_label", df.get("variable", "")),
        "Test": df.get("test", ""),
        "Groups tested": df.apply(groups_tested, axis=1),
        "N total": pd.to_numeric(df.get("N_total"), errors="coerce").astype("Int64"),
        "Minimum group N": pd.to_numeric(df.get("min_group_N"), errors="coerce").astype("Int64") if "min_group_N" in df.columns else pd.Series([pd.NA] * len(df), dtype="Int64"),
        "Test statistic": df.apply(test_statistic, axis=1),
        "Effect size": df.apply(effect_size, axis=1),
        "Raw P": df.get("raw_p", np.nan).apply(format_p_value),
        "FDR-adjusted P": df.get("p_fdr_bh_global", df.get("p_fdr_bh", np.nan)).apply(format_p_value),
        "Corrected significance": np.where(pd.to_numeric(df.get("p_fdr_bh_global", df.get("p_fdr_bh", np.nan)), errors="coerce") < 0.05, "Yes", "No"),
        "Interpretation": df.apply(interpretation, axis=1),
    })

    out = out.sort_values(["Analysis family", "Variable"], na_position="last").reset_index(drop=True)
    return out[columns]


def make_supp_table_s5_participant_monitoring_availability(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create Supplementary Table S5: participant-level monitoring duration and wearable-feature availability.

    Participant identifiers are anonymized as P001, P002, ... to avoid exposing
    subject IDs in the supplementary material. Site is retained because reviewers
    requested multi-center data-availability information.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    sort_cols = [c for c in ["site", "Subject No."] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    else:
        out = out.reset_index(drop=True)

    supp = pd.DataFrame()
    supp["Participant"] = [f"P{i+1:03d}" for i in range(len(out))]
    supp["Site"] = out.get("site", pd.Series([""] * len(out))).fillna("").astype(str)

    # Optional participant-level calendar monitoring columns, if they are present in the survey table.
    optional_specs = [
        ("Monitoring start", ["monitoring_start", "monitoring_start_date", "start_date", "measurement_start", "first_date", "first_record_date"]),
        ("Monitoring end", ["monitoring_end", "monitoring_end_date", "end_date", "measurement_end", "last_date", "last_record_date"]),
        ("Monitoring duration, days", ["monitoring_duration_days", "monitoring_days", "duration_days", "followup_days", "measurement_duration_days"]),
        ("Monitoring duration, months", ["monitoring_duration_months", "monitoring_months", "duration_months", "followup_months", "measurement_duration_months"]),
    ]
    for new_col, candidates in optional_specs:
        old_col = _find_optional_col(out, candidates)
        if old_col is not None:
            supp[new_col] = out[old_col]

    # Questionnaire availability. Prefer precomputed total scale count if present; otherwise use core clinical scores.
    q_count_col = _find_optional_col(out, [
        "questionnaire_score_count", "computable_questionnaire_scale_scores", "n_questionnaire_scores",
        "scale_score_count", "available_scale_scores",
    ])
    if q_count_col is not None:
        supp["Computable questionnaire scale scores"] = pd.to_numeric(out[q_count_col], errors="coerce").astype("Int64")
    else:
        core_cols = available_cols(out, CLINICAL_VARS)
        if core_cols:
            supp["Available core clinical scores"] = out[core_cols].notna().sum(axis=1).astype("Int64")

    # Wearable data availability and recording volume.
    supp["Valid IMU summary"] = np.where(out.get("has_valid_imu_summary", False), "Yes", "No")
    supp["Valid PPG-HRV summary"] = np.where(out.get("has_valid_hrv_summary", False), "Yes", "No")
    supp["Valid IMU and PPG-HRV summaries"] = np.where(out.get("has_valid_wearable_summary", False), "Yes", "No")

    def add_numeric_col(new_col: str, old_col: str, digits: int = 1):
        if old_col in out.columns:
            vals = pd.to_numeric(out[old_col], errors="coerce")
            if digits == 0:
                supp[new_col] = vals.round(0).astype("Int64")
            else:
                supp[new_col] = vals.round(digits)

    add_numeric_col("Valid IMU files", "imu_n_files_valid", digits=0)
    add_numeric_col("Valid IMU duration, hours", "imu_total_duration_hours", digits=1)
    add_numeric_col("Valid PPG-HRV files", "hrv_n_files_valid", digits=0)
    add_numeric_col("Valid PPG-HRV duration, hours", "hrv_total_duration_hours", digits=1)

    def missing_reason(row: pd.Series) -> str:
        has_imu = str(row.get("Valid IMU summary", "No")) == "Yes"
        has_hrv = str(row.get("Valid PPG-HRV summary", "No")) == "Yes"
        if has_imu and has_hrv:
            return "Included in wearable-feature subset."
        if (not has_imu) and (not has_hrv):
            return "No analyzable IMU or PPG-HRV per-file records in the processed wearable-feature dataset."
        if not has_imu:
            return "No valid participant-level IMU summary in the processed wearable-feature dataset."
        if not has_hrv:
            return "No valid participant-level PPG-HRV summary in the processed wearable-feature dataset."
        return ""

    supp["Wearable-feature subset status"] = supp.apply(missing_reason, axis=1)
    return supp


def infer_clinical_wearable_family(clinical: str, wearable: str) -> str:
    """
    Conceptual families for family-specific multiplicity correction.
    These are more interpretable than correcting all exploratory pairs as one
    undifferentiated family, but both global and family-specific corrected
    p-values are exported for transparency.
    """
    activity = {"Walking Speed", "Steps/min", "cadence_spm", "enmo_mean_g", "mad_g"}
    physiology = {"HR", "RMSSD", "SDNN", "pNN50", "artifact_drop_rate"}

    if clinical in {"MoCA-K", "K-MMSE-2"} and wearable in activity:
        return "cognition_vs_activity"
    if clinical in {"FSS", "SARC-F", "EQ_5D-5L"} and wearable in activity:
        return "function_frailty_qol_vs_activity"
    if clinical in {"PSQI-K", "GAD-7", "FSS", "SARC-F"} and wearable in physiology:
        return "sleep_mood_fatigue_frailty_vs_physiology"
    if wearable in activity:
        return "other_clinical_vs_activity"
    if wearable in physiology:
        return "other_clinical_vs_physiology"
    return "other"


def add_clinical_wearable_effect_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add effect-size categories, conceptual family labels, and multiple
    correction columns to Spearman clinical-wearable correlation tables.
    """
    out = df.copy()
    if out.empty:
        return out

    if "clinical_score" in out.columns and "wearable_feature" in out.columns:
        out["conceptual_family"] = out.apply(
            lambda r: infer_clinical_wearable_family(r["clinical_score"], r["wearable_feature"]),
            axis=1,
        )
    else:
        out["conceptual_family"] = out.get("family", "unknown")

    if "rho" in out.columns:
        out["effect_size_metric"] = "Spearman rho"
        out["effect_size_value"] = out["rho"]
        out["effect_size_95CI_low"] = out.get("rho_95CI_low", np.nan)
        out["effect_size_95CI_high"] = out.get("rho_95CI_high", np.nan)
        out["effect_size_category"] = out["rho"].apply(correlation_effect_category)
        out["effect_direction"] = np.where(out["rho"] >= 0, "positive", "negative")
        out.loc[out["rho"].isna(), "effect_direction"] = "NA"
        out["moderate_or_larger_effect"] = out["rho"].abs() >= 0.30

    out = add_multiple_corrections(out, p_col="raw_p", family_col="conceptual_family")
    out["raw_p_lt_0.05"] = pd.to_numeric(out.get("raw_p"), errors="coerce") < 0.05
    out["bh_fdr_global_lt_0.05"] = pd.to_numeric(out.get("p_fdr_bh_global"), errors="coerce") < 0.05
    if "p_fdr_bh_by_family" in out.columns:
        out["bh_fdr_family_lt_0.05"] = pd.to_numeric(out["p_fdr_bh_by_family"], errors="coerce") < 0.05
    else:
        out["bh_fdr_family_lt_0.05"] = False

    out["exploratory_signal_flag"] = (
        out["raw_p_lt_0.05"] | out.get("moderate_or_larger_effect", False)
    )

    return out


def add_regression_effect_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add effect-size categories, conceptual families, and correction columns to
    age/sex-adjusted regression output.
    """
    out = df.copy()
    if out.empty:
        return out

    if "clinical_score" in out.columns and "wearable_feature" in out.columns:
        out["conceptual_family"] = out.apply(
            lambda r: infer_clinical_wearable_family(r["clinical_score"], r["wearable_feature"]),
            axis=1,
        )
    else:
        out["conceptual_family"] = "unknown"

    out["effect_size_metric"] = "standardized beta"
    out["effect_size_value"] = out.get("clinical_std_beta", np.nan)
    out["effect_size_95CI_low"] = out.get("clinical_95CI_low", np.nan)
    out["effect_size_95CI_high"] = out.get("clinical_95CI_high", np.nan)
    out["effect_size_category"] = out.get("clinical_std_beta", pd.Series(np.nan, index=out.index)).apply(
        standardized_beta_effect_category
    )
    out["effect_direction"] = np.where(out.get("clinical_std_beta", np.nan) >= 0, "positive", "negative")
    out.loc[pd.to_numeric(out.get("clinical_std_beta"), errors="coerce").isna(), "effect_direction"] = "NA"
    out["moderate_or_larger_effect"] = pd.to_numeric(
        out.get("clinical_std_beta"), errors="coerce"
    ).abs() >= 0.30

    out = add_multiple_corrections(out, p_col="clinical_p", family_col="conceptual_family")
    out["raw_p_lt_0.05"] = pd.to_numeric(out.get("clinical_p"), errors="coerce") < 0.05
    out["bh_fdr_global_lt_0.05"] = pd.to_numeric(out.get("p_fdr_bh_global"), errors="coerce") < 0.05
    out["bh_fdr_family_lt_0.05"] = pd.to_numeric(out.get("p_fdr_bh_by_family"), errors="coerce") < 0.05
    out["exploratory_signal_flag"] = (
        out["raw_p_lt_0.05"] | out["moderate_or_larger_effect"]
    )

    return out


def add_subgroup_effect_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add effect-size categories and correction columns to subgroup comparison tables.
    """
    out = df.copy()
    if out.empty:
        return out
    out["conceptual_family"] = out.get("family", "subgroup_comparison")
    out["effect_size_metric"] = out.get("effect_size_name", "effect_size")
    out["effect_size_value"] = out.get("effect_size", np.nan)
    out["effect_size_category"] = out.get("effect_size", pd.Series(np.nan, index=out.index)).apply(
        variance_effect_category
    )
    out = add_multiple_corrections(out, p_col="raw_p", family_col="conceptual_family")
    out["raw_p_lt_0.05"] = pd.to_numeric(out.get("raw_p"), errors="coerce") < 0.05
    out["bh_fdr_global_lt_0.05"] = pd.to_numeric(out.get("p_fdr_bh_global"), errors="coerce") < 0.05
    out["bh_fdr_family_lt_0.05"] = pd.to_numeric(out.get("p_fdr_bh_by_family"), errors="coerce") < 0.05
    out["moderate_or_larger_effect"] = pd.to_numeric(out.get("effect_size"), errors="coerce").abs() >= 0.06
    out["exploratory_signal_flag"] = (
        out["raw_p_lt_0.05"] | out["moderate_or_larger_effect"]
    )
    return out


def descriptive_uncertainty_table(
    df: pd.DataFrame,
    variables: List[str],
    population_name: str,
) -> pd.DataFrame:
    """
    Export mean CI, median bootstrap CI, and trimmed mean bootstrap CI.
    This allows reporting uncertainty around participant-level summaries without
    relying only on arithmetic means.
    """
    rows = []
    for v in variables:
        if v not in df.columns:
            continue
        x = safe_numeric(df[v])
        n = int(x.notna().sum())
        mean_lo, mean_hi = mean_ci_95(x)
        med_lo, med_hi = bootstrap_ci(x, stat_func=np.median, n_boot=5000, seed=42)
        trim_lo, trim_hi = bootstrap_ci(
            x, stat_func=trimmed_mean_10pct_array, n_boot=5000, seed=42
        )

        rows.append({
            "population": population_name,
            "variable": v,
            "label": VARIABLE_LABELS.get(v, v),
            "N": n,
            "missing_N": int(x.isna().sum()),
            "mean": float(x.mean()) if n else np.nan,
            "SD": float(x.std(ddof=1)) if n > 1 else np.nan,
            "mean_95CI_low": mean_lo,
            "mean_95CI_high": mean_hi,
            "median": float(x.median()) if n else np.nan,
            "median_bootstrap_95CI_low": med_lo,
            "median_bootstrap_95CI_high": med_hi,
            "IQR_Q1": float(x.quantile(0.25)) if n else np.nan,
            "IQR_Q3": float(x.quantile(0.75)) if n else np.nan,
            "trimmed_mean_10pct": trimmed_mean_10pct_array(x.dropna().to_numpy(dtype=float)) if n else np.nan,
            "trimmed_mean_10pct_bootstrap_95CI_low": trim_lo,
            "trimmed_mean_10pct_bootstrap_95CI_high": trim_hi,
            "min": float(x.min()) if n else np.nan,
            "max": float(x.max()) if n else np.nan,
        })
    return pd.DataFrame(rows)


def make_exploratory_signal_table(
    planned_corr_effects: pd.DataFrame,
    all_corr_effects: pd.DataFrame,
    adjusted_reg_effects: pd.DataFrame,
    subgroup_effects: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create one CSV-ready table of potentially interpretable exploratory signals.
    Criteria:
    - raw p < 0.05, or
    - moderate-or-larger effect size.

    This table should not be interpreted as confirmatory evidence. It is intended
    to support effect-size-based exploratory discussion.
    """
    pieces = []

    def add_common(tbl: pd.DataFrame, source: str, p_col: str, comparison_cols: List[str]):
        if tbl is None or tbl.empty:
            return
        tmp = tbl.copy()
        tmp["signal_source"] = source

        labels = []
        for _, r in tmp.iterrows():
            vals = [str(r[c]) for c in comparison_cols if c in tmp.columns and pd.notna(r.get(c))]
            labels.append(" vs ".join(vals) if vals else "")
        tmp["comparison"] = labels

        if p_col not in tmp.columns:
            tmp[p_col] = np.nan

        if "effect_size_value" not in tmp.columns:
            if "rho" in tmp.columns:
                tmp["effect_size_value"] = tmp["rho"]
            elif "clinical_std_beta" in tmp.columns:
                tmp["effect_size_value"] = tmp["clinical_std_beta"]
            elif "effect_size" in tmp.columns:
                tmp["effect_size_value"] = tmp["effect_size"]
            else:
                tmp["effect_size_value"] = np.nan

        if "effect_size_category" not in tmp.columns:
            tmp["effect_size_category"] = "NA"

        if "exploratory_signal_flag" not in tmp.columns:
            tmp["exploratory_signal_flag"] = pd.to_numeric(tmp[p_col], errors="coerce") < 0.05

        pieces.append(tmp)

    add_common(
        planned_corr_effects,
        source="planned_clinical_wearable_correlation",
        p_col="raw_p",
        comparison_cols=["clinical_score", "wearable_feature"],
    )
    add_common(
        all_corr_effects,
        source="all_clinical_wearable_correlation",
        p_col="raw_p",
        comparison_cols=["clinical_score", "wearable_feature"],
    )
    add_common(
        adjusted_reg_effects,
        source="age_sex_adjusted_regression",
        p_col="clinical_p",
        comparison_cols=["clinical_score", "wearable_feature"],
    )
    add_common(
        subgroup_effects,
        source="subgroup_comparison",
        p_col="raw_p",
        comparison_cols=["grouping", "variable"],
    )

    if not pieces:
        return pd.DataFrame()

    out = pd.concat(pieces, ignore_index=True, sort=False)
    out = out[out["exploratory_signal_flag"]].copy()

    # Ensure key columns exist
    for c in [
        "conceptual_family", "effect_size_metric", "effect_size_value",
        "effect_size_95CI_low", "effect_size_95CI_high", "effect_size_category",
        "raw_p", "clinical_p", "p_fdr_bh_global", "p_fdr_bh_by_family",
        "p_holm_global", "p_bonferroni_global", "N", "N_total", "note"
    ]:
        if c not in out.columns:
            out[c] = np.nan

    # Unified p-value column
    out["p_value_raw_unified"] = pd.to_numeric(out["raw_p"], errors="coerce")
    if "clinical_p" in out.columns:
        out["p_value_raw_unified"] = out["p_value_raw_unified"].fillna(
            pd.to_numeric(out["clinical_p"], errors="coerce")
        )

    preferred = [
        "signal_source", "conceptual_family", "comparison",
        "clinical_score", "wearable_feature", "grouping", "variable",
        "N", "N_total", "test",
        "effect_size_metric", "effect_size_value",
        "effect_size_95CI_low", "effect_size_95CI_high",
        "effect_size_category", "effect_direction",
        "p_value_raw_unified", "p_fdr_bh_global", "p_fdr_bh_by_family",
        "p_holm_global", "p_bonferroni_global",
        "moderate_or_larger_effect", "raw_p_lt_0.05",
        "bh_fdr_global_lt_0.05", "bh_fdr_family_lt_0.05",
        "note",
    ]
    keep = [c for c in preferred if c in out.columns]
    keep += [c for c in out.columns if c not in keep]

    out = out[keep].sort_values(
        by=["bh_fdr_family_lt_0.05", "moderate_or_larger_effect", "p_value_raw_unified"],
        ascending=[False, False, True],
        na_position="last",
    )
    return out

def median_iqr_range(x: pd.Series, digits: int = 2, show_range: bool = False) -> str:
    x = safe_numeric(x).dropna()
    if len(x) == 0:
        return ""
    med = x.median()
    q1 = x.quantile(0.25)
    q3 = x.quantile(0.75)
    fmt = f"{{:.{digits}f}}"
    txt = f"{fmt.format(med)} [{fmt.format(q1)}-{fmt.format(q3)}]"
    if show_range:
        txt += f"; range {fmt.format(x.min())}-{fmt.format(x.max())}"
    return txt


def epsilon_squared_kruskal(H: float, n: int, k: int) -> float:
    if n <= k or pd.isna(H):
        return np.nan
    return float(max((H - k + 1) / (n - k), 0))


def rank_biserial_from_mannwhitney(u_stat: float, n1: int, n2: int) -> float:
    if n1 <= 0 or n2 <= 0:
        return np.nan
    # Rank-biserial correlation for two independent groups.
    return float((2 * u_stat) / (n1 * n2) - 1)


def zscore_series(x: pd.Series) -> pd.Series:
    x = safe_numeric(x)
    sd = x.std(ddof=1)
    if pd.isna(sd) or sd == 0:
        return pd.Series(np.nan, index=x.index)
    return (x - x.mean()) / sd


def available_cols(df: pd.DataFrame, variables: List[str]) -> List[str]:
    return [v for v in variables if v in df.columns]


# =============================================================================
# Load and merge
# =============================================================================
def load_saved_feature_tables() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    survey_path = find_existing(SURVEY_XLSX_CANDIDATES)
    imu_path = find_existing(IMU_XLSX_CANDIDATES)
    hrv_path = find_existing(HRV_XLSX_CANDIDATES)

    survey = pd.read_excel(survey_path)
    imu = pd.read_excel(imu_path)
    hrv = pd.read_excel(hrv_path)

    for name, df in [("survey", survey), ("imu", imu), ("hrv", hrv)]:
        if "Subject No." not in df.columns:
            raise ValueError(f"'Subject No.' column not found in {name} table.")
        df["Subject No."] = normalize_subject_id(df["Subject No."])

    print(f"[LOAD] survey: {survey_path} shape={survey.shape}")
    print(f"[LOAD] imu:    {imu_path} shape={imu.shape}")
    print(f"[LOAD] hrv:    {hrv_path} shape={hrv.shape}")

    return survey, imu, hrv


def merge_participant_tables(survey: pd.DataFrame, imu: pd.DataFrame, hrv: pd.DataFrame) -> pd.DataFrame:
    imu_keep = ["Subject No.", "institution"]
    imu_keep += [c for c in [
        "imu_n_files_valid",
        "imu_total_duration_sec",
        "total_steps",
        "active_minutes",
        "cadence_spm",
        "walking_speed_mps",
        "Steps/min",
        "Walking Speed",
        "enmo_mean_g",
        "mad_g",
        # "MVPA" intentionally excluded from primary analysis, but keep if present for supplementary review.
        "MVPA",
    ] if c in imu.columns]
    imu_keep = list(dict.fromkeys(imu_keep))
    imu2 = imu[imu_keep].copy()

    hrv_keep = ["Subject No.", "institution"]
    hrv_keep += [c for c in [
        "hrv_n_files_valid",
        "hrv_total_duration_sec",
        "HR",
        "median_hr",
        "RMSSD",
        "SDNN",
        "pNN50",
        "artifact_drop_rate",
        "stress_index",
    ] if c in hrv.columns]
    hrv_keep = list(dict.fromkeys(hrv_keep))
    hrv2 = hrv[hrv_keep].copy()

    df = survey.merge(imu2, on="Subject No.", how="left", suffixes=("", "_imu"))
    df = df.merge(hrv2, on="Subject No.", how="left", suffixes=("", "_hrv"))

    # Consolidate institution/site columns
    if "institution" not in df.columns:
        df["institution"] = df["Subject No."].str[:3]
    df["institution"] = df["Subject No."].str[:3].str.lower()
    df["site"] = df["institution"].map(SITE_MAP).fillna(df["institution"])

    # Standardize age/sex variables
    if "Age" in df.columns:
        df["Age"] = safe_numeric(df["Age"])
    if "Sex_num" not in df.columns:
        if "Sex" in df.columns:
            df["Sex_num"] = safe_numeric(df["Sex"])
        else:
            df["Sex_num"] = np.nan
    if "sex_group" not in df.columns:
        df["sex_group"] = df["Sex_num"].replace({0: "Female", 1: "Male"})

    if "age_group_exploratory" not in df.columns and "Age" in df.columns:
        df["age_group_exploratory"] = pd.cut(
            df["Age"],
            bins=[0, 49, 59, 69, 150],
            labels=["<50", "50-59", "60-69", "70+"],
            right=True,
        )

    # Define wearable-valid status
    df["has_valid_imu_summary"] = df.get("imu_n_files_valid", pd.Series(np.nan, index=df.index)).notna()
    df["has_valid_hrv_summary"] = df.get("hrv_n_files_valid", pd.Series(np.nan, index=df.index)).notna()
    df["has_valid_wearable_summary"] = df["has_valid_imu_summary"] & df["has_valid_hrv_summary"]

    # Hours
    if "imu_total_duration_sec" in df.columns:
        df["imu_total_duration_hours"] = safe_numeric(df["imu_total_duration_sec"]) / 3600.0
    if "hrv_total_duration_sec" in df.columns:
        df["hrv_total_duration_hours"] = safe_numeric(df["hrv_total_duration_sec"]) / 3600.0

    # Ensure numeric
    for c in CLINICAL_VARS + WEARABLE_VARS + [
        "imu_n_files_valid", "imu_total_duration_hours",
        "hrv_n_files_valid", "hrv_total_duration_hours",
        "Age", "Sex_num"
    ]:
        if c in df.columns:
            df[c] = safe_numeric(df[c])

    return df


# =============================================================================
# Descriptive and availability tables
# =============================================================================
def availability_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n_total = len(df)

    variables = ["Age", "Sex_num"] + available_cols(df, CLINICAL_VARS) + available_cols(df, WEARABLE_VARS)
    for v in variables:
        rows.append({
            "variable": v,
            "label": VARIABLE_LABELS.get(v, v),
            "N_available": int(df[v].notna().sum()) if v in df.columns else 0,
            "N_missing": int(df[v].isna().sum()) if v in df.columns else n_total,
            "availability_pct": float(df[v].notna().mean() * 100) if v in df.columns and n_total else np.nan,
        })

    rows.append({
        "variable": "has_valid_wearable_summary",
        "label": "Participants with both IMU and PPG-HRV summaries",
        "N_available": int(df["has_valid_wearable_summary"].sum()),
        "N_missing": int((~df["has_valid_wearable_summary"]).sum()),
        "availability_pct": float(df["has_valid_wearable_summary"].mean() * 100) if n_total else np.nan,
    })

    return pd.DataFrame(rows)


def make_table2_from_merged(df: pd.DataFrame) -> pd.DataFrame:
    w = df[df["has_valid_wearable_summary"]].copy()

    def val(col, digits=1, show_range=False):
        if col not in w.columns:
            return ""
        return median_iqr_range(w[col], digits=digits, show_range=show_range)

    institution_counts = w["site"].value_counts().reindex(["SMC", "KUAH", "HPH"]).fillna(0).astype(int)
    inst_txt = "; ".join([f"{k}: {v}" for k, v in institution_counts.items() if v > 0])

    rows = [
        ["Wearable feature subset", "Participants with valid IMU and PPG-HRV summaries", f"{len(w)}/{len(df)} participants"],
        ["", "Institution distribution", inst_txt],
        ["Recording availability", "Valid IMU files per participant", val("imu_n_files_valid", 0, True)],
        ["", "Valid IMU recording duration, hours", val("imu_total_duration_hours", 1, True)],
        ["", "Valid PPG-HRV files per participant", val("hrv_n_files_valid", 0, True)],
        ["", "Valid PPG-HRV recording duration, hours", val("hrv_total_duration_hours", 1, True)],
        ["IMU-derived activity features", "Step cadence, steps/min", val("cadence_spm", 1, False)],
        ["", "Acceleration-derived estimated walking speed, m/s", val("Walking Speed", 2, False)],
        ["", "ENMO, g", val("enmo_mean_g", 3, False)],
        ["", "MAD, g", val("mad_g", 3, False)],
        ["PPG-derived HRV features", "Heart rate, beats/min", val("HR", 1, False)],
        ["", "RMSSD, ms", val("RMSSD", 1, False)],
        ["", "SDNN, ms", val("SDNN", 1, False)],
        ["", "pNN50", val("pNN50", 2, False)],
        ["", "Artifact drop rate", val("artifact_drop_rate", 2, False)],
    ]
    return pd.DataFrame(rows, columns=["Domain", "Variable", "Summary value"])


# =============================================================================
# Correlation analyses
# =============================================================================
def spearman_table(df: pd.DataFrame, pairs: List[Tuple[str, str]], family_name: str) -> pd.DataFrame:
    rows = []
    for clinical, wearable in pairs:
        if clinical not in df.columns or wearable not in df.columns:
            rows.append({
                "family": family_name,
                "clinical_score": clinical,
                "wearable_feature": wearable,
                "N": 0,
                "test": "Spearman correlation",
                "rho": np.nan,
                "rho_95CI_low": np.nan,
                "rho_95CI_high": np.nan,
                "raw_p": np.nan,
                "note": "Variable not found",
            })
            continue

        sub = df[[clinical, wearable]].copy()
        sub[clinical] = safe_numeric(sub[clinical])
        sub[wearable] = safe_numeric(sub[wearable])
        sub = sub.dropna()
        n = len(sub)

        if n < MIN_N_CORR:
            rho, p, lo, hi = np.nan, np.nan, np.nan, np.nan
            note = f"N<{MIN_N_CORR}; not tested"
        else:
            rho, p = stats.spearmanr(sub[clinical], sub[wearable])
            lo, hi = spearman_ci_95(rho, n)
            note = ""

        rows.append({
            "family": family_name,
            "clinical_score": clinical,
            "clinical_label": VARIABLE_LABELS.get(clinical, clinical),
            "wearable_feature": wearable,
            "wearable_label": VARIABLE_LABELS.get(wearable, wearable),
            "N": int(n),
            "test": "Spearman correlation",
            "rho": rho,
            "rho_95CI_low": lo,
            "rho_95CI_high": hi,
            "raw_p": p,
            "note": note,
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_fdr_bh"] = fdr_bh(out["raw_p"])
        out["significant_fdr_0.05"] = out["p_fdr_bh"] < 0.05
    return out


def all_clinical_wearable_pairs(df: pd.DataFrame) -> List[Tuple[str, str]]:
    clinical = available_cols(df, CLINICAL_VARS)
    wearable = available_cols(df, WEARABLE_VARS)
    return list(itertools.product(clinical, wearable))


# =============================================================================
# Age/sex-adjusted regression
# =============================================================================
def adjusted_regression_table(df: pd.DataFrame, pairs: List[Tuple[str, str]]) -> pd.DataFrame:
    """
    OLS model:
        wearable_feature_z ~ clinical_score_z + Age_z + Sex_num

    This tests whether the clinical score is associated with the wearable-derived feature
    after adjusting for age and sex. Coefficients are standardized for clinical and wearable
    variables. Age is also z-scored. Sex is included if both sexes are represented.
    """
    rows = []

    for clinical, wearable in pairs:
        needed = [clinical, wearable, "Age", "Sex_num"]
        if any(c not in df.columns for c in needed):
            rows.append({
                "clinical_score": clinical,
                "wearable_feature": wearable,
                "N": 0,
                "model": "wearable_z ~ clinical_z + Age_z + Sex",
                "clinical_std_beta": np.nan,
                "clinical_95CI_low": np.nan,
                "clinical_95CI_high": np.nan,
                "clinical_p": np.nan,
                "model_r2": np.nan,
                "residual_shapiro_p": np.nan,
                "breusch_pagan_p": np.nan,
                "note": "Required variable not found",
            })
            continue

        sub = df[needed].copy()
        for c in needed:
            sub[c] = safe_numeric(sub[c])
        sub = sub.dropna()
        n = len(sub)

        if n < MIN_N_REG:
            rows.append({
                "clinical_score": clinical,
                "wearable_feature": wearable,
                "N": int(n),
                "model": "wearable_z ~ clinical_z + Age_z + Sex",
                "clinical_std_beta": np.nan,
                "clinical_95CI_low": np.nan,
                "clinical_95CI_high": np.nan,
                "clinical_p": np.nan,
                "model_r2": np.nan,
                "residual_shapiro_p": np.nan,
                "breusch_pagan_p": np.nan,
                "note": f"N<{MIN_N_REG}; not tested",
            })
            continue

        sub["clinical_z"] = zscore_series(sub[clinical])
        sub["wearable_z"] = zscore_series(sub[wearable])
        sub["Age_z"] = zscore_series(sub["Age"])

        predictors = ["clinical_z", "Age_z"]
        sex_note = ""
        if sub["Sex_num"].nunique(dropna=True) >= 2:
            predictors.append("Sex_num")
        else:
            sex_note = "; sex not included because only one sex represented"

        model_df = sub[["wearable_z"] + predictors].dropna()
        if len(model_df) < MIN_N_REG:
            note = f"N after z-scoring <{MIN_N_REG}; not tested"
            rows.append({
                "clinical_score": clinical,
                "wearable_feature": wearable,
                "N": int(len(model_df)),
                "model": "wearable_z ~ clinical_z + Age_z + Sex",
                "clinical_std_beta": np.nan,
                "clinical_95CI_low": np.nan,
                "clinical_95CI_high": np.nan,
                "clinical_p": np.nan,
                "model_r2": np.nan,
                "residual_shapiro_p": np.nan,
                "breusch_pagan_p": np.nan,
                "note": note,
            })
            continue

        y = model_df["wearable_z"]
        X = sm.add_constant(model_df[predictors], has_constant="add")

        try:
            fit = sm.OLS(y, X).fit()
            beta = fit.params.get("clinical_z", np.nan)
            ci_low, ci_high = fit.conf_int().loc["clinical_z"].tolist()
            pval = fit.pvalues.get("clinical_z", np.nan)

            # Assumption checks
            resid = fit.resid
            shapiro_p = stats.shapiro(resid).pvalue if len(resid) >= 3 else np.nan

            try:
                bp = het_breuschpagan(resid, fit.model.exog)
                bp_p = bp[1]
            except Exception:
                bp_p = np.nan

            rows.append({
                "clinical_score": clinical,
                "clinical_label": VARIABLE_LABELS.get(clinical, clinical),
                "wearable_feature": wearable,
                "wearable_label": VARIABLE_LABELS.get(wearable, wearable),
                "N": int(len(model_df)),
                "model": "wearable_z ~ clinical_z + Age_z + Sex",
                "clinical_std_beta": beta,
                "clinical_95CI_low": ci_low,
                "clinical_95CI_high": ci_high,
                "clinical_p": pval,
                "model_r2": fit.rsquared,
                "residual_shapiro_p": shapiro_p,
                "breusch_pagan_p": bp_p,
                "note": "Exploratory age/sex-adjusted model" + sex_note,
            })
        except Exception as e:
            rows.append({
                "clinical_score": clinical,
                "wearable_feature": wearable,
                "N": int(len(model_df)),
                "model": "wearable_z ~ clinical_z + Age_z + Sex",
                "clinical_std_beta": np.nan,
                "clinical_95CI_low": np.nan,
                "clinical_95CI_high": np.nan,
                "clinical_p": np.nan,
                "model_r2": np.nan,
                "residual_shapiro_p": np.nan,
                "breusch_pagan_p": np.nan,
                "note": f"Model failed: {e}",
            })

    out = pd.DataFrame(rows)
    if not out.empty:
        out["clinical_p_fdr_bh"] = fdr_bh(out["clinical_p"])
        out["significant_fdr_0.05"] = out["clinical_p_fdr_bh"] < 0.05
    return out


# =============================================================================
# Exploratory subgroup tests
# =============================================================================
def kruskal_group_tests(df: pd.DataFrame, group_col: str, variables: List[str], family_name: str) -> pd.DataFrame:
    rows = []
    for v in variables:
        if v not in df.columns or group_col not in df.columns:
            continue

        sub = df[[group_col, v]].copy()
        sub[v] = safe_numeric(sub[v])
        sub = sub.dropna()

        groups = []
        levels = []
        for level, g in sub.groupby(group_col, observed=False):
            if pd.isna(level):
                continue
            vals = safe_numeric(g[v]).dropna()
            if len(vals) >= MIN_N_GROUP_TEST:
                groups.append(vals)
                levels.append(str(level))

        if len(groups) < 2:
            rows.append({
                "family": family_name,
                "grouping": group_col,
                "variable": v,
                "test": "Kruskal-Wallis",
                "statistic_name": "H",
                "statistic": np.nan,
                "df": np.nan,
                "raw_p": np.nan,
                "effect_size_name": "epsilon_squared",
                "effect_size": np.nan,
                "N_total": int(len(sub)),
                "levels_tested": "; ".join(levels),
                "min_group_N": min([len(g) for g in groups]) if groups else 0,
                "note": f"Fewer than two groups with N>={MIN_N_GROUP_TEST}",
            })
            continue

        H, p = stats.kruskal(*groups)
        N_total = sum(len(g) for g in groups)
        k = len(groups)
        eps2 = epsilon_squared_kruskal(H, N_total, k)
        rows.append({
            "family": family_name,
            "grouping": group_col,
            "variable": v,
            "variable_label": VARIABLE_LABELS.get(v, v),
            "test": "Kruskal-Wallis",
            "statistic_name": "H",
            "statistic": H,
            "df": k - 1,
            "raw_p": p,
            "effect_size_name": "epsilon_squared",
            "effect_size": eps2,
            "N_total": int(N_total),
            "levels_tested": "; ".join(levels),
            "min_group_N": int(min(len(g) for g in groups)),
            "note": "Exploratory subgroup comparison",
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_fdr_bh"] = fdr_bh(out["raw_p"])
        out["significant_fdr_0.05"] = out["p_fdr_bh"] < 0.05
    return out


def sex_group_tests(df: pd.DataFrame, variables: List[str]) -> pd.DataFrame:
    rows = []
    group_col = "sex_group"
    for v in variables:
        if v not in df.columns or group_col not in df.columns:
            continue

        sub = df[[group_col, v]].copy()
        sub[v] = safe_numeric(sub[v])
        sub = sub.dropna()

        levels = [x for x in ["Female", "Male"] if x in set(sub[group_col].astype(str))]
        if len(levels) < 2:
            continue

        g1 = safe_numeric(sub.loc[sub[group_col].astype(str) == levels[0], v]).dropna()
        g2 = safe_numeric(sub.loc[sub[group_col].astype(str) == levels[1], v]).dropna()

        if len(g1) < MIN_N_GROUP_TEST or len(g2) < MIN_N_GROUP_TEST:
            note = f"At least one sex group has N<{MIN_N_GROUP_TEST}; not tested"
            U, p, rbc = np.nan, np.nan, np.nan
        else:
            U, p = stats.mannwhitneyu(g1, g2, alternative="two-sided")
            rbc = rank_biserial_from_mannwhitney(U, len(g1), len(g2))
            note = "Exploratory subgroup comparison"

        rows.append({
            "family": "exploratory_sex_comparison",
            "grouping": group_col,
            "variable": v,
            "variable_label": VARIABLE_LABELS.get(v, v),
            "test": "Mann-Whitney U",
            "statistic_name": "U",
            "statistic": U,
            "raw_p": p,
            "effect_size_name": "rank_biserial_correlation",
            "effect_size": rbc,
            "N_total": int(len(sub)),
            f"N_{levels[0]}": int(len(g1)),
            f"N_{levels[1]}": int(len(g2)),
            "note": note,
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_fdr_bh"] = fdr_bh(out["raw_p"])
        out["significant_fdr_0.05"] = out["p_fdr_bh"] < 0.05
    return out




# =============================================================================
# Significance summary helpers
# =============================================================================
def _standardize_significance_table(df: pd.DataFrame, sheet_name: str) -> pd.DataFrame:
    """
    Convert different result sheets into one common summary table with raw and FDR significance flags.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    out.insert(0, "source_sheet", sheet_name)

    # Identify p-value columns used by each analysis type
    raw_col = None
    fdr_col = None
    for c in ["raw_p", "clinical_p"]:
        if c in out.columns:
            raw_col = c
            break
    for c in ["p_fdr_bh", "clinical_p_fdr_bh"]:
        if c in out.columns:
            fdr_col = c
            break

    if raw_col is None:
        out["raw_p_for_filter"] = np.nan
        raw_col = "raw_p_for_filter"
    if fdr_col is None:
        out["p_fdr_for_filter"] = np.nan
        fdr_col = "p_fdr_for_filter"

    out["raw_p_for_filter"] = pd.to_numeric(out[raw_col], errors="coerce")
    out["p_fdr_for_filter"] = pd.to_numeric(out[fdr_col], errors="coerce")
    out["raw_p_lt_0.05"] = out["raw_p_for_filter"] < 0.05
    out["fdr_p_lt_0.05"] = out["p_fdr_for_filter"] < 0.05
    out["raw_only_not_fdr"] = out["raw_p_lt_0.05"] & (~out["fdr_p_lt_0.05"])

    # Build a readable comparison label
    def pick(row, names):
        for n in names:
            if n in row.index and pd.notna(row[n]):
                return str(row[n])
        return ""

    labels = []
    for _, r in out.iterrows():
        left = pick(r, ["clinical_score", "x", "grouping", "family"])
        right = pick(r, ["wearable_feature", "y", "variable"])
        if left and right:
            labels.append(f"{left} vs {right}")
        elif right:
            labels.append(right)
        else:
            labels.append(left)
    out["comparison"] = labels

    preferred_cols = [
        "source_sheet", "family", "comparison",
        "clinical_score", "wearable_feature", "x", "y", "grouping", "variable",
        "N", "N_total", "min_group_N",
        "test", "statistic_name", "statistic", "df", "df1", "df2",
        "rho", "rho_95CI_low", "rho_95CI_high",
        "clinical_std_beta", "clinical_95CI_low", "clinical_95CI_high",
        "effect_size_name", "effect_size",
        raw_col, fdr_col,
        "raw_p_for_filter", "p_fdr_for_filter",
        "raw_p_lt_0.05", "fdr_p_lt_0.05", "raw_only_not_fdr",
        "note", "manuscript_use_note",
    ]
    keep = [c for c in preferred_cols if c in out.columns]
    keep += [c for c in out.columns if c not in keep]
    return out[keep]


def make_significance_summary(result_tables: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Create four reviewer-friendly significance tables:
    1) counts by analysis sheet
    2) raw p<0.05 rows
    3) FDR p<0.05 rows
    4) raw p<0.05 but FDR p>=0.05 rows
    """
    standardized = []
    for sheet, tbl in result_tables.items():
        std = _standardize_significance_table(tbl, sheet)
        if not std.empty:
            standardized.append(std)

    if standardized:
        all_sig = pd.concat(standardized, ignore_index=True)
    else:
        all_sig = pd.DataFrame()

    if all_sig.empty:
        counts = pd.DataFrame()
        raw_sig = pd.DataFrame()
        fdr_sig = pd.DataFrame()
        raw_only = pd.DataFrame()
        return counts, raw_sig, fdr_sig, raw_only

    counts = (
        all_sig.groupby("source_sheet", dropna=False)
        .agg(
            n_tests=("raw_p_for_filter", lambda x: int(pd.to_numeric(x, errors="coerce").notna().sum())),
            n_raw_p_lt_0_05=("raw_p_lt_0.05", "sum"),
            n_fdr_p_lt_0_05=("fdr_p_lt_0.05", "sum"),
            n_raw_only_not_fdr=("raw_only_not_fdr", "sum"),
        )
        .reset_index()
    )

    raw_sig = all_sig[all_sig["raw_p_lt_0.05"]].sort_values(
        ["source_sheet", "raw_p_for_filter"], na_position="last"
    )
    fdr_sig = all_sig[all_sig["fdr_p_lt_0.05"]].sort_values(
        ["source_sheet", "p_fdr_for_filter", "raw_p_for_filter"], na_position="last"
    )
    raw_only = all_sig[all_sig["raw_only_not_fdr"]].sort_values(
        ["source_sheet", "raw_p_for_filter"], na_position="last"
    )

    return counts, raw_sig, fdr_sig, raw_only


# =============================================================================
# Main
# =============================================================================
def main():
    survey, imu, hrv = load_saved_feature_tables()
    df = merge_participant_tables(survey, imu, hrv)

    clinical_vars = available_cols(df, CLINICAL_VARS)
    wearable_vars = available_cols(df, WEARABLE_VARS)
    all_vars_for_subgroup = clinical_vars + wearable_vars

    planned_pairs = [(c, w) for c, w in PLANNED_PAIRS if c in df.columns and w in df.columns]
    all_pairs = all_clinical_wearable_pairs(df)

    availability = availability_summary(df)
    table2 = make_table2_from_merged(df)

    planned_corr = spearman_table(
        df[df["has_valid_wearable_summary"]].copy(),
        planned_pairs,
        family_name="planned_full_cohort_clinical_wearable_correlation",
    )
    all_corr = spearman_table(
        df[df["has_valid_wearable_summary"]].copy(),
        all_pairs,
        family_name="all_full_cohort_clinical_wearable_correlation",
    )

    adjusted_reg = adjusted_regression_table(
        df[df["has_valid_wearable_summary"]].copy(),
        planned_pairs,
    )

    # Manuscript candidates: FDR-significant first, otherwise raw-p ranked as exploratory only.
    candidates = planned_corr.copy()
    if not candidates.empty:
        candidates = candidates.sort_values(["p_fdr_bh", "raw_p"], na_position="last")
        candidates["manuscript_use_note"] = np.where(
            candidates["p_fdr_bh"] < 0.05,
            "Candidate for main Results; FDR-adjusted p<0.05",
            "Exploratory only unless clinically justified; not FDR-significant",
        )

    # Subgroup tests should be supplementary.
    subgroup_inst = kruskal_group_tests(
        df,
        group_col="site",
        variables=all_vars_for_subgroup,
        family_name="exploratory_institution_comparison",
    )
    subgroup_age = kruskal_group_tests(
        df,
        group_col="age_group_exploratory",
        variables=all_vars_for_subgroup,
        family_name="exploratory_age_group_comparison",
    )
    subgroup_sex = sex_group_tests(df, variables=all_vars_for_subgroup)

    # Summarize raw-p and FDR-corrected significant results across all statistical outputs.
    sig_counts, sig_raw, sig_fdr, sig_raw_only = make_significance_summary({
        "main_table_candidates": candidates,
        "planned_clin_wear_corr": planned_corr,
        "age_sex_adj_regression": adjusted_reg,
        "all_clin_wear_corr": all_corr,
        "SUPP_institution_tests": subgroup_inst,
        "SUPP_age_tests": subgroup_age,
        "SUPP_sex_tests": subgroup_sex,
    })

    # -------------------------------------------------------------------------
    # Additional effect-size, uncertainty, and correction exports
    # -------------------------------------------------------------------------
    # Descriptive uncertainty for the full analytic cohort and the wearable-valid subset.
    full_descriptive_uncertainty = descriptive_uncertainty_table(
        df,
        variables=available_cols(df, ["Age", "questionnaire_score_count"] + CLINICAL_VARS),
        population_name="full_analytic_cohort",
    )
    wearable_descriptive_uncertainty = descriptive_uncertainty_table(
        df[df["has_valid_wearable_summary"]].copy(),
        variables=available_cols(df, [
            "imu_n_files_valid", "imu_total_duration_hours",
            "hrv_n_files_valid", "hrv_total_duration_hours",
        ] + WEARABLE_VARS),
        population_name="wearable_valid_subset",
    )
    descriptive_uncertainty = pd.concat(
        [full_descriptive_uncertainty, wearable_descriptive_uncertainty],
        ignore_index=True,
    )

    # Add effect-size categories, global/family-specific corrections, and exploratory flags.
    planned_corr_effects = add_clinical_wearable_effect_columns(planned_corr)
    all_corr_effects = add_clinical_wearable_effect_columns(all_corr)
    adjusted_reg_effects = add_regression_effect_columns(adjusted_reg)

    subgroup_effects = pd.concat(
        [
            add_subgroup_effect_columns(subgroup_inst),
            add_subgroup_effect_columns(subgroup_age),
            add_subgroup_effect_columns(subgroup_sex),
        ],
        ignore_index=True,
        sort=False,
    )

    # Supplementary Tables requested by reviewers.
    supp_table_s4_full_subgroup = make_supp_table_s4_full_subgroup_comparisons(subgroup_effects)
    supp_table_s5_monitoring = make_supp_table_s5_participant_monitoring_availability(df)

    exploratory_signals = make_exploratory_signal_table(
        planned_corr_effects=planned_corr_effects,
        all_corr_effects=all_corr_effects,
        adjusted_reg_effects=adjusted_reg_effects,
        subgroup_effects=subgroup_effects,
    )

    # Manuscript-focused outputs: planned analyses only, with future sample-size estimates.
    manuscript_results_only, manuscript_sample_size, manuscript_summary = make_manuscript_ready_results(
        planned_corr_effects=planned_corr_effects,
        adjusted_reg_effects=adjusted_reg_effects,
    )

    # Simplified manuscript-facing tables with only the key columns.
    manuscript_results_simple = make_simple_manuscript_result_table(manuscript_results_only)
    manuscript_sample_size_simple = make_simple_sample_size_table(manuscript_sample_size)

    # Save standalone CSV files for manuscript/supplementary inspection.
    descriptive_uncertainty.to_csv(
        OUT_CSV_DESCRIPTIVE_UNCERTAINTY, index=False, encoding="utf-8-sig"
    )
    planned_corr_effects.to_csv(
        OUT_CSV_PLANNED_CORR_EFFECTS, index=False, encoding="utf-8-sig"
    )
    all_corr_effects.to_csv(
        OUT_CSV_ALL_CORR_EFFECTS, index=False, encoding="utf-8-sig"
    )
    adjusted_reg_effects.to_csv(
        OUT_CSV_ADJUSTED_REG_EFFECTS, index=False, encoding="utf-8-sig"
    )
    subgroup_effects.to_csv(
        OUT_CSV_SUBGROUP_EFFECTS, index=False, encoding="utf-8-sig"
    )
    exploratory_signals.to_csv(
        OUT_CSV_EXPLORATORY_SIGNALS, index=False, encoding="utf-8-sig"
    )

    # Save manuscript-ready CSV files separately.
    table2.to_csv(OUT_CSV_MANUSCRIPT_TABLE2, index=False, encoding="utf-8-sig")
    manuscript_results_only.to_csv(
        OUT_CSV_MANUSCRIPT_RESULTS_ONLY, index=False, encoding="utf-8-sig"
    )
    manuscript_results_simple.to_csv(
        OUT_CSV_MANUSCRIPT_RESULTS_SIMPLE, index=False, encoding="utf-8-sig"
    )
    # Keep a planned-correlation-only CSV because this is the safest association table for the manuscript.
    manuscript_planned_only = manuscript_results_only[
        manuscript_results_only.get("analysis_type", pd.Series(dtype=str)).astype(str).eq("planned_spearman_correlation")
    ].copy() if not manuscript_results_only.empty else pd.DataFrame()
    manuscript_planned_only.to_csv(
        OUT_CSV_MANUSCRIPT_PLANNED_RESULTS, index=False, encoding="utf-8-sig"
    )
    manuscript_planned_simple = make_simple_manuscript_result_table(manuscript_planned_only)
    manuscript_planned_simple.to_csv(
        OUT_CSV_MANUSCRIPT_PLANNED_SIMPLE, index=False, encoding="utf-8-sig"
    )
    manuscript_sample_size.to_csv(
        OUT_CSV_MANUSCRIPT_SAMPLE_SIZE, index=False, encoding="utf-8-sig"
    )
    manuscript_sample_size_simple.to_csv(
        OUT_CSV_MANUSCRIPT_SAMPLE_SIZE_SIMPLE, index=False, encoding="utf-8-sig"
    )
    manuscript_summary.to_csv(
        OUT_CSV_MANUSCRIPT_SUMMARY, index=False, encoding="utf-8-sig"
    )

    # Save Supplementary Tables S4 and S5 as standalone CSV files.
    supp_table_s4_full_subgroup.to_csv(
        OUT_CSV_SUPP_TABLE_S4, index=False, encoding="utf-8-sig"
    )
    supp_table_s5_monitoring.to_csv(
        OUT_CSV_SUPP_TABLE_S5, index=False, encoding="utf-8-sig"
    )

    variable_dictionary = pd.DataFrame([
        {"variable": k, "label": v} for k, v in VARIABLE_LABELS.items()
    ])

    notes = pd.DataFrame([
        {
            "item": "analysis_frame",
            "note": "Survey, IMU, and PPG-HRV participant-level outputs were merged by Subject No.",
        },
        {
            "item": "main_analysis_population",
            "note": "Clinical-wearable associations are calculated in participants with both valid IMU and PPG-HRV summaries.",
        },
        {
            "item": "main_statistics",
            "note": "Planned full-cohort Spearman correlations with Benjamini-Hochberg FDR correction are recommended for main Results.",
        },
        {
            "item": "secondary_statistics",
            "note": "Age/sex-adjusted OLS models are exploratory and should be interpreted cautiously because sample size is small.",
        },
        {
            "item": "subgroup_statistics",
            "note": "Institution, age-band, and sex tests are exported as supplementary exploratory analyses only.",
        },
        {
            "item": "MVPA",
            "note": "MVPA is excluded from primary analysis because the current active-minute-derived values may exceed 100%; recalculate before manuscript use.",
        },
        {
            "item": "walking_speed",
            "note": "Walking Speed should be described as acceleration-derived estimated walking speed, not laboratory-measured gait speed.",
        },
        {
            "item": "multiple_comparisons",
            "note": "FDR-adjusted p-values are provided. Avoid presenting raw p-values as primary evidence.",
        },
        {
            "item": "supplementary_table_s4",
            "note": "Full institution-, age-band-, and sex-based subgroup comparison results are exported for reviewer transparency.",
        },
        {
            "item": "supplementary_table_s5",
            "note": "Participant-level monitoring and wearable-feature availability are exported with anonymized participant codes.",
        },
    ])

    # Save integrated dataset
    df.to_excel(OUT_DATASET_XLSX, index=False)

    # Save results workbook
    with pd.ExcelWriter(OUT_RESULTS_XLSX, engine="openpyxl") as writer:
        notes.to_excel(writer, sheet_name="README", index=False)
        availability.to_excel(writer, sheet_name="availability_summary", index=False)
        table2.to_excel(writer, sheet_name="Table2_wearable_summary", index=False)
        candidates.to_excel(writer, sheet_name="main_table_candidates", index=False)
        planned_corr.to_excel(writer, sheet_name="planned_clin_wear_corr", index=False)
        adjusted_reg.to_excel(writer, sheet_name="age_sex_adj_regression", index=False)
        all_corr.to_excel(writer, sheet_name="all_clin_wear_corr", index=False)
        subgroup_inst.to_excel(writer, sheet_name="SUPP_institution_tests", index=False)
        subgroup_age.to_excel(writer, sheet_name="SUPP_age_tests", index=False)
        subgroup_sex.to_excel(writer, sheet_name="SUPP_sex_tests", index=False)

        # Reviewer-friendly significance overview
        sig_counts.to_excel(writer, sheet_name="SIG_summary_counts", index=False)
        sig_raw.to_excel(writer, sheet_name="SIG_raw_p_lt_0_05", index=False)
        sig_fdr.to_excel(writer, sheet_name="SIG_FDR_p_lt_0_05", index=False)
        sig_raw_only.to_excel(writer, sheet_name="SIG_raw_only_not_FDR", index=False)

        # Effect-size / uncertainty supplementary sheets
        descriptive_uncertainty.to_excel(writer, sheet_name="EFF_descriptive_CI", index=False)
        planned_corr_effects.to_excel(writer, sheet_name="EFF_planned_corr", index=False)
        all_corr_effects.to_excel(writer, sheet_name="EFF_all_corr", index=False)
        adjusted_reg_effects.to_excel(writer, sheet_name="EFF_adj_reg", index=False)
        subgroup_effects.to_excel(writer, sheet_name="EFF_subgroups", index=False)
        exploratory_signals.to_excel(writer, sheet_name="EFF_exploratory_signals", index=False)

        # Manuscript-focused sheets
        manuscript_results_only.to_excel(writer, sheet_name="MS_results_to_consider", index=False)
        manuscript_planned_only.to_excel(writer, sheet_name="MS_planned_results", index=False)
        manuscript_sample_size.to_excel(writer, sheet_name="MS_future_sample_size", index=False)
        manuscript_summary.to_excel(writer, sheet_name="MS_summary_counts", index=False)

        # Simplified manuscript-focused sheets with only key columns
        manuscript_results_simple.to_excel(writer, sheet_name="MS_results_simple", index=False)
        manuscript_planned_simple.to_excel(writer, sheet_name="MS_planned_simple", index=False)
        manuscript_sample_size_simple.to_excel(writer, sheet_name="MS_sample_size_simple", index=False)

        # Supplementary reviewer-response tables
        supp_table_s4_full_subgroup.to_excel(writer, sheet_name="SUPP_S4_subgroup_full", index=False)
        supp_table_s5_monitoring.to_excel(writer, sheet_name="SUPP_S5_monitoring", index=False)

        variable_dictionary.to_excel(writer, sheet_name="variable_dictionary", index=False)
        df.to_excel(writer, sheet_name="integrated_dataset", index=False)

    print("\nDONE")
    print(f"- Integrated participant dataset: {OUT_DATASET_XLSX}")
    print(f"- Integrated statistics workbook: {OUT_RESULTS_XLSX}")
    print("\nSignificance summary:")
    if sig_counts.empty:
        print("- No valid p-values found.")
    else:
        for _, r in sig_counts.iterrows():
            print(
                f"- {r['source_sheet']}: "
                f"tests={int(r['n_tests'])}, "
                f"raw p<0.05={int(r['n_raw_p_lt_0_05'])}, "
                f"FDR p<0.05={int(r['n_fdr_p_lt_0_05'])}, "
                f"raw-only={int(r['n_raw_only_not_fdr'])}"
            )

    print("\nAdditional effect-size / uncertainty CSV exports:")
    print(f"- Descriptive uncertainty: {OUT_CSV_DESCRIPTIVE_UNCERTAINTY}")
    print(f"- Planned correlations:    {OUT_CSV_PLANNED_CORR_EFFECTS}")
    print(f"- All correlations:        {OUT_CSV_ALL_CORR_EFFECTS}")
    print(f"- Adjusted regression:     {OUT_CSV_ADJUSTED_REG_EFFECTS}")
    print(f"- Subgroup effects:        {OUT_CSV_SUBGROUP_EFFECTS}")
    print(f"- Exploratory signals:     {OUT_CSV_EXPLORATORY_SIGNALS}")
    print(f"- Supplementary Table S4:  {OUT_CSV_SUPP_TABLE_S4}")
    print(f"- Supplementary Table S5:  {OUT_CSV_SUPP_TABLE_S5}")

    print("\nSuggested next step:")
    print("Open 'SIG_FDR_p_lt_0_05' first. These are the only statistically corrected candidates.")
    print("Open 'SIG_raw_only_not_FDR' to see nominal findings that should be described only as exploratory.")
    print("Keep institution/age/sex subgroup analyses in supplementary tables.")


if __name__ == "__main__":
    main()
