from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.paths import REPORTS_DIR


REQUIRED_COLUMNS = [
    "NCTId",
    "Title",
    "Summary",
    "Condition",
    "Intervention",
    "Criteria",
    "MinAge",
    "MaxAge",
    "Sex",
    "Phase",
    "Sponsor",
    "Locations",
]


def _normalise_sex(value: str) -> str:
    text = str(value).strip().upper()
    if text in {"M", "MALE"}:
        return "MALE"
    if text in {"F", "FEMALE"}:
        return "FEMALE"
    return "ALL"


def compute_quality_metrics(df: pd.DataFrame) -> dict[str, object]:
    missing_share = df.isna().mean().sort_values(ascending=False)
    duplicate_nct = int(df["NCTId"].duplicated().sum()) if "NCTId" in df.columns else 0

    sex_values = df["Sex"].fillna("ALL").map(_normalise_sex) if "Sex" in df.columns else pd.Series(dtype=str)
    phase_values = df["Phase"].fillna("UNKNOWN").astype(str) if "Phase" in df.columns else pd.Series(dtype=str)

    min_age = pd.to_numeric(df.get("MinAge_Float"), errors="coerce") if "MinAge_Float" in df.columns else pd.Series(dtype=float)
    max_age = pd.to_numeric(df.get("MaxAge_Float"), errors="coerce") if "MaxAge_Float" in df.columns else pd.Series(dtype=float)
    age_valid = float((min_age.fillna(0) >= 0).mean()) if not min_age.empty else 0.0
    max_age_valid = float((max_age.fillna(150) >= min_age.fillna(0)).mean()) if not min_age.empty and not max_age.empty else 0.0

    completeness = float((1 - df.isna().mean().mean()) * 100) if len(df.columns) else 0.0
    uniqueness = 100.0 * (1 - duplicate_nct / len(df)) if len(df) else 0.0

    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "completeness_pct": round(completeness, 2),
        "uniqueness_pct": round(uniqueness, 2),
        "duplicate_nct_rows": duplicate_nct,
        "top_missing_columns": missing_share.head(5).round(3).to_dict(),
        "sex_distribution": sex_values.value_counts(dropna=False).to_dict() if not sex_values.empty else {},
        "phase_distribution": phase_values.value_counts(dropna=False).to_dict() if not phase_values.empty else {},
        "min_age_non_negative_pct": round(age_valid * 100, 2),
        "max_age_gte_min_age_pct": round(max_age_valid * 100, 2),
    }


def render_quality_report(metrics: dict[str, object], file_name: str) -> str:
    lines = [
        f"# Data Quality Report - {file_name}",
        "",
        "## Overview",
        f"- Rows: {metrics['rows']}",
        f"- Columns: {metrics['columns']}",
        f"- Completeness: {metrics['completeness_pct']}%",
        f"- Uniqueness: {metrics['uniqueness_pct']}%",
        f"- Duplicate NCTId rows: {metrics['duplicate_nct_rows']}",
        f"- Non-negative MinAge: {metrics['min_age_non_negative_pct']}%",
        f"- MaxAge >= MinAge: {metrics['max_age_gte_min_age_pct']}%",
        "",
        "## Top Missing Columns",
    ]

    if metrics["top_missing_columns"]:
        for column, value in metrics["top_missing_columns"].items():
            lines.append(f"- {column}: {value:.3f}")
    else:
        lines.append("- No missing values detected")

    lines.extend([
        "",
        "## Sex Distribution",
    ])
    if metrics["sex_distribution"]:
        for value, count in metrics["sex_distribution"].items():
            lines.append(f"- {value}: {count}")
    else:
        lines.append("- Not available")

    lines.extend([
        "",
        "## Phase Distribution",
    ])
    if metrics["phase_distribution"]:
        for value, count in metrics["phase_distribution"].items():
            lines.append(f"- {value}: {count}")
    else:
        lines.append("- Not available")

    return "\n".join(lines) + "\n"


def build_quality_report(input_path: str | Path, output_path: str | Path | None = None) -> Path:
    input_path = Path(input_path)
    output_path = Path(output_path) if output_path is not None else REPORTS_DIR / "data_quality_report.md"

    df = pd.read_csv(input_path)
    metrics = compute_quality_metrics(df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_quality_report(metrics, input_path.name), encoding="utf-8")

    summary_path = output_path.with_suffix(".json")
    summary_path.write_text(pd.Series(metrics).to_json(indent=2), encoding="utf-8")
    return output_path


if __name__ == "__main__":
    candidate = REPORTS_DIR.parent / "processed" / "cardio_trials_cleaned_final.csv"
    if candidate.exists():
        report_path = build_quality_report(candidate)
        print(f"Saved data quality report to {report_path}")
    else:
        print("No processed dataset found. Run the cleaning script first.")