import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.cleaner import build_search_text, clean_medical_text


def test_clean_medical_text_removes_noise_and_collapses_whitespace():
    raw = "  ***Heart Failure***\nStudy for\tpatients  with  severe disease  "
    cleaned = clean_medical_text(raw)

    assert "Heart Failure" in cleaned
    assert "\n" not in cleaned
    assert "\t" not in cleaned
    assert "  " not in cleaned


def test_build_search_text_includes_condition_and_intervention():
    row = {
        "Title": "Cardiac Rehab Program",
        "Condition": "Heart Failure",
        "Intervention": "Exercise Therapy",
        "Summary": "Patients with shortness of breath.",
        "Criteria": "Adults with reduced ejection fraction.",
    }

    text = build_search_text(row)
    assert "Heart Failure" in text
    assert "Exercise Therapy" in text
    assert "Cardiac Rehab Program" in text
    assert "shortness of breath" in text
