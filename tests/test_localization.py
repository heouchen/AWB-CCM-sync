import json
from copy import deepcopy
from pathlib import Path

import pytest

from awb_ccm_sync import benchmark
from awb_ccm_sync.localization import format_report_table, localize_report


@pytest.fixture
def saved_report():
    filename = Path(__file__).resolve().parents[1] / "reports" / "method_comparison.json"
    return json.loads(filename.read_text(encoding="utf-8"))


def test_chinese_labels_preserve_metrics_models_and_input_report(saved_report) -> None:
    original = deepcopy(saved_report)
    english = localize_report(saved_report)
    chinese = localize_report(saved_report, "zh")
    assert saved_report == original
    assert english["protocol"]["language"] == "en"
    assert chinese["protocol"]["language"] == "zh"
    assert all(row["label"].isascii() for row in english["methods"])
    assert all(en["label"] != zh["label"] for en, zh in zip(english["methods"], chinese["methods"]))
    for row in english["methods"]:
        row.pop("label")
    for row in chinese["methods"]:
        row.pop("label")
    chinese["protocol"]["language"] = "en"
    assert english == chinese


def test_cli_defaults_to_english_and_writes_requested_label_language(
    saved_report, tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(
        benchmark, "run_method_comparison",
        lambda **options: localize_report(saved_report, options["language"]),
    )
    output = tmp_path / "nested" / "report.json"
    assert benchmark.main(["--output", str(output)]) == 0
    assert json.loads(capsys.readouterr().out)["protocol"]["language"] == "en"
    assert json.loads(output.read_text(encoding="utf-8"))["protocol"]["language"] == "en"
    assert benchmark.main(["--language", "zh", "--output", str(output)]) == 0
    displayed = json.loads(capsys.readouterr().out)
    assert displayed == json.loads(output.read_text(encoding="utf-8"))
    assert displayed["methods"][0]["label"] == "仅 AWB 同步"


def test_invalid_language_fails_before_running_the_benchmark(monkeypatch) -> None:
    def unexpected_capture(**kwargs):
        pytest.fail("Unsupported language must not start spectral capture.")

    monkeypatch.setattr(benchmark, "generate_spectral_dataset", unexpected_capture)
    with pytest.raises(ValueError, match="language"):
        benchmark.run_method_comparison(language="invalid")


def test_unknown_method_keeps_its_label() -> None:
    report = {"protocol": {}, "methods": [{"method": "external", "label": "External model"}]}
    assert localize_report(report, "zh")["methods"][0]["label"] == "External model"


def test_chinese_table_stdout_keeps_complete_json_export(saved_report, tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        benchmark, "run_method_comparison",
        lambda **options: localize_report(saved_report, options["language"]),
    )
    output = tmp_path / "report.json"
    benchmark.main(["--format", "table", "--language", "zh", "--output", str(output)])
    displayed = capsys.readouterr().out
    assert "平均角度" in displayed and "2.5096" in displayed
    stored = json.loads(output.read_text(encoding="utf-8"))
    assert len(stored["methods"]) == len(saved_report["methods"])
    assert stored["methods"][0]["training"] == saved_report["methods"][0]["training"]
    english_table = format_report_table(saved_report)
    assert "Mean angle" in english_table
    assert english_table.index("Conditional nonlinear color surfaces") < english_table.index("AWB only")
