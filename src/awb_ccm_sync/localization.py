"""Optional presentation labels; model IDs and numerical data are language-neutral."""

from __future__ import annotations

from copy import deepcopy
from typing import Any
from unicodedata import east_asian_width

CHINESE_METHOD_LABELS = {
    "awb_only": "仅 AWB 同步",
    "fixed_matrix_9_hybrid": "固定 3×3 矩阵 M（9 参数）",
    "fixed_matrix_6_hybrid": "固定 M（G 归一化，6 参数）",
    "local_matrix_idw": "分光源矩阵 + 白点插值",
    "chroma_polynomial_2_hybrid": "直接二阶色度多项式",
    "chroma_polynomial_3_hybrid": "直接三阶色度多项式",
    "root_polynomial_2_hybrid": "二阶根多项式 RPCC",
    "proposed_coefficient": "白点条件化矩阵，系数最小二乘",
    "proposed_hybrid": "白点条件化矩阵，联合损失",
    "proposed_angular": "白点条件化矩阵，纯角度损失",
    "proposed_color_surfaces": "白点条件化非线性彩色曲面",
    "color_surfaces_mean_selection": "原非线性曲面，数值差分",
    "color_surfaces_without_white": "同阶彩色曲面，移除白点特征",
}


def localize_report(report: dict[str, Any], language: str = "en") -> dict[str, Any]:
    """Copy a default-English report, optionally translating method labels."""
    if language not in ("en", "zh"):
        raise ValueError("language must be 'en' or 'zh'.")
    localized = deepcopy(report)
    localized["protocol"]["language"] = language
    if language == "zh":
        for method in localized["methods"]:
            method["label"] = CHINESE_METHOD_LABELS.get(method["method"], method["label"])
    return localized


def format_report_table(report: dict[str, Any]) -> str:
    """Render an angle-ranked summary without changing the complete report."""
    headers = (
        ("方案", "平均角度 °", "P95 °", "相对 RGB RMSE")
        if report["protocol"].get("language") == "zh"
        else ("Method", "Mean angle °", "P95 °", "Relative RGB RMSE")
    )
    rows = [
        (
            method["label"],
            f'{method["angle_mean_deg"]:.4f}',
            f'{method["angle_p95_deg"]:.4f}',
            f'{method["relative_rgb_rmse"]:.5f}',
        )
        for method in sorted(report["methods"], key=lambda method: method["angle_mean_deg"])
    ]

    def width(text: str) -> int:
        return sum(2 if east_asian_width(char) in ("W", "F") else 1 for char in text)

    widths = [max(width(row[column]) for row in [headers, *rows]) for column in range(4)]

    def line(row: tuple[str, ...]) -> str:
        return "  ".join(
            text + " " * (widths[index] - width(text)) if index == 0
            else " " * (widths[index] - width(text)) + text
            for index, text in enumerate(row)
        )

    return "\n".join([line(headers), "  ".join("-" * size for size in widths), *map(line, rows)])
