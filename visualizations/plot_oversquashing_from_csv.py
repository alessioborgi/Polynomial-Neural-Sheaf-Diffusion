#!/usr/bin/env python3
"""
Create oversquashing comparison figures directly from saved CSV curves.

This script reads the per-dataset CSV files produced by
`visualizations/oversquashing.py` and writes one SVG figure per dataset.
It uses only the Python standard library so it still works when matplotlib
or Pillow are unavailable.
"""

import argparse
import csv
import math
import os
from typing import Dict, List, Tuple


Curve = Tuple[List[float], List[float]]


LABELS = {
    "diag_nsd": "DIAG-NSD",
    "diag_poly": "DIAG-POLY",
    "bundle_nsd": "BUNDLE-NSD",
    "bundle_poly": "BUNDLE-POLY",
    "general_nsd": "GENERAL-NSD",
    "general_poly": "GENERAL-POLY",
}


COLORS = {
    "diag_nsd": "#1f77b4",
    "diag_poly": "#4c9ed9",
    "bundle_nsd": "#d62728",
    "bundle_poly": "#f28e8e",
    "general_nsd": "#2ca02c",
    "general_poly": "#7bc87c",
}


ORDER = [
    "diag_nsd",
    "diag_poly",
    "bundle_nsd",
    "bundle_poly",
    "general_nsd",
    "general_poly",
]


def load_curve(path: str) -> Curve:
    xs: List[float] = []
    ys: List[float] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            x = float(row["distance"])
            y_raw = row["influence_norm"].strip().lower()
            y = float("nan") if y_raw == "nan" else float(y_raw)
            xs.append(x)
            ys.append(y)
    return xs, ys


def svg_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def build_svg(title: str, curves: Dict[str, Curve], out_path: str) -> None:
    width, height = 980, 620
    left, right, top, bottom = 85, 24, 64, 76
    plot_w = width - left - right
    plot_h = height - top - bottom

    valid_x: List[float] = []
    valid_y: List[float] = []
    for xs, ys in curves.values():
        valid_x.extend(x for x in xs if math.isfinite(x))
        valid_y.extend(y for y in ys if math.isfinite(y) and y > 0.0)

    if not valid_x or not valid_y:
        raise RuntimeError(f"No plottable data found for {out_path}")

    x_min, x_max = min(valid_x), max(valid_x)
    y_min, y_max = min(valid_y), max(valid_y)
    y_min_log = math.floor(math.log10(y_min))
    y_max_log = math.ceil(math.log10(y_max))

    def x_to_px(x: float) -> float:
        if x_max == x_min:
            return left + plot_w / 2.0
        return left + ((x - x_min) / (x_max - x_min)) * plot_w

    def y_to_px(y: float) -> float:
        ly = math.log10(y)
        if y_max_log == y_min_log:
            return top + plot_h / 2.0
        return top + (1.0 - (ly - y_min_log) / (y_max_log - y_min_log)) * plot_h

    parts: List[str] = []
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">')
    parts.append('<rect width="100%" height="100%" fill="white"/>')
    parts.append(f'<text x="{width / 2:.1f}" y="34" text-anchor="middle" font-size="22" font-family="Arial, sans-serif" font-weight="bold">{svg_escape(title)}</text>')

    # Gridlines and y ticks
    for exp in range(y_min_log, y_max_log + 1):
        val = 10 ** exp
        y = y_to_px(val)
        parts.append(f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_w}" y2="{y:.2f}" stroke="#d9d9d9" stroke-width="1" stroke-dasharray="4 4"/>')
        parts.append(f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" font-size="12" font-family="Arial, sans-serif" fill="#444">1e{exp}</text>')

    # X ticks
    for x in range(int(x_min), int(x_max) + 1):
        px = x_to_px(float(x))
        parts.append(f'<line x1="{px:.2f}" y1="{top}" x2="{px:.2f}" y2="{top + plot_h}" stroke="#efefef" stroke-width="1"/>')
        parts.append(f'<text x="{px:.2f}" y="{top + plot_h + 24}" text-anchor="middle" font-size="12" font-family="Arial, sans-serif" fill="#444">{x}</text>')

    # Axes
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#222" stroke-width="1.5"/>')
    parts.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#222" stroke-width="1.5"/>')
    parts.append(f'<text x="{left + plot_w / 2:.1f}" y="{height - 24}" text-anchor="middle" font-size="16" font-family="Arial, sans-serif">Hop distance d</text>')
    parts.append(f'<text x="26" y="{top + plot_h / 2:.1f}" text-anchor="middle" font-size="16" font-family="Arial, sans-serif" transform="rotate(-90 26 {top + plot_h / 2:.1f})">Influence I(d) normalized by I(0)</text>')

    # Curves
    for key in ORDER:
        if key not in curves:
            continue
        xs, ys = curves[key]
        color = COLORS[key]
        pts: List[str] = []
        for x, y in zip(xs, ys):
            if not (math.isfinite(x) and math.isfinite(y) and y > 0.0):
                continue
            pts.append(f"{x_to_px(x):.2f},{y_to_px(y):.2f}")
        if len(pts) >= 2:
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{" ".join(pts)}"/>')
        for x, y in zip(xs, ys):
            if not (math.isfinite(x) and math.isfinite(y) and y > 0.0):
                continue
            parts.append(f'<circle cx="{x_to_px(x):.2f}" cy="{y_to_px(y):.2f}" r="3.4" fill="{color}" stroke="white" stroke-width="1"/>')

    # Legend
    legend_x = left + plot_w - 170
    legend_y = top + 14
    parts.append(f'<rect x="{legend_x - 14}" y="{legend_y - 22}" width="184" height="160" rx="8" fill="white" stroke="#cccccc"/>')
    for idx, key in enumerate([k for k in ORDER if k in curves]):
        y = legend_y + idx * 24
        parts.append(f'<line x1="{legend_x}" y1="{y}" x2="{legend_x + 24}" y2="{y}" stroke="{COLORS[key]}" stroke-width="3"/>')
        parts.append(f'<circle cx="{legend_x + 12}" cy="{y}" r="3.4" fill="{COLORS[key]}" stroke="white" stroke-width="1"/>')
        parts.append(f'<text x="{legend_x + 34}" y="{y + 4}" font-size="12" font-family="Arial, sans-serif" fill="#222">{LABELS[key]}</text>')

    parts.append("</svg>")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, required=True, help="Oversquashing output directory containing curves/<dataset>/*.csv")
    args = parser.parse_args()

    curves_root = os.path.join(args.out_dir, "curves")
    if not os.path.isdir(curves_root):
        raise FileNotFoundError(f"Missing curves directory: {curves_root}")

    for dataset in sorted(os.listdir(curves_root)):
        ds_dir = os.path.join(curves_root, dataset)
        if not os.path.isdir(ds_dir):
            continue

        curves: Dict[str, Curve] = {}
        for name in ORDER:
            csv_path = os.path.join(ds_dir, f"{name}.csv")
            if os.path.exists(csv_path):
                curves[name] = load_curve(csv_path)

        if not curves:
            continue

        out_path = os.path.join(args.out_dir, f"{dataset}_oversquash_influence.svg")
        title = f"{dataset.upper()} | Influence decay vs hop distance (normalized) | log-scale"
        build_svg(title=title, curves=curves, out_path=out_path)
        print(f"[save] {out_path}")


if __name__ == "__main__":
    main()
