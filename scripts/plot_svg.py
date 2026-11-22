#!/usr/bin/env python3
"""Render docs/parallel_scaling.svg from results/parallel.csv."""
from __future__ import annotations

import csv
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

MODE_LABELS = {
    "threads": "threads (w=12)",
    "proc_cold": "proc_cold (w=12)",
    "serial": "py serial (w=1)",
    "proc_reuse": "proc_reuse (w=12)",
    "mj_rollout": "mj_rollout (w=12)",
    "cpp_openmp_1": "cpp_openmp (w=1)",
    "cpp_openmp_4": "cpp_openmp (w=4)",
    "cpp_openmp_12": "cpp_openmp (w=12)",
}

COLORS = {
    "threads": "#f85149",
    "proc_cold": "#d29922",
    "serial": "#8b949e",
    "proc_reuse": "#58a6ff",
    "mj_rollout": "#a371f7",
    "cpp_openmp_1": "#3fb950",
    "cpp_openmp_4": "#2ea043",
    "cpp_openmp_12": "#56d364",
}


def _fmt_rate(val: float) -> str:
    if val >= 1e6:
        return f"{val / 1e6:.2f}M/s"
    if val >= 1e3:
        return f"{val / 1e3:.0f}k/s"
    return f"{val:.0f}/s"


def _pick_bars(rows: list[dict], model: str, steps: int) -> list[tuple[str, float, float]]:
    subset = [r for r in rows if r["model"] == model and int(r["steps_per_task"]) == steps]
    by_key = {(r["mode"], int(r["workers"])): r for r in subset}
    order = [
        ("threads", 12, "threads"),
        ("proc_cold", 12, "proc_cold"),
        ("serial", 1, "serial"),
        ("proc_reuse", 12, "proc_reuse"),
        ("mj_rollout", 12, "mj_rollout"),
        ("cpp_openmp", 1, "cpp_openmp_1"),
        ("cpp_openmp", 4, "cpp_openmp_4"),
        ("cpp_openmp", 12, "cpp_openmp_12"),
    ]
    bars = []
    for mode, workers, tag in order:
        row = by_key.get((mode, workers))
        if row is not None:
            bars.append((tag, float(row["env_steps_per_s"]), float(row["speedup"])))
    return bars


def render(csv_path: pathlib.Path, out_path: pathlib.Path) -> None:
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    panels = [
        ("1body · 4,000 steps/task (Python-overhead bound)", _pick_bars(rows, "1body", 4000)),
        ("12body · 4,000 steps/task (physics-compute bound)", _pick_bars(rows, "12body", 4000)),
    ]

    width, height = 1040, 420
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" rx="12" fill="#0d1117"/>',
        '<text x="32" y="38" fill="#f0f6fc" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700">'
        'MuJoCo 12-Thread Parallelism: Python GIL vs Process Reuse vs C++ OpenMP</text>',
        '<text x="32" y="60" fill="#8b949e" font-family="Segoe UI, Arial, sans-serif" font-size="12">'
        'WSL2 Ubuntu 24.04 · Intel i7-14650HX (6 physical cores / 12 threads) · 48 tasks · MuJoCo 4.0.1 (CPU)</text>',
    ]

    for idx, (title, bars) in enumerate(panels):
        x0 = 32 + idx * 504
        y0 = 92
        panel_w = 472
        max_val = max((v for _, v, _ in bars), default=1.0)
        bar_area_x = x0 + 135
        bar_area_w = panel_w - 270

        lines.append(
            f'<rect x="{x0}" y="{y0}" width="{panel_w}" height="296" rx="8" fill="#161b22" stroke="#30363d"/>'
        )
        lines.append(
            f'<text x="{x0 + 16}" y="{y0 + 26}" fill="#e6edf3" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="13" font-weight="600">{title}</text>'
        )

        for b_idx, (tag, rate, speedup) in enumerate(bars):
            by = y0 + 50 + b_idx * 30
            bw = max(3.0, (rate / max_val) * bar_area_w)
            color = COLORS[tag]
            label = MODE_LABELS[tag]
            lines.append(
                f'<text x="{bar_area_x - 8}" y="{by + 14}" text-anchor="end" fill="#c9d1d9" '
                f'font-family="Consolas, monospace" font-size="11">{label}</text>'
            )
            lines.append(
                f'<rect x="{bar_area_x}" y="{by + 2}" width="{bw:.1f}" height="16" rx="3" fill="{color}"/>'
            )
            lines.append(
                f'<text x="{bar_area_x + bw + 6:.1f}" y="{by + 14}" fill="#e6edf3" '
                f'font-family="Consolas, monospace" font-size="11">{_fmt_rate(rate)} ({speedup:.2f}×)</text>'
            )

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    csv_in = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "parallel.csv"
    svg_out = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs" / "parallel_scaling.svg"
    render(csv_in, svg_out)
