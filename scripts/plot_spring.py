"""Plot angle at the inspection time from the release sweep (matplotlib)."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

docs = Path(__file__).resolve().parents[1] / "docs"
with (docs / "return_spring.csv").open(encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
x = [float(r["release_deg"]) for r in rows]
y = [float(r["angle_at_600ms_deg"]) for r in rows]
count = sum(abs(v) <= 2 for v in y)

fig, ax = plt.subplots(figsize=(11, 4.8), facecolor="#0E1A2A")
fig.subplots_adjust(left=.09, bottom=.21, right=.97, top=.77)
ax.set_facecolor("#0E1A2A")
fig.text(.062, .89, "Return spring   /   Angle at 600 ms", color="white", weight="bold", size=19)
fig.text(.97, .89, f"{count} of {len(x)} inside ±2°", color="#59E3C1", weight="bold", size=16, ha="right")
fig.text(.062, .81, "MuJoCo   •   300 steps at 2 ms   •   4 OpenMP workers   •   serial replay checked", color="#B7C9E2", size=11)
ax.axhspan(-2, 2, color="#153840")
for v in (-2, 2):
    ax.axhline(v, color="#59E3C1", ls="--", lw=1)
ax.axhline(0, color="#61788D", lw=.7)
ax.plot(x, y, color="#6BB9B9", lw=2)
for start, end in zip(x, y):
    outside = abs(end) > 2
    ax.scatter(start, end, color="#FF9A72" if outside else "#59E3C1",
               marker="X" if outside else "o", s=105 if outside else 55, zorder=3)
    if outside:
        side = -1 if start > 0 else 1
        ax.annotate(f"{end:+.3f}°", (start, end), xytext=(side * 12, -side * 12),
                    textcoords="offset points", color="#FFAA85", size=11,
                    weight="bold", ha="right" if side < 0 else "left")
ax.set(xlim=(-65, 65), ylim=(-2.7, 2.7), xticks=x, yticks=range(-2, 3))
ax.tick_params(colors="#D8E4EF", length=0, pad=6)
ax.set_xlabel("Release angle (degrees)", color="#D8E4EF", labelpad=10)
ax.set_ylabel("Angle (degrees)", color="#D8E4EF", labelpad=10)
for spine in ax.spines.values():
    spine.set_visible(False)
fig.savefig(docs / "return_spring.png", dpi=135)
