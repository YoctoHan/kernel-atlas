#!/usr/bin/env python3
"""用首卷 tools/plot.py 重画五张图，小矩阵图的长标签按两行显示。"""
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(sys.argv[1]) if len(sys.argv) > 1 else here.parents[1] / "tools"))
import plot

save_svg = plot.save

def save(fig, out, name):
    if name == "small_and_splitk.svg":
        ax = fig.axes[0]
        labels = [t.get_text().replace("x", "×").rsplit("×", 1) for t in ax.get_xticklabels()]
        ax.set_xticks(ax.get_xticks(), ["\n×".join(parts) for parts in labels])
    save_svg(fig, out, name)
    svg = out / name
    svg.write_text("".join(line.rstrip() + "\n" for line in svg.read_text(encoding="utf-8").splitlines()), encoding="utf-8")

plot.save = save
sys.argv = ["plot.py", "--samples", str(here/"main/samples.csv"), "--small", str(here/"extra/samples_small.csv"),
            "--tuning", str(here/"tuning/tuning.csv"), "--out", str(here/"figures")]
plot.main()
