"""Overlay the generated values on Supplementary Figure S5 of the supplementary PDF.

Top: the figure as published. Bottom: the same figure with
  - every dot that replay.py reproduces circled in red,
  - the generated position (SHAP value, vertical position) of each dot as a black cross,
  - dots that are not reproduced circled in grey (there are none in Figure S5),
  - on the right, one label per row: the feature's place in the generating program, its kind,
    and the uniform draws of its vertical spread.

Writes overlays/figure_S5_overlay.png. Needs PyMuPDF, NumPy and matplotlib.
Run replay.py first: it writes compare.csv.
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from replay import NAME, PT_PER_ROW, PT_PER_SHAP, TOL_PT, generate  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "13244_2025_2132_MOESM1_ESM.pdf"
OUT = HERE / "overlays"
ZOOM = 6                                   # pixels per pt
CLIP = fitz.Rect(88, 70, 508, 262)         # Figure S5 on page 11, with its axes, colour bar and bar plot
LABEL_X = 512                              # left edge of the row labels (pt)


def main():
    OUT.mkdir(exist_ok=True)
    pts = list(csv.DictReader(open(HERE / f"{NAME}.csv")))
    cmp = {(r["plot_row"], r["patient"]): r for r in csv.DictReader(open(HERE / "compare.csv"))}
    tol_x, tol_y = TOL_PT / PT_PER_SHAP, TOL_PT / PT_PER_ROW
    rep, other, gen, worst = [], [], [], 0.0
    for p in pts:
        c = cmp[(p["plot_row"], p["patient"])]
        x, y = float(p["x_pt"]), float(p["y_pt"])
        dx = float(c["x_generated"]) - float(c["x_published"])
        dy = float(c["y_generated"]) - float(c["y_published"])
        if abs(dx) <= tol_x and abs(dy) <= tol_y:
            rep.append((x, y))
            gen.append((x + dx * PT_PER_SHAP, y - dy * PT_PER_ROW))   # y grows upwards, PDF y downwards
            worst = max(worst, abs(dx) * PT_PER_SHAP, abs(dy) * PT_PER_ROW)
        else:
            other.append((x, y))

    rows, _, _, _, info = generate(details=True)
    page = fitz.open(PDF)[10]
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=CLIP)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]
    ext = [CLIP.x0, CLIP.x1, CLIP.y1, CLIP.y0]
    x_right = 600

    fig, axes = plt.subplots(2, 1, figsize=(16, 12.2), dpi=190)
    for ax in axes:
        ax.imshow(img, extent=ext, interpolation="lanczos")
        ax.set_xlim(CLIP.x0, x_right)
        ax.set_ylim(CLIP.y1, CLIP.y0)
        ax.axis("off")
    axes[0].set_title("Supplementary Figure S5 as published", fontsize=12)
    axes[1].set_title(f"Figure S5: {len(rep)} of {len(pts)} dots reproduced by NumPy np.random.seed(888)",
                      fontsize=12)
    ax = axes[1]
    if other:
        ax.scatter(*zip(*other), s=9, facecolors="none", edgecolors="0.5", linewidths=0.4)
    ax.scatter(*zip(*rep), s=9, facecolors="none", edgecolors="#d62728", linewidths=0.35)
    ax.scatter(*zip(*gen), s=4, marker="+", color="black", linewidths=0.3)

    # one label per row, right of the bar plot
    ys = {}
    for p in pts:
        ys.setdefault(int(p["plot_row"]), []).append(float(p["y_pt"]))
    for r in range(32):
        j = rows[r][0]
        i = info[j]
        extra = (" + trend" if i["trend"] else "") + (", masked" if i["masked"] else "")
        first = 5448 + 84 * r
        ax.text(LABEL_X, np.mean(ys[r + 1]), f"feature {j + 1} of 32: {i['kind']}{extra}; "
                f"spread: u {first}-{first + 83}", fontsize=5.2, va="center", ha="left", color="#d62728")
    handles = [
        Line2D([], [], ls="", marker="o", mfc="none", mec="#d62728", label="published dot, reproduced"),
        Line2D([], [], ls="", marker="+", color="black", label="generated SHAP value and vertical position"),
        Line2D([], [], ls="", marker="o", mfc="none", mec="0.5", label="published dot, not reproduced (none)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=10, frameon=False)
    fig.text(0.5, 0.03, f"max |published - generated| in this figure: {worst:.4f} pt "
             f"(tolerance {TOL_PT} pt; the dots are 1.37 pt wide)", ha="center", fontsize=9, color="0.3")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.965, bottom=0.055, hspace=0.07)
    out = OUT / "figure_S5_overlay.png"
    fig.savefig(out)
    plt.close(fig)
    from PIL import Image                   # 256-colour palette keeps the file under 1 MB
    Image.open(out).convert("RGB").quantize(256, dither=Image.Dither.NONE).save(out, optimize=True)
    print("wrote", out.relative_to(HERE), f"({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
