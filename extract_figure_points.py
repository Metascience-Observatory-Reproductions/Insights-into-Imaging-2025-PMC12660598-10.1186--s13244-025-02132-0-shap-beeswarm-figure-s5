"""Read the plotted points of Supplementary Figure S5 from the supplementary PDF.

Input:  sources/13244_2025_2132_MOESM1_ESM.pdf (Electronic Supplementary Material 1 of the
        article; Figure S5 is on page 11).
Output:
  - Insights-into-Imaging-...-shap-beeswarm-figure-s5.csv: one line per dot of the beeswarm
    (left panel): plot row (1 = top), feature label, patient (1-84, the order in which the
    dots of the row are drawn in the PDF), centre in PDF points, SHAP value read off the x
    axis, vertical position read off the y axis (row units), and fill colour.
  - figure_S5_bars.csv: the bar lengths of the right panel, mean(|SHAP value|).
  - axes.csv: the tick marks used for the calibration.
  - figure_S4_points.csv: the same for Supplementary Figure S4 (internal test set, page 10,
    32 rows of 177 dots; x ticks -5 ... 15). Not reproduced; used by checks.py.

Every dot is a filled circle drawn as 8 cubic Bezier segments; its centre is the mean of the
8 segment start points. The tick labels are drawn as glyph outlines, not text, so their values
are written below (read off the rendered page): x ticks -6, -4, -2, 0, 2, 4 of the beeswarm,
0.0-1.4 of the bar plot, and one y tick per feature row.
"""
import csv
from pathlib import Path

import fitz
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "13244_2025_2132_MOESM1_ESM.pdf"
PAGE = 11
NAME = "Insights-into-Imaging-2025-PMC12660598-10.1186--s13244-025-02132-0-shap-beeswarm-figure-s5"

# Feature labels of the beeswarm rows, top to bottom (as printed on the y axis).
FEATURES = [
    "original_firstorder_Variance",
    "LBP2D_glszm_SmallAreaHighGrayLevelEmphasis",
    "LoG_glcm_DifferenceEntropy",
    "original_gldm_SmallDependenceLowGrayLevelEmphasis",
    "LBP2D_glszm_ZoneVariance",
    "gradient_glszm_ZonePercentage",
    "original_glszm_SizeZoneNonUniformityNormalized",
    "gradient_gldm_DependenceNonUniformity",
    "LoG_glcm_Imc2",
    "wavelet-H_firstorder_RobustMeanAbsoluteDeviation",
    "LoG_gldm_LargeDependenceEmphasis",
    "wavelet-L_glszm_ZoneVariance",
    "wavelet-L_glszm_SizeZoneNonUniformity",
    "LoG_glrlm_LongRunEmphasis",
    "gradient_glszm_LargeAreaHighGrayLevelEmphasis",
    "LBP2D_glrlm_RunPercentage",
    "wavelet-H_firstorder_RootMeanSquared",
    "LBP2D_glrlm_ShortRunHighGrayLevelEmphasis",
    "LBP2D_gldm_LargeDependenceHighGrayLevelEmphasis",
    "wavelet-H_ngtdm_Contrast",
    "wavelet-L_firstorder_Skewness",
    "wavelet-L_glszm_SmallAreaEmphasis",
    "gradient_glrlm_ShortRunEmphasis",
    "wavelet-L_glrlm_RunPercentage",
    "wavelet-L_firstorder_Entropy",
    "wavelet-H_glcm_SumEntropy",
    "LBP2D_gldm_DependenceVariance",
    "original_glcm_ClusterTendency",
    "LoG_glrlm_ShortRunLowGrayLevelEmphasis",
    "LBP2D_glcm_SumEntropy",
    "gradient_glszm_ZoneEntropy",
    "original_firstorder_RobustMeanAbsoluteDeviation",
]
# Figure S4 (internal test set), rows top to bottom.
FEATURES_S4 = [
    "LoG_glcm_Imc2", "wavelet-L_firstorder_Entropy", "LBP2D_glszm_SmallAreaHighGrayLevelEmphasis",
    "original_firstorder_RobustMeanAbsoluteDeviation", "LoG_gldm_LargeDependenceEmphasis",
    "wavelet-L_firstorder_Skewness", "LBP2D_glrlm_ShortRunHighGrayLevelEmphasis", "LBP2D_glrlm_RunPercentage",
    "original_gldm_SmallDependenceLowGrayLevelEmphasis", "gradient_gldm_DependenceNonUniformity",
    "gradient_glszm_ZonePercentage", "LBP2D_gldm_LargeDependenceHighGrayLevelEmphasis",
    "wavelet-H_glcm_SumEntropy", "wavelet-H_firstorder_RootMeanSquared", "wavelet-L_glszm_SmallAreaEmphasis",
    "original_glcm_ClusterTendency", "LBP2D_glcm_SumEntropy", "gradient_glrlm_ShortRunEmphasis",
    "gradient_glszm_LargeAreaHighGrayLevelEmphasis", "wavelet-H_ngtdm_Contrast", "original_firstorder_Variance",
    "LBP2D_glszm_ZoneVariance", "gradient_glszm_ZoneEntropy", "wavelet-L_glrlm_RunPercentage",
    "LoG_glcm_DifferenceEntropy", "original_glszm_SizeZoneNonUniformityNormalized",
    "LoG_glrlm_ShortRunLowGrayLevelEmphasis", "wavelet-H_firstorder_RobustMeanAbsoluteDeviation",
    "wavelet-L_glszm_SizeZoneNonUniformity", "LBP2D_gldm_DependenceVariance", "wavelet-L_glszm_ZoneVariance",
    "LoG_glrlm_LongRunEmphasis",
]
X_TICK_LABELS_S4 = [-5, 0, 5, 10, 15]
X_TICK_LABELS = [-6, -4, -2, 0, 2, 4]                     # beeswarm x axis
BAR_TICK_LABELS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4]  # bar plot x axis
N_PER_ROW = 84


def ticks(page, n_x=6):
    """Short tick lines: vertical ones below the x axes, horizontal ones left of the y axis."""
    vert, horiz = [], []
    for d in page.get_drawings():
        if d["type"] != "s" or len(d["items"]) != 1 or d["items"][0][0] != "l":
            continue
        a, b = d["items"][0][1], d["items"][0][2]
        if abs(a.x - b.x) < 1e-3 and 1 < abs(a.y - b.y) < 2:
            vert.append(a.x)
        if abs(a.y - b.y) < 1e-3 and 1 < abs(a.x - b.x) < 2 and a.x < 200:
            horiz.append(a.y)
    vert, horiz = sorted(vert), sorted(horiz)
    assert len(vert) == n_x + 8 and len(horiz) == 32, (len(vert), len(horiz))
    return vert[:n_x], vert[n_x:], horiz


def dots_of(page):
    dots = []
    for d in page.get_drawings():
        it = d["items"]
        if d["type"] == "f" and len(it) == 8 and all(i[0] == "c" for i in it) and 1.2 < d["rect"].width < 1.5:
            pts = np.array([[i[1].x, i[1].y] for i in it])
            dots.append((d["seqno"], pts[:, 0].mean(), pts[:, 1].mean(), d["fill"]))
    dots.sort()
    return dots


def figure_s4(doc):
    page = doc[9]
    xt, _, yt = ticks(page, 5)
    xa, xb = np.polyfit(xt, X_TICK_LABELS_S4, 1)
    step = float(np.mean(np.diff(yt)))
    dots = dots_of(page)
    n = len(dots) // 32
    assert n * 32 == len(dots) == 5664
    with open(HERE / "figure_S4_points.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["plot_row", "feature", "patient", "x_pt", "y_pt", "shap_value", "y_value", "colour_r"])
        for k, (seq, x, y, fill) in enumerate(dots):
            r = k // n
            assert abs(y - yt[r]) < 0.35 * step
            w.writerow([r + 1, FEATURES_S4[r], k % n + 1, f"{x:.4f}", f"{y:.4f}", f"{xa * x + xb:.5f}",
                        f"{(31 - r) - (y - yt[r]) / step:.5f}", f"{fill[0]:.4f}"])
    return len(dots)


def main():
    doc = fitz.open(PDF)
    page = doc[PAGE - 1]
    xt, bt, yt = ticks(page)
    # Linear maps from PDF points to axis units, fitted to the labelled ticks.
    xa, xb = np.polyfit(xt, X_TICK_LABELS, 1)
    ba, bb = np.polyfit(bt, BAR_TICK_LABELS, 1)
    row_step = float(np.mean(np.diff(yt)))                 # pt per row unit

    dots = dots_of(page)
    assert len(dots) == 32 * N_PER_ROW, len(dots)

    rows = []
    for k, (seq, x, y, fill) in enumerate(dots):
        r = k // N_PER_ROW                                   # dots are drawn row by row, top row first
        assert abs(y - yt[r]) < 0.35 * row_step, (k, y, yt[r])
        rows.append({
            "plot_row": r + 1,
            "feature": FEATURES[r],
            "patient": k % N_PER_ROW + 1,
            "x_pt": f"{x:.4f}",
            "y_pt": f"{y:.4f}",
            "shap_value": f"{xa * x + xb:.5f}",
            # y axis: row r sits at 31 - r (top row highest); y grows upwards, PDF y downwards
            "y_value": f"{(31 - r) - (y - yt[r]) / row_step:.5f}",
            "colour_r": f"{fill[0]:.4f}", "colour_g": f"{fill[1]:.4f}", "colour_b": f"{fill[2]:.4f}",
        })
    with open(HERE / f"{NAME}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    bars = []
    for d in page.get_drawings():
        r = d["rect"]
        if d["type"] == "fs" and abs(r.x0 - bt[0]) < 0.05 and 3 < r.height < 4.5:
            bars.append((r.y0 + r.height / 2, r.x1))
    bars.sort()
    with open(HERE / "figure_S5_bars.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["plot_row", "feature", "bar_end_pt", "mean_abs_shap"])
        for yc, x1 in bars:
            r = int(np.argmin(np.abs(np.array(yt) - yc)))
            w.writerow([r + 1, FEATURES[r], f"{x1:.4f}", f"{ba * x1 + bb:.5f}"])

    with open(HERE / "axes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["axis", "label", "tick_pt", "label_from_fit"])
        for t, lab in zip(xt, X_TICK_LABELS):
            w.writerow(["beeswarm x", lab, f"{t:.4f}", f"{xa * t + xb:.5f}"])
        for t, lab in zip(bt, BAR_TICK_LABELS):
            w.writerow(["bar x", lab, f"{t:.4f}", f"{ba * t + bb:.5f}"])
        for r, t in enumerate(yt):
            w.writerow(["beeswarm y", 31 - r, f"{t:.4f}", ""])
    print(f"{len(rows)} dots in 32 rows of {N_PER_ROW}, {len(bars)} bars; "
          f"x axis {1 / xa:.4f} pt per SHAP unit, y axis {row_step:.4f} pt per row")
    print(f"Figure S4: {figure_s4(doc)} dots in 32 rows")


if __name__ == "__main__":
    main()
