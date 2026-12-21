"""Consistency checks on Supplementary Figures S5 and S4 (numbered as in the README).

Reads the CSV files written by extract_figure_points.py and uses replay.generate() for the
comparisons with the generated values. Needs only NumPy.
"""
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from replay import NAME, PT_PER_ROW, PT_PER_SHAP, TOL_PT, generate

HERE = Path(__file__).resolve().parent


def load(name):
    return list(csv.DictReader(open(HERE / name)))


def by_row(points, n):
    rows = {}
    for p in points:
        rows.setdefault(int(p["plot_row"]), []).append(p)
    assert all(len(v) == n for v in rows.values()) and len(rows) == 32
    return [rows[r] for r in range(1, 33)]


def main():
    s5 = by_row(load(f"{NAME}.csv"), 84)
    x = [np.array([float(p["shap_value"]) for p in row]) for row in s5]
    red = [np.array([float(p["colour_r"]) for p in row]) for row in s5]
    rows, features, w, rs, info = generate(details=True)

    # 1. axis calibration
    ax = load("axes.csv")
    res = [abs(float(a["label_from_fit"]) - float(a["label"])) for a in ax if a["label_from_fit"]]
    print(f"1. Axis calibration: {sum(1 for a in ax if a['label_from_fit'])} labelled x ticks (beeswarm and bar plot); "
          f"largest tick residual {max(res):.5f} axis units.")

    # 2. every row is centred
    means = [v.mean() for v in x]
    print(f"2. Every one of the 32 rows of Figure S5 averages to zero: row means of the published SHAP values "
          f"lie between {min(means):.5f} and {max(means):.5f}.")

    # 3. colour = the generated feature value, min-max scaled
    worst, signs = 0.0, 0
    for r, (j, shap, _) in enumerate(rows):
        v = features[j]
        scaled = (v - v.min()) / (v.max() - v.min())
        worst = max(worst, np.abs(red[r] - scaled).max())
        c = np.corrcoef(red[r], x[r])[0, 1]
        signs += np.sign(c) == np.sign(w[j])
    print(f"3. Dot colour: in every row the red channel of the fill colour (colour map 'cool', red = high) equals the "
          f"generated feature value scaled to 0-1, to within {worst:.4f} (one step of an 8-bit colour is 0.0039). "
          f"The colour rises with the SHAP value where the weight is positive and falls where it is negative "
          f"({signs} of 32 rows).")

    # 4. bars of the right panel
    bars = load("figure_S5_bars.csv")
    db = [abs(float(b["mean_abs_shap"]) - np.mean(np.abs(x[int(b["plot_row"]) - 1]))) for b in bars]
    dg = [abs(float(b["mean_abs_shap"]) - np.mean(np.abs(rows[int(b["plot_row"]) - 1][1]))) for b in bars]
    print(f"4. Bar plot (right panel): {len(bars)} bars; each equals mean(|SHAP value|) of its row of dots to within "
          f"{max(db):.5f} (published dots) and {max(dg):.5f} (generated values).")

    # 5. row order
    m = [np.mean(np.abs(v)) for v in x]
    print(f"5. Row order: the rows are sorted by mean(|SHAP value|), largest first: "
          f"{all(m[i] >= m[i + 1] for i in range(31))}.")

    # 6. stream accounting
    u = np.random.RandomState(888).random_sample(5449)[5448]
    first_jitter = (rows[0][2][0] - 31 + 0.3) / 0.6
    after = np.random.RandomState(888).random_sample(8137)[8136]
    print(f"6. One stream, in order: the vertical spread of the top row starts at uniform draw 5448 of "
          f"np.random.seed(888) (u = {u:.10f}; the program's first jitter value gives u = {first_jitter:.10f}), "
          f"so the 32 features and the 32 weights use the first 10,896 32-bit words. After the last row's jitter "
          f"the program's next uniform draw is draw 8136 ({rs.random_sample() == after}): 16,272 words in all.")

    # 7. structure of the 32 generated features
    c = Counter(i["kind"] for i in info)
    sparse = [r + 1 for r, (j, _, _) in enumerate(rows) if info[j]["masked"]]
    trend = [r + 1 for r, (j, _, _) in enumerate(rows) if info[j]["trend"]]
    zeros = [int(np.sum(np.isclose(rows[r - 1][1], np.median(rows[r - 1][1])))) for r in sparse]
    print(f"7. The 32 features: {c['normal']} normal, {c['lognormal']} lognormal, {c['uniform']} uniform, "
          f"{c['two clusters']} two-cluster; plot rows {trend} carry a linear trend over the patients. Plot rows "
          f"{sparse} are the six masked features: {min(zeros)}-{max(zeros)} of their 84 values sit at one common value.")

    # 8. controls: other seeds
    tol_x, tol_y = TOL_PT / PT_PER_SHAP, TOL_PT / PT_PER_ROW
    masked = {r for r, (j, _, _) in enumerate(rows) if j in {0, 2, 13, 14, 19, 23}}
    wide = [r for r in range(32) if np.ptp(x[r]) > 0.1 and r not in masked]   # unmasked rows spanning > 0.1
    best, best_wide = 0, 0
    for seed in range(0, 1000):
        if seed == 888:
            continue
        g = generate(seed)
        hits = [int(np.sum(np.abs(x[r] - g[r][1]) <= tol_x)) for r in range(32)]
        best = max(best, sum(hits))
        best_wide = max(best_wide, sum(hits[r] for r in wide))
    print(f"8. Control: the same program with any other seed from 0 to 999 puts at most {best} of the 2,688 published "
          f"SHAP values within {tol_x:.5f} of its output (seed 888: 2,688). These are mostly the shared value of the six "
          f"masked rows and the bottom rows, whose values lie in a narrow band around zero; in the {len(wide)} unmasked "
          f"rows that span more than 0.1 SHAP units ({len(wide) * 84} dots) the most is {best_wide}.")

    # 9. n per row against the paper
    print("9. Each row has 84 dots; the Methods give the external test set as 84 cases "
          "(\"a total of 84 cases of PTMC from two centers were collected as the external test set\").")

    # 10. Figure S4
    s4 = by_row(load("figure_S4_points.csv"), 177)
    x4 = [np.array([float(p["shap_value"]) for p in row]) for row in s4]
    r4 = [np.array([float(p["colour_r"]) for p in row]) for row in s4]
    cmin = min(abs(np.corrcoef(a, b)[0, 1]) for a, b in zip(x4, r4))
    mm = [v.mean() for v in x4]
    bestS4 = min(np.abs(x4[0] - generate(seed, n=177)[0][1]).max() for seed in range(0, 1000))
    print(f"10. Figure S4 (internal test set): 32 rows of 177 dots. Row means of the SHAP values lie between "
          f"{min(mm):.4f} and {max(mm):.4f}; in every row |correlation| between colour and SHAP value is at least "
          f"{cmin:.6f}. The same program with 177 patients and seeds 0-999 does not reproduce the top row "
          f"(smallest largest-difference {bestS4:.3f} SHAP units). See screen/ for the rngdetect screen of its dots.")


if __name__ == "__main__":
    main()
