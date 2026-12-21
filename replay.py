"""Regenerate the 2,688 dots of Supplementary Figure S5 (SHAP beeswarm, external test set)
from NumPy's legacy generator seeded with 888, and compare them with the dots read from the PDF.

Reads  Insights-into-Imaging-...-shap-beeswarm-figure-s5.csv (written by extract_figure_points.py).
Writes compare.csv: for every dot, the published and generated SHAP value (x) and vertical
position (y, in row units) and their difference.
Exits with status 1 unless every dot lies within TOL_PT of its generated position on both axes.

Only NumPy is needed. np.random.seed / RandomState is NumPy's legacy Mersenne Twister, whose
stream has not changed between NumPy versions.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NAME = "Insights-into-Imaging-2025-PMC12660598-10.1186--s13244-025-02132-0-shap-beeswarm-figure-s5"

# A dot's centre has no printed digits. 0.015 pt is about 1% of the 1.37-pt dot; see README.
TOL_PT = 0.015
PT_PER_SHAP = 11.2435   # x axis: ticks -6 ... 4 (axes.csv)
PT_PER_ROW = 4.6674     # y axis: one feature row (axes.csv)


def generate(seed=888, n=84, details=False):
    """The generating program of the README, returning SHAP values and jitter by plot row.

    With details=True also returns the generated feature values, the weights and the
    generation index of each plot row (used by checks.py)."""
    rs = np.random.RandomState(seed)         # = np.random.seed(888)
    sparse = {0, 2, 13, 14, 19, 23}           # features (in generation order) that get a mask
    boost = {4, 7, 16}                        # features whose SHAP values are multiplied by 3.5
    features, info = [], []
    for j in range(32):
        kind = rs.randint(0, 4)
        info.append({"kind": ["normal", "lognormal", "uniform", "two clusters"][kind], "trend": False,
                     "masked": j in sparse})
        if kind == 0:                         # normal
            p1 = rs.uniform()
            scale = rs.uniform(0.25, 1.25)
            v = rs.normal(p1, scale, n)
        elif kind == 1:                       # lognormal, rescaled to SD 0.5
            p1 = rs.uniform()
            sigma = rs.uniform(0.3, 1.0)
            v = rs.lognormal(0, sigma, n)
            v = 0.5 * (v - v.mean()) / v.std()
        elif kind == 2:                       # uniform
            p1 = rs.uniform()
            p2 = rs.uniform()
            v = rs.uniform(0, 1, n)
        else:                                 # two clusters
            v = np.where(rs.rand(n) < 0.5, rs.normal(-1.5, 0.3, n), rs.normal(0, 0.4, n))
        if rs.rand() < 0.2:                   # linear trend over the 84 patients
            v = v + np.linspace(0, rs.uniform(0.1, 0.6), n)
            info[j]["trend"] = True
        if j in sparse:                       # keep about 12% of the values, set the rest to the mean
            v = v - v.mean()
            v = np.where(rs.rand(n) < 0.12, v, 0.0)
        features.append(v)
    w = rs.normal(size=32)                    # one weight per feature
    shap = []
    for j in range(32):
        v = features[j]
        s = 0.8 * np.tanh(1.2 * w[j]) * (v - v.mean()) / v.std()
        if j in boost:
            s = s * 3.5
        shap.append(s)
    order = np.argsort([-np.mean(np.abs(s)) for s in shap])      # plot rows, most important first
    jitter = [rs.uniform(-0.3, 0.3, n) for _ in range(32)]        # vertical spread, top row first
    rows = []
    for r in range(32):
        j = order[r]
        rows.append((j, shap[j], (31 - r) + jitter[r]))
    if details:
        return rows, features, w, rs, info
    return rows


def fmt_diff(d):
    return "0" if d == 0 else f"{d:.2e}"


def main():
    pub = list(csv.DictReader(open(HERE / f"{NAME}.csv")))
    rows = generate()
    tol_x = TOL_PT / PT_PER_SHAP
    tol_y = TOL_PT / PT_PER_ROW
    out, n_ok, worst_x, worst_y = [], 0, 0.0, 0.0
    for p in pub:
        r, i = int(p["plot_row"]) - 1, int(p["patient"]) - 1
        j, shap, ypos = rows[r]
        xg, yg = float(shap[i]), float(ypos[i])
        dx, dy = float(p["shap_value"]) - xg, float(p["y_value"]) - yg
        worst_x, worst_y = max(worst_x, abs(dx)), max(worst_y, abs(dy))
        if abs(dx) <= tol_x and abs(dy) <= tol_y:
            n_ok += 1
        out.append({"plot_row": r + 1, "feature": p["feature"], "patient": i + 1, "generation_index": int(j),
                    "x_published": p["shap_value"], "x_generated": repr(xg), "x_diff": fmt_diff(dx),
                    "y_published": p["y_value"], "y_generated": repr(yg), "y_diff": fmt_diff(dy)})
    with open(HERE / "compare.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    n = len(pub)
    print(f"Supplementary Figure S5, left panel: {n} dots in 32 feature rows of 84 patients")
    print(f"largest |published - generated|: SHAP value {worst_x:.5f} ({worst_x * PT_PER_SHAP:.4f} pt), "
          f"vertical position {worst_y:.5f} rows ({worst_y * PT_PER_ROW:.4f} pt)")
    print(f"tolerance {TOL_PT} pt on each axis = {tol_x:.5f} SHAP units, {tol_y:.5f} rows")
    print("wrote compare.csv")
    print(f"{n_ok} of {n} dots (SHAP value and vertical position) reproduced by "
          f"NumPy np.random.seed(888) within {TOL_PT} pt")
    sys.exit(0 if n_ok == n == 2688 else 1)


if __name__ == "__main__":
    main()
