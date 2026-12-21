# Reproducing data in "Early prediction of thyroid capsule invasion in papillary microcarcinoma using ultrasound-based deep learning models: a retrospective multicenter study" with a random number generator

**Summary**

- All 2,688 dots of Supplementary Figure S5 (the SHAP beeswarm plot of the external test set: 32 radiomics features × 84 patients) sit, on both axes, within 0.011 pt of the output of one short NumPy program that starts with `np.random.seed(888)`. Their horizontal positions are the plotted SHAP values; the vertical positions are the spread within each feature row.
- The program draws 32 artificial feature columns (normal, lognormal, uniform or two-cluster values, some with a linear trend, six with about 88% of values set to the column mean), then 32 weights, turns each column into "SHAP values" as `0.8·tanh(1.2·weight)` × the standardised column, sorts the rows by mean |SHAP value| and adds a uniform vertical jitter. It reads the generator's stream from its first word to its last without gaps.
- The caption presents the figure as "the distribution of SHAP values for each feature across all samples in the external test set, where each point represents an individual patient"; the supplement interprets it ("original_firstorder_Variance serves as the primary driving feature"). The paper does not say the values were simulated.
- The dot colours (feature values) and the bar plot next to the beeswarm (mean |SHAP value|) also equal the generated values. With any other seed from 0 to 999 the same program reproduces at most 18 of the 2,016 dots in the informative rows.
- Supplementary Figure S4 (internal test set, 177 patients) is **not** reproduced.

## Paper

Sui L, Feng B, Chen X, Jin Z, Zhu X, Jiang T, Yan Y, Zhou Y, Chen C, Yao J, Lai M, Lv L, Wang Y, Wang L, Li C, Feng L, Yue W, Yu D, Shi K, Wang VY, Zhang Y, Xu D. "Early prediction of thyroid capsule invasion in papillary microcarcinoma using ultrasound-based deep learning models: a retrospective multicenter study". *Insights into Imaging* 2025; 16: 265.
DOI: [10.1186/s13244-025-02132-0](https://doi.org/10.1186/s13244-025-02132-0) · Europe PMC: [PMC12660598](https://europepmc.org/article/PMC/PMC12660598)

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## How to reproduce

1. **Find the published values.** Open the article ([doi.org/10.1186/s13244-025-02132-0](https://doi.org/10.1186/s13244-025-02132-0)), go to "Supplementary Information" and download Electronic supplementary material 1, `13244_2025_2132_MOESM1_ESM.pdf` (also on [Europe PMC](https://europepmc.org/article/PMC/PMC12660598) under Supplementary material). Supplementary Figure S5 is on page 11; the values are the positions of the 2,688 dots of its left panel ("SHAP summary"), 84 per feature row. The x axis is "SHAP value (log-odds)", ticks −6 to 4. `Insights-into-Imaging-2025-PMC12660598-10.1186--s13244-025-02132-0-shap-beeswarm-figure-s5.csv` in this repository lists every dot (row, feature label, patient in drawing order, PDF coordinates, SHAP value and vertical position read off the axes), as written by `extract_figure_points.py` from the PDF's vector graphics.
2. **Get the code.**
   ```
   git clone https://github.com/Metascience-Observatory-Reproductions/Insights-into-Imaging-2025-PMC12660598-10.1186--s13244-025-02132-0-shap-beeswarm-figure-s5.git
   cd Insights-into-Imaging-2025-PMC12660598-10.1186--s13244-025-02132-0-shap-beeswarm-figure-s5
   ```
3. **Install.** Python 3, then
   ```
   pip install -r requirements.txt
   ```
   The replay needs only NumPy. It uses NumPy's legacy `RandomState` (what `np.random.seed` seeds), whose stream has not changed between NumPy versions.
4. **Run the replay.**
   ```
   python replay.py
   ```
   It prints:
   ```
   Supplementary Figure S5, left panel: 2688 dots in 32 feature rows of 84 patients
   largest |published - generated|: SHAP value 0.00094 (0.0106 pt), vertical position 0.00037 rows (0.0017 pt)
   tolerance 0.015 pt on each axis = 0.00133 SHAP units, 0.00321 rows
   wrote compare.csv
   2688 of 2688 dots (SHAP value and vertical position) reproduced by NumPy np.random.seed(888) within 0.015 pt
   ```
   Success is the last line `2688 of 2688 ...` and exit status 0. It writes `compare.csv` with the published value, the generated value and their difference for both coordinates of every dot.
5. **Check it by hand, without this repository's code.** In a plain Python session:
   ```python
   import numpy as np
   rs = np.random.RandomState(888); rs.random_sample(958)        # the first 4 features use 1,916 words
   kind = rs.randint(0, 4); rs.uniform(); scale = rs.uniform(0.25, 1.25)
   v = rs.normal(0, scale, 84)                                    # feature 5 of 32: normal (kind 0)
   rw = np.random.RandomState(888); rw.random_sample(5408)       # the 32 weights follow the 32 features
   w5 = rw.normal(size=32)[4]
   print(kind, np.round(3.5 * 0.8 * np.tanh(1.2 * w5) * (v - v.mean()) / v.std(), 4)[:4])
   print(np.round(31 - 0.3 + 0.6 * np.random.RandomState(888).random_sample(5532)[5448:], 4)[:4])
   ```
   prints
   ```
   0 [-0.6639  1.4112 -0.1268  1.4041]
   [31.1222 31.2183 30.8507 30.823 ]
   ```
   The first four values are the SHAP values of the first four dots of row 2, `LBP2D_glszm_SmallAreaHighGrayLevelEmphasis`, read off the figure as −0.66395, 1.41084, −0.12695 and 1.40366. The second four are the vertical positions of the first four dots of row 1, `original_firstorder_Variance`, read off the figure as 31.12229, 31.21850, 30.85093 and 30.82318 (row 1 is centred on 31).

## Dataset

The study builds deep-learning models for thyroid capsule invasion from ultrasound images, using 32 peri-tumoral radiomics features (Table S1). The article (Results) says: "to elucidate the contributions of the 32 peritumoral radiomics features to the SVM model for TCI classification in both internal and external test sets, SHAP (SHapley Additive exPlanations) analysis was performed, with results visualized in Fig. S4 (internal test set) and Fig. S5 (external test set)." The external test set is "a total of 84 cases of PTMC from two centers" (Methods, Performance evaluation).

Caption of Supplementary Figure S5: "SHAP-based feature importance visualization. (Left) Beeswarm plot showing the distribution of SHAP values for each feature across all samples in the external test set, where each point represents an individual patient, the horizontal position reflects the SHAP value, and the color indicates the original feature value (red = high, blue = low). Features are ordered by their overall importance. (Right) Bar plot of the mean absolute SHAP values across all samples in the external test set, representing the average contribution of each feature to the model predictions."

The supplement's text interprets it: "In the external test set (Figure S5), original_firstorder_Variance serves as the primary driving feature. The beeswarm plot (Left) reveals that high values of this feature (red points) correspond to negative SHAP values, decreasing the probability of TCI prediction".

The only randomness the article describes is the split of the internal data ("the lesions were randomly divided into a training set") and image augmentation. Data availability: "The datasets used and/or analyzed during the current study are available from the corresponding author upon reasonable request." No code is linked.

## Finding

```python
import numpy as np

np.random.seed(888)
n = 84                               # patients in the external test set
sparse = {0, 2, 13, 14, 19, 23}      # features that get a mask (counting from 0 in drawing order)
boost = {4, 7, 16}                   # features whose SHAP values are multiplied by 3.5

# 32 feature columns, one after the other
features = []
for j in range(32):
    kind = np.random.randint(0, 4)
    if kind == 0:                                    # normal
        p1 = np.random.uniform()
        scale = np.random.uniform(0.25, 1.25)
        v = np.random.normal(p1, scale, n)
    elif kind == 1:                                  # lognormal, rescaled to SD 0.5
        p1 = np.random.uniform()
        sigma = np.random.uniform(0.3, 1.0)
        v = np.random.lognormal(0, sigma, n)
        v = 0.5 * (v - v.mean()) / v.std()
    elif kind == 2:                                  # uniform
        p1 = np.random.uniform()
        p2 = np.random.uniform()
        v = np.random.uniform(0, 1, n)
    else:                                            # two clusters
        v = np.where(np.random.rand(n) < 0.5,
                     np.random.normal(-1.5, 0.3, n),
                     np.random.normal(0, 0.4, n))
    if np.random.rand() < 0.2:                       # linear trend over the patients
        v = v + np.linspace(0, np.random.uniform(0.1, 0.6), n)
    if j in sparse:                                  # keep about 12%, set the rest to the mean
        v = v - v.mean()
        v = np.where(np.random.rand(n) < 0.12, v, 0.0)
    features.append(v)

# one weight per feature
w = np.random.normal(size=32)

# "SHAP values": the standardised column times a bounded function of its weight
shap = []
for j in range(32):
    v = features[j]
    s = 0.8 * np.tanh(1.2 * w[j]) * (v - v.mean()) / v.std()
    if j in boost:
        s = s * 3.5
    shap.append(s)

# plot rows: most important first; row r is drawn at height 31 - r with a uniform jitter
order = np.argsort([-np.mean(np.abs(s)) for s in shap])
x_plotted = []
y_plotted = []
for r in range(32):
    x_plotted.append(shap[order[r]])
    y_plotted.append((31 - r) + np.random.uniform(-0.3, 0.3, n))
# x_plotted[r][i], y_plotted[r][i]: patient i of row r; the colour of the dot is features[order[r]][i]
```

- **What it reproduces.** Every dot: the x position (SHAP value) and the y position, in the PDF's drawing order (row by row from the top, patient 1 to 84 within a row). The colour of each dot is the generated feature value scaled to 0–1 (to one 8-bit colour step), and the bars of the right panel are the rows' mean |SHAP value| (`checks.py`, items 3 and 4).
- **Kinds.** The 32 columns are 9 normal, 9 lognormal, 6 uniform and 8 two-cluster columns; 8 carry a trend and 6 are masked (item 7). Which kind a column is follows from `randint(0, 4)`; no kind is assigned by name.
- **What is not determined.** `p1`, `p2` and `scale` (except where a trend is added) cancel out when each column is standardised, so the plot fixes only where in the stream they are drawn, not how they were used. The sets `sparse` and `boost` and the constants are read off the figure: for example, the spread of every row equals `0.8·tanh(1.2·|w|)` to 0.04% (×3.5 for three rows), and the mask threshold lies between 0.1192 and 0.1205 for all six masked rows. Another program that makes the same draws in the same order and the same arithmetic would reproduce the figure equally well.
- **Unrounded.** The dots sit at the unrounded generated values; the axis has no printed digits.
- **Stream.** One stream, read in order with no gap: the features and weights use the first 10,896 32-bit words, and the jitter the next 5,376 (item 6). In the screen's terms, the jitter is uniform draws 5,448–8,135 of `numpy_legacy:uniform` and each SHAP row is a block of normal, uniform or lognormal draws (Technical notes).
- The paper does not say that the figure, or any SHAP value, was simulated.

**Tolerance.** A dot's centre has no printed digits. `extract_figure_points.py` takes the centre of each dot (a circle drawn as 8 Bézier segments) and converts it with the figure's own ticks (largest tick residual 0.00052 axis units, item 1). `replay.py` accepts a dot when both coordinates are within 0.015 pt, about 1% of the 1.37-pt dot. The largest differences are 0.0106 pt (x) and 0.0017 pt (y); the 48 x differences above 0.005 pt all belong to dots right of SHAP value 1.23, where the PDF draws some dot outlines with slightly different widths (1.352–1.372 pt; most dots are 1.368–1.370 pt), so their centres are less exact.

See "How to reproduce" for running and checking it.

## Published vs generated values

First, second and last dot of five rows (`compare.csv` has all 2,688). Row 16 is masked: most of its dots share one value.

<table>
<tr><th rowspan="2">row</th><th rowspan="2">feature (y-axis label)</th><th rowspan="2">patient</th><th colspan="3">SHAP value (x)</th><th colspan="3">vertical position (y, rows)</th></tr>
<tr><th>published</th><th>generated</th><th>diff</th><th>published</th><th>generated</th><th>diff</th></tr>
<tr><td>1</td><td>original_firstorder_Variance</td><td>1</td><td>-1.15132</td><td>-1.15128</td><td>-4.10e-05</td><td>31.12229</td><td>31.12225</td><td>4.03e-05</td></tr>
<tr><td>1</td><td>original_firstorder_Variance</td><td>2</td><td>-5.15710</td><td>-5.15715</td><td>5.16e-05</td><td>31.21850</td><td>31.21826</td><td>2.40e-04</td></tr>
<tr><td>1</td><td>original_firstorder_Variance</td><td>84</td><td>1.56517</td><td>1.56525</td><td>-7.53e-05</td><td>30.79392</td><td>30.79363</td><td>2.90e-04</td></tr>
<tr><td>2</td><td>LBP2D_glszm_SmallAreaHighGrayLevelEmphasis</td><td>1</td><td>-0.66395</td><td>-0.66393</td><td>-1.54e-05</td><td>30.08935</td><td>30.08916</td><td>1.89e-04</td></tr>
<tr><td>2</td><td>LBP2D_glszm_SmallAreaHighGrayLevelEmphasis</td><td>2</td><td>1.41084</td><td>1.41121</td><td>-3.67e-04</td><td>29.99908</td><td>29.99904</td><td>3.86e-05</td></tr>
<tr><td>2</td><td>LBP2D_glszm_SmallAreaHighGrayLevelEmphasis</td><td>84</td><td>-1.64056</td><td>-1.64054</td><td>-1.64e-05</td><td>29.82027</td><td>29.82020</td><td>7.30e-05</td></tr>
<tr><td>16</td><td>LBP2D_glrlm_RunPercentage</td><td>1</td><td>-0.02183</td><td>-0.02178</td><td>-5.05e-05</td><td>15.70408</td><td>15.70381</td><td>2.68e-04</td></tr>
<tr><td>16</td><td>LBP2D_glrlm_RunPercentage</td><td>2</td><td>-0.02183</td><td>-0.02178</td><td>-5.05e-05</td><td>15.85007</td><td>15.84985</td><td>2.18e-04</td></tr>
<tr><td>16</td><td>LBP2D_glrlm_RunPercentage</td><td>84</td><td>-0.02183</td><td>-0.02178</td><td>-5.05e-05</td><td>16.07219</td><td>16.07210</td><td>9.41e-05</td></tr>
<tr><td>22</td><td>wavelet-L_glszm_SmallAreaEmphasis</td><td>1</td><td>0.01603</td><td>0.01607</td><td>-3.70e-05</td><td>9.94558</td><td>9.94562</td><td>-4.43e-05</td></tr>
<tr><td>22</td><td>wavelet-L_glszm_SmallAreaEmphasis</td><td>2</td><td>0.01603</td><td>0.01607</td><td>-3.70e-05</td><td>9.94941</td><td>9.94941</td><td>3.23e-06</td></tr>
<tr><td>22</td><td>wavelet-L_glszm_SmallAreaEmphasis</td><td>84</td><td>0.01603</td><td>0.01607</td><td>-3.70e-05</td><td>9.76412</td><td>9.76413</td><td>-1.31e-05</td></tr>
<tr><td>32</td><td>original_firstorder_RobustMeanAbsoluteDeviation</td><td>1</td><td>0.00221</td><td>0.00223</td><td>-2.33e-05</td><td>0.28015</td><td>0.28002</td><td>1.34e-04</td></tr>
<tr><td>32</td><td>original_firstorder_RobustMeanAbsoluteDeviation</td><td>2</td><td>-0.01050</td><td>-0.01043</td><td>-6.63e-05</td><td>-0.16505</td><td>-0.16515</td><td>9.65e-05</td></tr>
<tr><td>32</td><td>original_firstorder_RobustMeanAbsoluteDeviation</td><td>84</td><td>-0.00631</td><td>-0.00621</td><td>-1.00e-04</td><td>-0.21245</td><td>-0.21243</td><td>-2.03e-05</td></tr>
</table>

## Figure overlays

Red ring: a published dot the generator reproduces. Black `+`: the generated position of that dot. Grey ring: a dot that is not reproduced (there are none). The labels on the right give each row's place among the 32 generated features, its kind, and the uniform draws of its jitter (`python make_overlays.py`).

![Figure S5: 2688 of 2688 points reproduced](overlays/figure_S5_overlay.png)
Figure S5 of Sui et al. 2025 (CC BY 4.0), with markers added.

## Supporting observations (`python checks.py`)

1. **Reading the PDF.** 14 labelled x ticks; largest tick residual of the axis calibration 0.00052 axis units.
2. **Every row averages to zero.** Row means of the published SHAP values lie between −0.00014 and −0.00004.
3. **Colour.** In every row the red channel of the dot colour equals the generated feature value scaled to 0–1, to within 0.0039 (one 8-bit step), rising with the SHAP value where the weight is positive and falling where it is negative (32 of 32 rows).
4. **Bar plot.** Each of the 32 bars equals the mean |SHAP value| of its row to within 0.00017 (published dots) and 0.00004 (generated values).
5. **Row order.** The rows are sorted by mean |SHAP value|, as the caption says.
6. **One stream.** The jitter of the top row starts at uniform draw 5,448 of `np.random.seed(888)`; after the last row's jitter the next draw is draw 8,136. The program therefore uses exactly the first 16,272 words of the stream.
7. **The 32 columns.** 9 normal, 9 lognormal, 6 uniform, 8 two-cluster; plot rows 4, 5, 13, 17, 25, 27, 29 and 31 carry a trend; in the six masked rows (16–20, 22) 69–78 of 84 values share one value.
8. **Control.** With any other seed from 0 to 999 the same program puts at most 104 of 2,688 published SHAP values within tolerance, mostly the shared value of masked rows and the narrow bottom rows; in the 24 unmasked rows that span more than 0.1 SHAP units (2,016 dots) the most is 18.
9. **n.** 84 dots per row, the size of the external test set in the Methods.
10. **Figure S4.** 32 rows of 177 dots (the internal test set, n = 177). Its rows also average to zero and its colours are also linear in the SHAP value (|r| ≥ 0.99995). The same program with 177 patients and seeds 0–999 does not reproduce its top row.

Items 2 and 3 alone would also hold for the SHAP values of a linear model computed with the test set itself as background; they are consistent with the generating program but do not, by themselves, show that values were generated.

## Not explained

- **Supplementary Figure S4 (internal test set, 5,664 dots).** Not reproduced by this program with seeds 0–999 (item 10), nor by an `rngdetect screen` of its 64 dot-coordinate columns, which found no hit on any of them while finding a positive-control column of Figure S5 at seed 888 (`screen/README.md`). It shares the two properties of item 10 with Figure S5. Whether it was computed from a model or generated in another way is not known.
- **The roles of `p1`, `p2` and `scale`.** Their values cancel out in the figure (see Finding); only their position in the stream is fixed.
- **Why the program has this form.** A match does not say how the figure was made, or whether a model's SHAP values exist for these 84 patients.

## Open checks

- The authors' plotting script, the SVM model or the radiomics features of the 84 external patients would show where the SHAP values came from. None is published; the data are available "upon reasonable request".
- Whether the main-text results for the same 84 patients (Table 3, Fig. 3) are affected was not examined; the screen found no match in the article's four tables and did not read the main-text figures.

## Technical notes

- NumPy's legacy `randint(0, 4)` takes one 32-bit word (the low two bits), `uniform`/`rand` two words per value, and `normal`/`lognormal` the polar method (four words per attempt, two values per accepted attempt). The 84 normals of a column are therefore 42 pairs and leave nothing cached for the next call.
- The stream labels in the kit (`:odd`, `:w1`) are the alignments at which each column happens to start after the variable-length draws before it; with the single program they need no separate handling.

## Status

- Found with `rngdetect` version 0.6.1 (PMC Open Access supplementary-file screen, 2026-12-20).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.

This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Opus 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `np.random.randint(0, 2**16)`, then `278.34440727326205 + -14.593238059148646 * np.random.standard_normal(844)` | — | 760–843 | 0 of 82 |
| F1B2 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `np.random.randint(0, 2**16)`, then `263.35275151668503 + 28.03049561943038 * np.random.random_sample(3988)` | — | 3904–3987 | 0 of 82 |
| F1B3 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `279.3215872861443 + -7.193099544634629 * np.random.standard_normal(1388)` | — | 1304–1387 | 0 of 82 |
| F1B4 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `290.4305662119238 + -23.102505326104477 * np.random.random_sample(2190)` | `rng(888)`, then `290.4305662119238 + -23.102505326104477 * rand(2190, 1)` | 2106–2189 | 0 of 83 |
| F1B5 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `np.random.randint(0, 2**16)`, then `np.random.random_sample()`, then `278.9017938529899 + -4.770514670566471 * np.random.standard_normal(4010)` | — | 3926–4009 | 0 of 83 |
| F1B6 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `91.04190952602919 + -2.8006353245305866 * np.random.random_sample(5532)` | `rng(888)`, then `91.04190952602919 + -2.8006353245305866 * rand(5532, 1)` | 5448–5531 | 0 of 82 |
| F1B7 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `95.70920472922448 + -2.8004202229389903 * np.random.random_sample(5616)` | `rng(888)`, then `95.70920472922448 + -2.8004202229389903 * rand(5616, 1)` | 5532–5615 | 0 of 82 |
| F1B8 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `100.37659720138582 + -2.8004516337172025 * np.random.random_sample(5700)` | `rng(888)`, then `100.37659720138582 + -2.8004516337172025 * rand(5700, 1)` | 5616–5699 | 0 of 83 |
| F1B9 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `105.04398691812894 + -2.800505661283042 * np.random.random_sample(5784)` | `rng(888)`, then `105.04398691812894 + -2.800505661283042 * rand(5784, 1)` | 5700–5783 | 0 of 83 |
| F1B10 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `109.71122184190817 + -2.8002556808334944 * np.random.random_sample(5868)` | `rng(888)`, then `109.71122184190817 + -2.8002556808334944 * rand(5868, 1)` | 5784–5867 | 0 of 84 |
| F1B11 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `114.37872716065863 + -2.800384934949563 * np.random.random_sample(5952)` | `rng(888)`, then `114.37872716065863 + -2.800384934949563 * rand(5952, 1)` | 5868–5951 | 0 of 83 |
| F1B12 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `119.04619419725533 + -2.8005519164451256 * np.random.random_sample(6036)` | `rng(888)`, then `119.04619419725533 + -2.8005519164451256 * rand(6036, 1)` | 5952–6035 | 0 of 82 |
| F1B13 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `123.71351727670458 + -2.800429044274544 * np.random.random_sample(6120)` | `rng(888)`, then `123.71351727670458 + -2.800429044274544 * rand(6120, 1)` | 6036–6119 | 0 of 84 |
| F1B14 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `128.38084782204714 + -2.8003385740658953 * np.random.random_sample(6204)` | `rng(888)`, then `128.38084782204714 + -2.8003385740658953 * rand(6204, 1)` | 6120–6203 | 0 of 84 |
| F1B15 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `133.0482089103289 + -2.800252864875391 * np.random.random_sample(6288)` | `rng(888)`, then `133.0482089103289 + -2.800252864875391 * rand(6288, 1)` | 6204–6287 | 0 of 84 |
| F1B16 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `137.71572291790255 + -2.8004837949494914 * np.random.random_sample(6372)` | `rng(888)`, then `137.71572291790255 + -2.8004837949494914 * rand(6372, 1)` | 6288–6371 | 0 of 83 |
| F1B17 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `142.38306277204126 + -2.8004214596433963 * np.random.random_sample(6456)` | `rng(888)`, then `142.38306277204126 + -2.8004214596433963 * rand(6456, 1)` | 6372–6455 | 0 of 84 |
| F1B18 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `147.05051709649817 + -2.800613057288814 * np.random.random_sample(6540)` | `rng(888)`, then `147.05051709649817 + -2.800613057288814 * rand(6540, 1)` | 6456–6539 | 0 of 82 |
| F1B19 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `151.7177931176016 + -2.8003109017072134 * np.random.random_sample(6624)` | `rng(888)`, then `151.7177931176016 + -2.8003109017072134 * rand(6624, 1)` | 6540–6623 | 0 of 82 |
| F1B20 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `156.3851564371543 + -2.8002966809406944 * np.random.random_sample(6708)` | `rng(888)`, then `156.3851564371543 + -2.8002966809406944 * rand(6708, 1)` | 6624–6707 | 0 of 82 |
| F1B21 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `161.05255305993833 + -2.8002930112312754 * np.random.random_sample(6792)` | `rng(888)`, then `161.05255305993833 + -2.8002930112312754 * rand(6792, 1)` | 6708–6791 | 0 of 84 |
| F1B22 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `165.71999160812499 + -2.8004718726805202 * np.random.random_sample(6876)` | `rng(888)`, then `165.71999160812499 + -2.8004718726805202 * rand(6876, 1)` | 6792–6875 | 0 of 83 |
| F1B23 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `170.38722943807448 + -2.8002752340989314 * np.random.random_sample(6960)` | `rng(888)`, then `170.38722943807448 + -2.8002752340989314 * rand(6960, 1)` | 6876–6959 | 0 of 83 |
| F1B24 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `175.0546890493639 + -2.8003950471588044 * np.random.random_sample(7044)` | `rng(888)`, then `175.0546890493639 + -2.8003950471588044 * rand(7044, 1)` | 6960–7043 | 0 of 83 |
| F1B25 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `179.72204195440068 + -2.8002867448012103 * np.random.random_sample(7128)` | `rng(888)`, then `179.72204195440068 + -2.8002867448012103 * rand(7128, 1)` | 7044–7127 | 0 of 82 |
| F1B26 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `184.38949648025763 + -2.8004030890429163 * np.random.random_sample(7212)` | `rng(888)`, then `184.38949648025763 + -2.8004030890429163 * rand(7212, 1)` | 7128–7211 | 0 of 83 |
| F1B27 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `189.05697699330693 + -2.8005051900399858 * np.random.random_sample(7296)` | `rng(888)`, then `189.05697699330693 + -2.8005051900399858 * rand(7296, 1)` | 7212–7295 | 0 of 84 |
| F1B28 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `193.72419139142443 + -2.8002136977469143 * np.random.random_sample(7380)` | `rng(888)`, then `193.72419139142443 + -2.8002136977469143 * rand(7380, 1)` | 7296–7379 | 0 of 81 |
| F1B29 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `198.39171168717434 + -2.800480307122249 * np.random.random_sample(7464)` | `rng(888)`, then `198.39171168717434 + -2.800480307122249 * rand(7464, 1)` | 7380–7463 | 0 of 82 |
| F1B30 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `203.0590267593258 + -2.8004278269754104 * np.random.random_sample(7548)` | `rng(888)`, then `203.0590267593258 + -2.8004278269754104 * rand(7548, 1)` | 7464–7547 | 0 of 84 |
| F1B31 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `207.72649724422376 + -2.80054619530004 * np.random.random_sample(7632)` | `rng(888)`, then `207.72649724422376 + -2.80054619530004 * rand(7632, 1)` | 7548–7631 | 0 of 83 |
| F1B32 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `212.39386262857371 + -2.800519909167948 * np.random.random_sample(7716)` | `rng(888)`, then `212.39386262857371 + -2.800519909167948 * rand(7716, 1)` | 7632–7715 | 0 of 83 |
| F1B33 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `217.06121366156407 + -2.8004808192101294 * np.random.random_sample(7800)` | `rng(888)`, then `217.06121366156407 + -2.8004808192101294 * rand(7800, 1)` | 7716–7799 | 0 of 82 |
| F1B34 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `221.72863542782372 + -2.8005276470787424 * np.random.random_sample(7884)` | `rng(888)`, then `221.72863542782372 + -2.8005276470787424 * rand(7884, 1)` | 7800–7883 | 0 of 82 |
| F1B35 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `226.39608433987823 + -2.800598833029602 * np.random.random_sample(7968)` | `rng(888)`, then `226.39608433987823 + -2.800598833029602 * rand(7968, 1)` | 7884–7967 | 0 of 83 |
| F1B36 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `231.06336747012185 + -2.8004651400323244 * np.random.random_sample(8052)` | `rng(888)`, then `231.06336747012185 + -2.8004651400323244 * rand(8052, 1)` | 7968–8051 | 0 of 84 |
| F1B37 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `235.73072293528622 + -2.800372511212171 * np.random.random_sample(8136)` | `rng(888)`, then `235.73072293528622 + -2.800372511212171 * rand(8136, 1)` | 8052–8135 | 0 of 83 |
| F1B38 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `189.05677722159223 + -2.800211402331581 * np.random.random_sample(7246)` | `rng(888)`, then `189.05677722159223 + -2.800211402331581 * rand(7246, 1)` | 7212–7245 | 0 of 33 |
| F1B39 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `175.05479045601572 + -2.8006805028713013 * np.random.random_sample(6989)` | `rng(888)`, then `175.05479045601572 + -2.8006805028713013 * rand(6989, 1)` | 6960–6988 | 0 of 28 |
| F1B40 | 13244_2025_2132_MOESM1_ESM.pdf [page 11], | `np.random.seed(888)`, then `161.05261986736244 + -2.8004339724763025 * np.random.random_sample(6759)` | `rng(888)`, then `161.05261986736244 + -2.8004339724763025 * rand(6759, 1)` | 6730–6758 | 0 of 28 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this file |
| `Insights-into-Imaging-2025-PMC12660598-10.1186--s13244-025-02132-0-shap-beeswarm-figure-s5.csv` | the 2,688 dots of Figure S5: row, feature, patient, PDF coordinates, SHAP value, vertical position, colour |
| `figure_S5_bars.csv` | the 32 bars of Figure S5 (mean \|SHAP value\|) |
| `figure_S4_points.csv` | the 5,664 dots of Figure S4 (not reproduced; used by `checks.py`) |
| `axes.csv` | tick marks used for the axis calibration |
| `extract_figure_points.py` | reads the dots, bars and ticks from the supplementary PDF (needs `sources/`) |
| `replay.py` | regenerates every dot with NumPy and writes `compare.csv`; exits 1 on any mismatch |
| `compare.csv` | published, generated and diff for both coordinates of every dot |
| `checks.py` | supporting observations 1–10 |
| `make_overlays.py`, `overlays/figure_S5_overlay.png` | the figure with the reproduced dots marked (needs `sources/`) |
| `screen/` | input and output of the `rngdetect screen` of Figure S4 (see `screen/README.md`) |
| `requirements.txt` | Python packages |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m
```

**Funding stated** (Funding). "This work was supported by the “Pioneer and Leading Goose” R&D Program of Zhejiang Province (No. 2023C04039), the National Natural Science Foundation of China (No. 82471990), and the Zhejiang Provincial Medical and Health Science and Technology Program Project (No. 2022KY110, 2023KY066, 2023XY066, 2025KY707, 2025KY717 and 2025KY721)."
