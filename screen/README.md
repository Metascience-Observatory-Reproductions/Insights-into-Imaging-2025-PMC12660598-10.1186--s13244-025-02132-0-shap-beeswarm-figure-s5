# rngdetect screen of Supplementary Figure S4

`input/` holds the dot coordinates of Supplementary Figure S4 (supplementary PDF page 10; 32 feature rows × 177 dots, from `figure_S4_points.csv`), one column per row and axis (`rNN_y` vertical, `rNN_x` horizontal, in PDF points, in drawing order), split into 22 files of at most three columns so each file finishes within the screen's per-file time limit. `s4_00.csv` also carries a positive-control column, `S5_row1_y_control`: the vertical positions of row 1 of Figure S5, which the replay in this repository reproduces.

Each file was screened with `rngdetect screen <file> --jobs 1` (rngdetect 0.6.1, CPU, no GPU). `output/` holds the JSON reports; input paths in them were rewritten to `input/`.

Result: 3 hits, all on the control column (`numpy_legacy:uniform`, seed 888, offsets 5455, 5463, 5516); no hit on any of the 64 Figure S4 columns.

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.
