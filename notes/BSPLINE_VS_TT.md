# SALTShaker: B-spline vs. Tensor Train training on the full Pantheon+ sample

**Date:** December 2–4, 2026  
**Code:** branch `tt-regularization`, commit `822b3117`. It contains the [tt-surfaces-v2 branch](https://github.com/mcoughlin/SALTShaker/tree/tt-surfaces-v2), fixes for memory use and B-spline evaluation, TT template output that evaluates the expanded coefficients as B-spline surfaces, and regularization of TT surfaces. The code used for each run is listed under **Setup**.  
**Purpose:** Compare full trainings with B-spline surfaces and with Tensor Train (TT) surfaces of rank 5, 10 and 15, with and without regularization, on the same data and hardware.

## Summary

All TT runs were trained without the B-band normalization constraints or the final rescaling, and with `m0prior` and `m1prior` off.

- **Regularization fixes the regions with few data, at every rank.** Without it, M1 above 9,000 Å differs from B-spline by 17–27×, and TT has 5–6× as many negative M0 points. With it, the red-end difference drops to 0.6–0.7×. Negative flux and wavelength roughness are at or below B-spline's.
- **With regularization, the surfaces get closer to B-spline as the rank grows.** M0 differs by 6.0%, 5.7% and 5.4% rms over the whole grid at ranks 5, 10 and 15, and M1 by 42%, 40% and 36%. Without regularization these were 13–17% and 77–93%.
- **Fit.** The regularized TT runs have a data chi² 0.5–1.3% below B-spline's, and below the unregularized TT run at the same rank. The data chi² still does not decrease with rank, so the optimizer's end point varies with rank.
- **Per-SN parameters.** Regularized rank 15 is closest to B-spline: x0 scatter 0.009 mag, x1 rms difference 0.093, one SN with |Δx1| > 1. Rank 5 is about twice as far off with or without regularization. The color law and c agree closely in every run.
- **Still differing from B-spline:** M1 in the UV (about 1× its B-spline rms), M0 at early phases (22–32%), and the B-band normalization (M0 1.0–3.1% low, with x0 compensating). The normalization is free because the B-band constraints are skipped for TT and the priors are off.
- **Speed.** An iteration costs the same in every run (about 0.4 s). The cores are expanded to the full B-spline coefficients before every evaluation, and regularization adds no measurable cost. Regularized rank 5 took 1,301 iterations in its all-parameter fit, so it is the slowest run (20.8 min).

## Setup

- **Hardware and software:** x86-64 laptop with 16 GB RAM and an NVIDIA GeForce GTX 1650 Ti (4 GB VRAM), driver 580.159.03; Python 3.11, JAX 0.6.2. All runs used the GPU (`SALTSHAKER_JAX_PLATFORM=gpu`).
- **Data:** the Pantheon+ training set from `saltshaker-latest-training/traingradient.conf`. Of 1,083 SNe read in, 1,061 remain after cuts. That leaves 61,196 photometric points, 173,563 spectroscopic points, 4,610 light curves and 1,205 spectra. All runs saw the same data.
- **Command:** all runs used the same command, without `--fast`, so the optimizer runs up to 3,000 iterations:

  ```bash
  SALTSHAKER_JAX_PLATFORM=gpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
    trainsalt -c traingradient.conf --skip_validation --outputdir <outputdir>
  ```

| Model | Output directory | Code | `tt_rank` | TT regularized |
|---|---|---|---|---|
| B-spline | `output_full_gpu/` | `79733830` | — | — |
| TT 5 | `output_tt_gpu/` | `79733830` | 5 | no |
| TT 10 | `output_tt_gpu_r10/` | `79733830` | 10 | no |
| TT 15 | `output_tt_gpu_r15/` | `79733830` | 15 | no |
| TT 5 + reg | `output_tt_gpu_r5_reg/` | `822b3117` | 5 | yes |
| TT 10 + reg | `output_tt_gpu_r10_reg/` | `822b3117` | 10 | yes |
| TT 15 + reg | `output_tt_gpu_r15_reg/` | `822b3117` | 15 | yes |

- **Code `79733830`** gives TT surfaces no regularization: the regularization terms are zero for TT even with `regularize = True`. Its B-spline training is the same as on `tt-regularization`.
- **TT template files** of all six TT runs are the output of the `822b3117` code for the trained parameters, so they show the surfaces training fitted.
- **All runs:** `regularize = True` with weights `regulargradientphase = 1`, `regulargradientwave = 40`, `regulardyad = 2e6`; `errors_from_hessianapprox = False`; `m0prior` and `m1prior` off; `tt_mass_bins = 0` (2-D TT surfaces). Apart from the output directory, the TT runs' options differ only in `tt_rank`.
- **Shared settings,** including:
  - the priors: `x1mean`, `x1std`, `m0endalllam`, `m1endalllam`, `colorstretchcorr`, `colormean`, `recalprior`;
  - `constraints = centeranddecorrelatedcolorsandcoords, fixbbandfluxes, fixinitialflux`.

**B-spline was run twice** with the same configuration. Both runs gave exactly the same final chi², log-likelihood and output files. They took the same number of optimizer iterations and function evaluations in every stage, so the optimizer is deterministic for a given configuration. All comparisons use the second run, in `output_full_gpu/`. The two runs' times differ by 7.6%; see **Timing**.

## How TT mode differs in the code

- **Expansion to B-spline coefficients.** Each component's TT cores (phase × rank and rank × wavelength) are multiplied out to the full grid of B-spline coefficients before every model evaluation. The cost per iteration is therefore close to the B-spline cost. The output templates evaluate the same expanded coefficients as B-spline surfaces.
- **Regularization** acts on the expanded coefficients, with the same matrices and weights as for B-spline, so it depends only on the surface (see `TT_REGULARIZATION.md`). It is not available with a host-mass axis (`tt_mass_bins > 0`).
- **Normalization constraints skipped.** `fixbbandfluxes` and `fixinitialflux` return their input unchanged under TT. The code comment says the priors handle normalization, but `m0prior` and `m1prior` were off in all runs. Nothing therefore fixes M0's B-band flux, the scale shared between x0 and M0, or M1's B-band flux at peak.
- **No final rescaling.** The final rescaling to SALT definitions (`onedfinaldefinitions`) returns the parameters unchanged under TT.
- **No flux-surface uncertainties.** These are not propagated for TT. This did not matter here, because all runs skipped the Hessian step.
- **Starting surface.** The B-spline start replaces negative M0 coefficients with 1e-4. The TT start is a rank-r truncated SVD of the initial B-spline coefficients, without that replacement.

## Results

### Fit summary

| | B-spline | TT 5 | TT 10 | TT 15 | TT 5 + reg | TT 10 + reg | TT 15 + reg |
|---|---:|---:|---:|---:|---:|---:|---:|
| Total parameters | 13,515 | 9,935 | 11,395 | 12,855 | 9,935 | 11,395 | 12,855 |
| Surface (M0 + M1) parameters | 5,040 | 1,460 | 2,920 | 4,380 | 1,460 | 2,920 | 4,380 |
| Initial chi² | 10,941,252.78 | 7,652,565.67 | 5,566,045.49 | 5,385,054.76 | 10,850,285.66 | 10,758,288.77 | 11,218,988.29 |
| Final chi² | 85,561.99 | 83,193.04 | 84,040.79 | 83,536.84 | 83,911.85 | 84,182.08 | 84,177.11 |
| Final log-likelihood | −33,202.26 | −32,735.00 | −31,457.70 | −31,386.53 | −33,971.42 | −32,404.43 | −32,227.99 |

All seven runs had the same optimizer outcome at every stage: iteration limit in the SN-parameter fit and the flux-model burn-in, convergence in the all-parameter fit and the color-scatter fit.

Each TT component has rank × (20 + 126) parameters: 730 at rank 5, 1,460 at rank 10 and 2,190 at rank 15, against 20 × 126 = 2,520 for B-spline. The highest possible rank is 20, the number of phase basis functions; at that rank a TT surface can represent any B-spline surface.

The initial chi² values are not directly comparable. The TT starting surface is a rank-r truncation of the initial template. The unregularized TT values also lack the regularization terms, which are large for the initial surfaces.

### Breakdown of the final chi²

Values are converted from the logged percentages. Rounding the percentages makes each value uncertain by about ±5.

| Term | B-spline | TT 5 | TT 10 | TT 15 | TT 5 + reg | TT 10 + reg | TT 15 + reg |
|---|---:|---:|---:|---:|---:|---:|---:|
| Photometric | 68,792 | 68,085 | 69,048 | 68,492 | 67,641 | 68,246 | 68,360 |
| Spectroscopic | 15,050 | 15,083 | 14,968 | 15,020 | 15,121 | 15,077 | 15,034 |
| Prior | 9 | 17 | 25 | 25 | 117 | 236 | 210 |
| Dyadic regularization | 17 | 0 | 0 | 0 | 8 | 17 | 17 |
| Phase regularization | 1,369 | 0 | 0 | 0 | 948 | 556 | 513 |
| Wavelength regularization | 325 | 0 | 0 | 0 | 67 | 51 | 42 |
| **Data only (photometric + spectroscopic)** | **83,842** | **83,168** | **84,016** | **83,512** | **82,762** | **83,323** | **83,394** |
| Data only, relative to B-spline | — | −0.8% | +0.2% | −0.4% | −1.3% | −0.6% | −0.5% |

- **Regularization doesn't cost data fit.** At every rank the regularized run has a lower data chi² than the unregularized one: by 406 at rank 5, 693 at rank 10 and 118 at rank 15. All three are below B-spline.
- **The regularization chi² is smaller than B-spline's:** 1,023, 624 and 572 at ranks 5, 10 and 15, against 1,711. With the same weights, lower-rank surfaces are already smoother, and the dyadic term (which favours rank-1 structure locally) stays at or below B-spline's.
- **The optimizer's end point still varies with rank.** A higher-rank surface can represent any lower-rank one, so at the best fit the total chi² could not go up with rank. With regularization, rank 5 has the lowest total (83,912), and ranks 10 and 15 are 265–270 higher. The TT parameterization is bilinear in the cores, so the problem is not convex, and the optimizer stops on a relative tolerance (`convergencetolerance = 1e-3`).
- **The prior term is 117–236 with regularization,** against 9 for B-spline and 17–25 without regularization. It remains below 0.3% of the total. Which prior grows has not been examined.
- **Log-likelihood.** With regularization it improves steadily with rank (−33,971, −32,404, −32,228), as it does without. The regularized values are lower than the unregularized ones at the same rank. The log-likelihood also contains the normalization terms of the model-uncertainty and color-scatter parameters, so it does not follow chi².

### Per-SN parameters (all 1,061 SNe), relative to B-spline

| | TT 5 | TT 10 | TT 15 | TT 5 + reg | TT 10 + reg | TT 15 + reg |
|---|---|---|---|---|---|---|
| t0 | identical (not refit) | identical | identical | identical | identical | identical |
| x0, median ratio to B-spline | 1.020 | 1.006 | 1.007 | 1.030 | 1.008 | 1.011 |
| x0 scatter about that median | 0.020 mag | 0.008 mag | 0.010 mag | 0.014 mag | 0.010 mag | 0.009 mag |
| x1, rms difference (correlation) | 0.197 (0.981) | 0.086 (0.996) | 0.112 (0.994) | 0.202 (0.980) | 0.105 (0.995) | 0.093 (0.996) |
| x1, SNe with \|Δx1\| > 0.5 / > 1 | 11 / 4 | 5 / 2 | 5 / 3 | 10 / 3 | 3 / 1 | 3 / 1 |
| c, rms difference (correlation) | 0.0066 (0.9975) | 0.0046 (0.9988) | 0.0060 (0.9979) | 0.0066 (0.9975) | 0.0061 (0.9978) | 0.0054 (0.9983) |
| c spread (B-spline: 0.092) | 0.093 | 0.092 | 0.093 | 0.093 | 0.092 | 0.092 |

In all runs, x1 has mean 0 and std 1 (to 0.0005) and c has mean 0, because the centering constraint applies.

SNe with |Δx1| > 1 in at least one TT run:

| SN | B-spline | TT 5 | TT 10 | TT 15 | TT 5 + reg | TT 10 + reg | TT 15 + reg |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1997bp | −1.57 | 3.25 | −1.58 | −1.63 | 3.43 | −2.02 | −1.76 |
| 2002bf | −0.92 | 1.53 | −0.91 | −0.99 | 1.64 | −1.47 | −1.02 |
| 06D2bk | 0.78 | 1.82 | 2.14 | 0.38 | 0.78 | 0.50 | 0.45 |
| SN2016glp | 0.29 | 1.30 | 0.32 | 0.26 | 1.32 | 0.30 | 0.30 |
| 2009kq | 0.81 | 1.52 | 1.96 | −1.22 | 0.73 | −1.40 | −1.31 |
| 1308568 | 0.59 | 1.32 | 0.80 | 1.80 | 0.70 | 0.96 | 0.83 |
| 30006 | −0.44 | 0.40 | 0.50 | 0.74 | 0.14 | 0.02 | 0.18 |

- **Rank 5 has the same three largest outliers with or without regularization:** 1997bp, 2002bf and SN2016glp. They come from the rank, not from the regions regularization affects.
- **With regularization, ranks 10 and 15 share their outliers.** Only 2009kq moves by more than 1 at both, in the same direction (to −1.40 and −1.31). Without regularization the outliers changed from rank to rank.
- **c follows x1.** Wherever x1 moves by more than 1, c moves the same way, by 0.04 to 0.14. For example, 2009kq has Δc = −0.135 at rank 10 with regularization.
- **x0 offset** mirrors the B-band flux of TT's M0 at peak (next section): M0 is 3.1%, 1.0% and 1.4% low with regularization, and x0 is 3.0%, 0.8% and 1.1% high. This is the scale shared between x0 and M0 that is free when `fixbbandfluxes` and `m0prior` are inactive.

### Color law

The fitted color law is almost the same in all runs. The five coefficients differ from B-spline by at most 0.0035, 0.0045 and 0.0005 at ranks 5, 10 and 15 without regularization, and by 0.0004, 0.0049 and 0.0099 with it. The largest of these, 0.0099, is in the first coefficient: −0.519 against B-spline's −0.509.

### M0 and M1 templates

Comparisons are on the full output grid, 1-day by 10-Å steps from −20 to 50 d and 2,000 to 11,000 Å (71 × 901 points). The B-band flux uses a top-hat filter over 3,900–4,900 Å, which is enough for relative comparisons.

Phase is in rest-frame days relative to t0, the time of B-band maximum. The "largest absolute value on the grid" rows give the single largest absolute value of each surface over all phases and wavelengths, with its sign, and where it occurs. They are not a light-curve peak time. Roughness is the rms second difference along wavelength, divided by the largest absolute value of the B-spline surface of the same component.

| | B-spline | TT 5 | TT 10 | TT 15 | TT 5 + reg | TT 10 + reg | TT 15 + reg |
|---|---:|---:|---:|---:|---:|---:|---:|
| M0 B-band flux at phase 0 | 36.41 | 35.54 (−2.4%) | 36.10 (−0.9%) | 36.03 (−1.0%) | 35.29 (−3.1%) | 36.05 (−1.0%) | 35.91 (−1.4%) |
| M1 / M0 B-band flux at phase 0 | 0.23% | 1.51% | −0.46% | −0.31% | 0.44% | −0.12% | 0.01% |
| M0 largest absolute value on the grid | 0.523 | 0.510 | 0.516 | 0.517 | 0.504 | 0.515 | 0.515 |
| … at phase, wavelength | −1 d, 4,090 Å | same | same | same | same | same | same |
| M0 B-band light-curve peak (top-hat) | −1 d | −1 d | −1 d | −1 d | −1 d | −1 d | −1 d |
| M1 largest absolute value on the grid | 0.089 | −0.092 | −0.081 | −0.120 | 0.046 | 0.051 | 0.050 |
| … at phase | −5 d | 27 d | 29 d | 29 d | −8 d | 6 d | −8 d |
| … at wavelength | 3,070 Å | 11,000 Å | 2,490 Å | 2,480 Å | 3,990 Å | 3,600 Å | 3,590 Å |
| B-spline M1 at that point | 0.089 | −0.00001 | −0.0017 | −0.0019 | 0.045 | 0.053 | 0.043 |
| M0 points below −1% of M0 peak | 572 | 2,786 | 2,883 | 3,464 | 405 | 592 | 597 |
| M1 points below −1% of M0 peak | 2,698 | 4,633 | 5,914 | 6,774 | 1,388 | 1,886 | 1,751 |
| M0 wavelength roughness | 1.26e-3 | 1.26e-3 | 1.34e-3 | 1.39e-3 | 1.16e-3 | 1.21e-3 | 1.23e-3 |
| M1 wavelength roughness | 2.56e-3 | 2.71e-3 | 3.75e-3 | 4.57e-3 | 1.55e-3 | 1.91e-3 | 1.91e-3 |
| M0 at phase 0, rms relative difference over 3,500–8,000 Å | — | 2.4% | 0.8% | 0.9% | 3.3% | 1.1% | 1.2% |

The next two tables show how much TT differs from B-spline. Each entry is the rms of the difference, relative to the rms of the B-spline surface in that range.

**M0**

| Range | TT 5 | TT 10 | TT 15 | TT 5 + reg | TT 10 + reg | TT 15 + reg |
|---|---:|---:|---:|---:|---:|---:|
| Whole grid | 0.17 | 0.13 | 0.14 | 0.06 | 0.06 | 0.05 |
| −20 to −10 d | 0.27 | 0.29 | 0.35 | 0.32 | 0.26 | 0.22 |
| −10 to +10 d | 0.15 | 0.10 | 0.10 | 0.04 | 0.04 | 0.04 |
| +10 to +50 d | 0.22 | 0.20 | 0.25 | 0.06 | 0.08 | 0.08 |
| 2,000–3,000 Å | 0.47 | 0.56 | 0.68 | 0.17 | 0.21 | 0.21 |
| 3,000–4,000 Å | 0.06 | 0.05 | 0.07 | 0.08 | 0.05 | 0.04 |
| 4,000–7,000 Å | 0.03 | 0.01 | 0.01 | 0.04 | 0.01 | 0.01 |
| 7,000–9,000 Å | 0.06 | 0.06 | 0.06 | 0.06 | 0.06 | 0.06 |
| 9,000–11,000 Å | 2.22 | 1.45 | 1.59 | 0.22 | 0.60 | 0.59 |

**M1**

| Range | TT 5 | TT 10 | TT 15 | TT 5 + reg | TT 10 + reg | TT 15 + reg |
|---|---:|---:|---:|---:|---:|---:|
| Whole grid | 0.81 | 0.77 | 0.93 | 0.42 | 0.40 | 0.36 |
| −20 to −10 d | 0.67 | 0.77 | 0.74 | 0.49 | 0.48 | 0.44 |
| −10 to +10 d | 0.55 | 0.48 | 0.55 | 0.42 | 0.36 | 0.32 |
| +10 to +50 d | 1.17 | 1.08 | 1.39 | 0.36 | 0.39 | 0.35 |
| 2,000–3,000 Å | 1.76 | 2.33 | 3.68 | 0.95 | 1.18 | 1.04 |
| 3,000–4,000 Å | 0.47 | 0.42 | 0.52 | 0.47 | 0.42 | 0.39 |
| 4,000–7,000 Å | 0.27 | 0.15 | 0.11 | 0.21 | 0.15 | 0.11 |
| 7,000–9,000 Å | 0.55 | 0.49 | 0.57 | 0.41 | 0.41 | 0.43 |
| 9,000–11,000 Å | 26.9 | 23.0 | 17.4 | 0.64 | 0.60 | 0.73 |

**Without regularization:**
- **M0 near peak and in the optical matches B-spline.** M0's largest value is at −1 d, 4,090 Å, and its B-band light curve peaks at −1 d, as for B-spline. Between 3,000 and 9,000 Å, M0 differs by 1–7% rms.
- **The UV, the red end and M1 are unconstrained.** M1 differs by 17–27× above 9,000 Å and by 1.8–3.7× below 3,000 Å. Its largest absolute value is negative, and lies where B-spline's M1 is almost zero. TT has 5–6× as many negative M0 points and 1.7–2.5× as many negative M1 points.
- **More rank makes these regions worse.** The UV, early phases, negative-point counts and M1's roughness get worse with every step in rank.

**With regularization:**
- **The unconstrained regions are fixed.** M1 above 9,000 Å differs by 0.6–0.7× instead of 17–27×, and M0 by 0.2–0.6× instead of 1.5–2.2×. Negative-point counts are at or below B-spline's for M0 (405–597 against 572) and well below for M1 (1,388–1,886 against 2,698). Roughness is below B-spline's for both components.
- **M1 is somewhat smaller and smoother than B-spline's.** Its largest value is 0.046–0.051, against 0.089. It lies at −8 d or 6 d near 3,600–4,000 Å, where B-spline's M1 has similar values.
- **More rank mostly helps.** The whole-grid difference falls with rank for both components (M0 0.060, 0.057, 0.054; M1 0.42, 0.40, 0.36), and so do M0 at early phases (0.32, 0.26, 0.22) and M1 near peak (0.42, 0.36, 0.32). Two exceptions: rank 5 is closest at the M0 red end (0.22 against 0.60), and M1 in the UV does not improve with rank (0.95, 1.18, 1.04). Negative-point counts and M1 roughness are lowest at rank 5, but all ranks are at or below B-spline.
- **The optical spectrum at peak is slightly further from B-spline** than without regularization: 3.3%, 1.1% and 1.2% at ranks 5, 10 and 15, against 2.4%, 0.8% and 0.9%.
- **The B-band normalization is still free.** M0's B-band flux at peak is 1.0–3.1% below B-spline's, and M1 carries −0.1% to +0.4% of M0's B-band flux, against 0.23% for B-spline.

M0 and M1 are not unique on their own: part of M1 can move into M0 if x1 shifts to compensate. Some of the component-level differences may therefore be this degeneracy rather than differences in the model flux. The unregularized red-end and UV divergence of M1 and the B-band offsets are large enough to matter regardless.

### Timing

Times come from the timestamps in each run's `testing.log`. All runs used the same laptop, one at a time.

**Run-to-run noise is about 8%.** B-spline was run twice with the same configuration and took exactly the same number of iterations and function evaluations, but 846.3 s and 910.5 s. Differences in time smaller than about 8% are therefore noise. Because the optimizer is deterministic, differences in iteration counts are real.

**Whole run**

| Phase | B-spline | TT 5 | TT 10 | TT 15 | TT 5 + reg | TT 10 + reg | TT 15 + reg |
|---|---:|---:|---:|---:|---:|---:|---:|
| Setup (reading data, cuts, cached quantities, initial chi²) | 189.3 s | 155.4 s | 158.0 s | 163.7 s | 176.5 s | 155.1 s | 161.3 s |
| Optimizer, from initial to final chi² | 512.5 s | 471.5 s | 422.7 s | 397.0 s | 864.0 s | 477.4 s | 528.4 s |
| Final chi² breakdown, log-likelihood and output | 208.7 s | 199.1 s | 191.3 s | 196.8 s | 206.4 s | 196.6 s | 204.6 s |
| **Total** | **910.5 s (15.2 min)** | **826.0 s (13.8 min)** | **772.0 s (12.9 min)** | **757.5 s (12.6 min)** | **1,246.9 s (20.8 min)** | **829.1 s (13.8 min)** | **894.3 s (14.9 min)** |

**Optimizer stages: iterations, function evaluations and time**

| Stage | B-spline | TT 5 | TT 10 | TT 15 | TT 5 + reg | TT 10 + reg | TT 15 + reg |
|---|---|---|---|---|---|---|---|
| SN parameter fit | 99 / 615 / 159.2 s | 99 / 616 / 134.9 s | 99 / 613 / 136.8 s | 99 / 613 / 133.6 s | 99 / 616 / 153.0 s | 99 / 613 / 139.5 s | 99 / 613 / 138.1 s |
| Flux-model burn-in | 99 / 1,204 / 41.1 s | 99 / 1,205 / 40.5 s | 99 / 1,189 / 39.2 s | 99 / 1,187 / 40.1 s | 99 / 1,203 / 40.2 s | 99 / 1,201 / 40.8 s | 99 / 1,208 / 40.7 s |
| All-parameter fit | 509 / 4,376 / 212.6 s | 490 / 4,233 / 199.0 s | 494 / 4,202 / 196.4 s | 289 / 3,007 / 114.0 s | 1,301 / 8,732 / 523.1 s | 469 / 4,132 / 191.5 s | 612 / 4,939 / 250.4 s |
| Color-scatter fit | 249 / 5,849 / 99.6 s | 224 / 5,577 / 97.1 s | 120 / 4,940 / 50.3 s | 251 / 4,489 / 109.2 s | 347 / 10,904 / 147.7 s | 247 / 5,614 / 105.6 s | 245 / 6,371 / 99.2 s |
| **Total iterations / evaluations** | **956 / 12,044** | **912 / 11,631** | **812 / 10,944** | **738 / 9,296** | **1,846 / 21,455** | **914 / 11,560** | **1,055 / 13,131** |

The SN parameter stage includes the first iteration, which is mostly compiling: 108.2 s for B-spline and 82.9–95.7 s for the TT runs.

**Time per iteration** in the all-parameter fit is 0.39–0.42 s in every run, and in the color-scatter fit 0.40–0.44 s. Each iteration includes a backtracking line search of about 5–40 function evaluations.

**What the timing shows**

- **Same cost per iteration in every run.** The TT cores are multiplied out to the full 2,520 B-spline coefficients per component before every model evaluation, and the data side (photometric and spectroscopic model evaluation and its gradient) dominates the cost. Having 660–3,600 fewer parameters therefore saves no time per step, and regularization adds no measurable cost.
- **Run times are set by iteration counts.** The differences come from where the optimizer stops, and don't follow a trend with rank:
  - **Regularized rank 5** needs 1,301 iterations in its all-parameter fit and 347 in its color-scatter fit, making it the slowest run (+37% against B-spline).
  - **Unregularized rank 10** converges its color-scatter stage in 120 iterations, and **unregularized rank 15** its all-parameter fit in 289. These make them the fastest runs (12.9 and 12.6 min).
  - The other runs are within about 10% of B-spline.
- **Output** costs about 3.3 minutes in every run. Most of it is per-SN output after the final log-likelihood.

### Log messages

- **`Uninitialized learning rates` warnings.** The rank-5 TT logs have many: 49 without regularization and 96 with it, mostly naming `specx0_1992A_17`. B-spline, ranks 10 and 15 without regularization, and rank 10 with regularization have 2–3 each. Regularized rank 15 has 5. The cause has not been investigated.
- **Other warnings.** All logs have the same `Possible conflict in index mapping` warnings and an XLA constant-folding alarm (about 1 s of compile time).

## Conclusions

1. **TT training works end to end on the full sample,** at ranks 5, 10 and 15, on a 4 GB laptop GPU, in 12.6–20.8 minutes against 15.2 for B-spline.
2. **Regularization is required, and it works.** Without it, the UV, the red end and M1 diverge from B-spline and get worse with rank. With it, those regions come close to B-spline, negative flux and roughness are at or below B-spline's, and the surfaces approach B-spline as the rank grows. The data chi² is lower than without regularization at every rank.
3. **Regularized rank 15 is the closest TT model to B-spline.** M0 differs by 5.4% rms over the whole grid and by 1.2% at peak in the optical, and M1 by 36%. The x0 scatter is 0.009 mag and the x1 rms difference 0.093, with one SN moving by more than 1 in x1 (2009kq). It has 13% fewer surface parameters than B-spline.
4. **Rank 5 is too low.** With or without regularization, its per-SN parameters are about twice as far from B-spline as at ranks 10 and 15 (x0 scatter 0.014–0.020 mag, x1 rms 0.20), with the same largest outliers either way. A truncated SVD of the B-spline M1 at rank 5 already has a 21% rms error.
5. **chi² does not rank the models.** The data chi² does not decrease with rank, with or without regularization, even though each higher rank includes every lower-rank surface. The optimizer's end point therefore varies with rank.
6. **Color is robust.** The color law and per-SN c change very little in any run.
7. **The B-band normalization is not fixed.** M0's B-band flux at peak is 1.0–3.1% below B-spline's in the regularized runs, with x0 compensating. This is expected while `fixbbandfluxes` is skipped for TT and `m0prior` and `m1prior` are off.
8. **No speed gain from TT itself.** An iteration costs the same with TT, with or without regularization. A real speed-up would need the TT cores contracted directly in the model evaluation, without expanding to B-spline coefficients.

## Next steps

1. **Enable the normalization priors.** Turn on `m0prior` and `m1prior`, which already handle TT, to fix the B-band normalization and the x0 offset. This replaces the skipped `fixbbandfluxes` constraint.
2. **Check TT at full rank (20).** With regularization, TT at rank 20 can represent any B-spline surface and minimizes the same objective. It should therefore reproduce the B-spline training closely. Remaining differences would show the effect of the starting surface (the 1e-4 replacement), the skipped constraints and the optimizer's end point.
3. **Find which prior grows** from 9 (B-spline) to 117–236 in the regularized TT runs.
4. **Check the optimizer's end point.** Start rank 10 from the rank-5 solution (rank-5 cores padded with zeros), and check whether its total chi² ends at or below rank 5's.
5. **Tune the weights if needed.** The B-spline weights work for TT. A scan of `regulardyad` at rank 15 would show whether M1 in the UV and M0 at early phases can come closer without losing the red end.
6. **Final definitions for TT.** Rescale the expanded surfaces so that the output follows SALT conventions, then compare x0 and the templates directly.
7. **Validation.** Run validation (light-curve fits and held-out SNe) on B-spline and regularized rank 15 before drawing conclusions about accuracy.
8. **Investigate the warnings.** Find out why the rank-5 runs log so many `Uninitialized learning rates` warnings.

A truncated SVD of the trained B-spline templates gives these rms errors, which bound how close each rank can get:

| Rank | M0 rms error | M1 rms error |
|---|---:|---:|
| 5 | 3% | 21% |
| 10 | 0.9% | 6% |
| 15 | 0.25% | 1.7% |
