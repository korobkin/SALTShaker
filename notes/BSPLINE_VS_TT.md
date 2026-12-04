# SALTShaker: B-spline vs. Tensor Train training on the full Pantheon+ sample

**Date:** December 2–3, 2026  
**Code:** branch `tt-regularization`, commit `faa1ca03`. It contains the [tt-surfaces-v2 branch](https://github.com/mcoughlin/SALTShaker/tree/tt-surfaces-v2) plus fixes for memory use and B-spline evaluation. The runs were made at commit `79733830`, whose training code is the same; the TT template files are the output of `faa1ca03`'s `SALTModel` for the trained parameters.  
**Purpose:** Compare full trainings with B-spline surfaces and with Tensor Train (TT) surfaces of rank 5, 10 and 15, on the same data, the same hardware and the same code.

## Summary

TT surfaces are trained **without regularization**, and **without the B-band normalization constraints or final rescaling**. With that:

- **Fit.** All TT ranks reach a data chi² within 0.8% of B-spline. The data chi² does not improve with rank, so the optimizer's end point varies with rank.
- **Per-SN parameters and color.** At ranks 10 and 15, x0 agrees with B-spline to 0.008–0.010 mag scatter (offset +0.6–0.7%) and x1 to 0.09–0.11 rms. Rank 5 is about twice as far off. The color law and c agree closely at every rank.
- **M0 where the data constrain it.** TT M0 peaks at −1 d, 4,090 Å, like B-spline. Between 3,000 and 9,000 Å it is within 1–7% rms of B-spline, and at phase 0 within 0.8–0.9% at ranks 10 and 15.
- **Weakly constrained regions.** The UV, the red end and M1 differ strongly from B-spline: M1 by 17–27× above 9,000 Å. TT has 5–6× as many negative M0 points. The UV, early phases, negative flux and M1 roughness get worse with rank.
- **Speed.** An iteration costs the same as for B-spline (about 0.4 s), because the cores are expanded to the full B-spline coefficients before every evaluation.
- **Next step.** Regularization for TT, applied to the expanded coefficients; see `TT_REGULARIZATION.md`.

## Setup

- **Hardware and software:** x86-64 laptop with 16 GB RAM and an NVIDIA GeForce GTX 1650 Ti (4 GB VRAM), driver 580.159.03; Python 3.11, JAX 0.6.2. All runs used the GPU (`SALTSHAKER_JAX_PLATFORM=gpu`).
- **Data:** the Pantheon+ training set from `saltshaker-latest-training/traingradient.conf`. Of 1,083 SNe read in, 1,061 remain after cuts. That leaves 61,196 photometric points, 173,563 spectroscopic points, 4,610 light curves and 1,205 spectra. All runs saw the same data.
- **Command:** all runs used the same command, without `--fast`, so the optimizer runs up to 3,000 iterations:

  ```bash
  SALTSHAKER_JAX_PLATFORM=gpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
    trainsalt -c traingradient.conf --skip_validation --outputdir <outputdir>
  ```

| | B-spline | TT rank 5 | TT rank 10 | TT rank 15 |
|---|---|---|---|---|
| Output directory | `output_full_gpu/` | `output_tt_gpu/` | `output_tt_gpu_r10/` | `output_tt_gpu_r15/` |
| Started | 2026-12-03 00:09 (run 1), 09:31 (run 2) | 2026-12-02 23:46 | 2026-12-03 00:39 | 2026-12-03 09:49 |
| `surface_type` | `bspline` | `tt` | `tt` | `tt` |
| `tt_rank`, `tt_mass_bins` | (not used) | 5, 0 | 10, 0 | 15, 0 |
| `errors_from_hessianapprox` | False | False | False | False |
| `m0prior`, `m1prior` | off | off | off | off |

The TT runs use 2-D surfaces, with no host-mass axis. Apart from the output directory, the TT runs' options differ only in `tt_rank`.

All other settings were identical, including:
- the priors: `x1mean`, `x1std`, `m0endalllam`, `m1endalllam`, `colorstretchcorr`, `colormean`, `recalprior`;
- the regularization weights;
- `constraints = centeranddecorrelatedcolorsandcoords, fixbbandfluxes, fixinitialflux`.

**B-spline was run twice.** Both runs used the same configuration and gave exactly the same final chi², log-likelihood and output files. They also took the same number of optimizer iterations and function evaluations in every stage, so the optimizer is deterministic for a given configuration. Only the run time differed; see **Timing**. All output comparisons below use run 2, in `output_full_gpu/`.
## How TT mode differs in the code

These differences explain much of what follows.

- **Expansion to B-spline coefficients.** Each component's TT cores (phase × rank and rank × wavelength) are multiplied out to the full grid of B-spline coefficients before every model evaluation. The cost per iteration is therefore close to the B-spline cost. The output templates evaluate the same expanded coefficients as B-spline surfaces, so they show exactly the surface training fits.
- **No regularization.** The dyadic, phase-gradient and wavelength-gradient regularization terms are set to zero for TT. A code comment says regularization is applied to the TT cores, but no code does this. `regularize = True` has no effect.
- **Normalization constraints skipped.** `fixbbandfluxes` and `fixinitialflux` return their input unchanged under TT. The comment says the priors handle normalization, but `m0prior` and `m1prior` were off in all runs. Nothing therefore fixed M0's B-band flux, the scale shared between x0 and M0, or M1's B-band flux at peak.
- **No final rescaling.** The final rescaling to SALT definitions (`onedfinaldefinitions`) returns the parameters unchanged under TT.
- **No flux-surface uncertainties.** These are not propagated for TT. This did not matter here, because all runs skipped the Hessian step.

## Results

### Fit summary

| | B-spline | TT rank 5 | TT rank 10 | TT rank 15 |
|---|---:|---:|---:|---:|
| Total parameters | 13,515 | 9,935 | 11,395 | 12,855 |
| Surface (M0 + M1) parameters | 5,040 | 1,460 | 2,920 | 4,380 |
| Parameters, flux-model burn-in | 13,048 | 9,468 | 10,928 | 12,388 |
| Parameters, all-parameter fit | 13,510 | 9,930 | 11,390 | 12,850 |
| Initial chi² | 10,941,252.78 | 7,652,565.67 | 5,566,045.49 | 5,385,054.76 |
| Final chi² | 85,561.99 | 83,193.04 | 84,040.79 | 83,536.84 |
| Final log-likelihood | −33,202.26 | −32,735.00 | −31,457.70 | −31,386.53 |
| Photometric chi²/dof | 1.1 | 1.1 | 1.1 | 1.1 |
| Spectroscopic chi²/dof | 0.1 | 0.1 | 0.1 | 0.1 |

All four runs had the same optimizer outcome at every stage:

| Stage | Outcome (all runs) |
|---|---|
| SN parameter fit | iteration limit |
| Flux-model burn-in | iteration limit |
| All-parameter fit | converged |
| Color-scatter fit | converged |

Each TT component has rank × (20 + 126) parameters: 730 at rank 5, 1,460 at rank 10 and 2,190 at rank 15, against 20 × 126 = 2,520 for B-spline. That is 71%, 42% and 13% fewer surface parameters. The highest possible rank is 20, the number of phase basis functions; at that rank a TT surface can represent any B-spline surface.

The initial chi² values cannot be compared directly. The TT starting surface is a rank-r truncation of the SALT2 initial template, which gets closer to the full template as the rank grows. The B-spline initial chi² also includes regularization terms, which are zero under TT.

### Breakdown of the final chi²

The table below converts the logged percentages into chi² values. Rounding the percentages makes each value uncertain by about ±5.

| Term | B-spline | TT rank 5 | TT rank 10 | TT rank 15 |
|---|---:|---:|---:|---:|
| Photometric | 68,792 (80.40%) | 68,085 (81.84%) | 69,048 (82.16%) | 68,492 (81.99%) |
| Spectroscopic | 15,050 (17.59%) | 15,083 (18.13%) | 14,968 (17.81%) | 15,020 (17.98%) |
| Prior | 9 (0.01%) | 17 (0.02%) | 25 (0.03%) | 25 (0.03%) |
| Dyadic regularization | 17 (0.02%) | 0 | 0 | 0 |
| Phase regularization | 1,369 (1.60%) | 0 | 0 | 0 |
| Wavelength regularization | 325 (0.38%) | 0 | 0 | 0 |
| **Data only (photometric + spectroscopic)** | **83,842** | **83,168** | **84,016** | **83,512** |
| Data only, relative to B-spline | — | −674 (−0.8%) | +174 (+0.2%) | −330 (−0.4%) |

- **The regularization terms.** For rank 5, about 70% of the drop in total chi² (1,711 of 2,369) comes from the regularization terms, which are zero under TT. The same 1,711 accounts for most of the gap at every rank.
- **The data chi² does not improve with rank.** Rank 5 has the lowest data chi², then rank 15, then B-spline, then rank 10.
  - A higher-rank surface can represent any lower-rank one, so if the optimizer found the best fit each time, the data chi² could not go up with rank.
  - It does: rank 10's data chi² is 848 higher than rank 5's. The optimizer therefore stops at different, not always better, points at each rank.
  - The TT parameterization is bilinear in the cores, so the problem is not convex. The optimizer stops on a relative tolerance (`convergencetolerance = 1e-3`).
  - A lower chi² at a given rank is therefore not evidence that this rank is better.
- **The log-likelihood improves steadily with rank:** −33,202 for B-spline, −32,735 at rank 5, −31,458 at rank 10 and −31,387 at rank 15.
  - That is not the order of chi², so the log-likelihood's other terms must account for the difference. These are the normalization terms of the model-uncertainty and color-scatter parameters.
  - This has not been examined further.

### Per-SN parameters (all 1,061 SNe), relative to B-spline

| | TT rank 5 | TT rank 10 | TT rank 15 |
|---|---|---|---|
| t0 | identical (t0 is not refit) | identical | identical |
| x0, median ratio to B-spline | 1.020 (+0.021 mag) | 1.006 (+0.007 mag) | 1.007 (+0.008 mag) |
| x0 scatter about that median | 0.020 mag | 0.008 mag | 0.010 mag |
| x1, rms difference (correlation) | 0.197 (0.981) | 0.086 (0.996) | 0.112 (0.994) |
| x1, SNe with \|Δx1\| > 0.5 / > 1 | 11 / 4 | 5 / 2 | 5 / 3 |
| c, rms difference (correlation) | 0.0066 (0.9975) | 0.0046 (0.9988) | 0.0060 (0.9979) |
| c spread (B-spline: 0.092) | 0.093 | 0.092 | 0.093 |

In all runs, x1 has mean 0 and std 1 (to 0.0005) and c has mean 0, because the centering constraint applies.

SNe with |Δx1| > 1 in at least one TT run:

| SN | x1, B-spline | x1, rank 5 | x1, rank 10 | x1, rank 15 |
|---|---:|---:|---:|---:|
| 1997bp | −1.57 | 3.25 | −1.58 | −1.63 |
| 2002bf | −0.92 | 1.53 | −0.91 | −0.99 |
| 06D2bk | 0.78 | 1.82 | 2.14 | 0.38 |
| SN2016glp | 0.29 | 1.30 | 0.32 | 0.26 |
| 2009kq | 0.81 | 1.52 | 1.96 | −1.22 |
| 1308568 | 0.59 | 1.32 | 0.80 | 1.80 |
| 30006 | −0.44 | 0.40 | 0.50 | 0.74 |

- **c follows x1.** Wherever x1 moves by more than 1, c moves the same way, by 0.04 to 0.12: redder when x1 rises, bluer when it falls. For example, 2009kq at rank 15 has Δx1 = −2.03 and Δc = −0.115.
- **The outliers change with rank.** The large outliers are different SNe at each rank and do not shrink steadily. 2009kq goes from +1.15 at rank 10 to −2.03 at rank 15.
- **x0 offset.** It mirrors the B-band flux of TT's M0 at peak (next section): −2.4% at rank 5, −0.9% at rank 10 and −1.0% at rank 15, against x0 offsets of +2.0%, +0.6% and +0.7%. This is the scale shared between x0 and M0 that is left free when `fixbbandfluxes` and `m0prior` are inactive.

### Color law

The fitted color law is almost the same in all runs. The five coefficients differ from B-spline by at most 0.0035 at rank 5, 0.0045 at rank 10 and 0.0005 at rank 15.

### M0 and M1 templates

Comparisons are on the full output grid, 1-day by 10-Å steps from −20 to 50 d and 2,000 to 11,000 Å (71 × 901 points). The B-band flux uses a top-hat filter over 3,900–4,900 Å, which is enough for relative comparisons.

Phase is in rest-frame days relative to t0, the time of B-band maximum. The "largest absolute value on the grid" rows give the single largest absolute value of each surface over all phases and wavelengths, with its sign, and where it occurs. They are not a light-curve peak time. Roughness is the rms second difference along wavelength, divided by the largest absolute value of the B-spline surface of the same component.

| | B-spline | TT rank 5 | TT rank 10 | TT rank 15 |
|---|---:|---:|---:|---:|
| Rank of the surface | 20 | 5 | 10 | 15 |
| M0 B-band flux at phase 0 | 36.41 | 35.54 (−2.4%) | 36.10 (−0.9%) | 36.03 (−1.0%) |
| M1 / M0 B-band flux at phase 0 | 0.23% | 1.51% | −0.46% | −0.31% |
| M0 largest absolute value on the grid | 0.523 | 0.510 | 0.516 | 0.517 |
| … at phase | −1 d | −1 d | −1 d | −1 d |
| … at wavelength | 4,090 Å | 4,090 Å | 4,090 Å | 4,090 Å |
| M0 B-band light-curve peak (top-hat) | −1 d | −1 d | −1 d | −1 d |
| M1 largest absolute value on the grid | 0.089 | −0.092 | −0.081 | −0.120 |
| … at phase | −5 d | 27 d | 29 d | 29 d |
| … at wavelength | 3,070 Å | 11,000 Å | 2,490 Å | 2,480 Å |
| B-spline M1 at that point | 0.089 | −0.00001 | −0.0017 | −0.0019 |
| M0 points below −1% of M0 peak | 572 | 2,786 | 2,883 | 3,464 |
| M1 points below −1% of M0 peak | 2,698 | 4,633 | 5,914 | 6,774 |
| M0 wavelength roughness | 1.26e-3 | 1.26e-3 | 1.34e-3 | 1.39e-3 |
| M1 wavelength roughness | 2.56e-3 | 2.71e-3 | 3.75e-3 | 4.57e-3 |
| M0 at phase 0, rms relative difference over 3,500–8,000 Å | — | 2.4% | 0.8% | 0.9% |

The next table shows how much TT differs from B-spline. Each entry is the rms of the difference, relative to the rms of the B-spline surface in that range.

| Range | M0, rank 5 | M0, rank 10 | M0, rank 15 | M1, rank 5 | M1, rank 10 | M1, rank 15 |
|---|---:|---:|---:|---:|---:|---:|
| Whole grid | 0.17 | 0.13 | 0.14 | 0.81 | 0.77 | 0.93 |
| −20 to −10 d | 0.27 | 0.29 | 0.35 | 0.67 | 0.77 | 0.74 |
| −10 to +10 d | 0.15 | 0.10 | 0.10 | 0.55 | 0.48 | 0.55 |
| +10 to +50 d | 0.22 | 0.20 | 0.25 | 1.17 | 1.08 | 1.39 |
| 2,000–3,000 Å | 0.47 | 0.56 | 0.68 | 1.76 | 2.33 | 3.68 |
| 3,000–4,000 Å | 0.06 | 0.05 | 0.07 | 0.47 | 0.42 | 0.52 |
| 4,000–7,000 Å | 0.03 | 0.01 | 0.01 | 0.27 | 0.15 | 0.11 |
| 7,000–9,000 Å | 0.06 | 0.06 | 0.06 | 0.55 | 0.49 | 0.57 |
| 9,000–11,000 Å | 2.22 | 1.45 | 1.59 | 26.9 | 23.0 | 17.4 |

Notable features:

- **M0 near peak and in the optical matches B-spline.** In all TT runs M0's largest value is at −1 d, 4,090 Å, as for B-spline, and only 1–2.5% lower. Its B-band light curve also peaks at −1 d. Between 3,000 and 9,000 Å, M0 differs from B-spline by 1–7% rms. At phase 0 over 3,500–8,000 Å the difference is 2.4% at rank 5 and 0.8–0.9% at ranks 10 and 15.
- **The red end and UV are unconstrained.** Above 9,000 Å and below 3,000 Å, where there are few data, TT departs strongly from B-spline: by 1.5–2.2× for M0 and 17–27× for M1 at the red end, and by 0.5–0.7× for M0 and 1.8–3.7× for M1 in the UV. M1's largest absolute value is negative in every TT run and sits where B-spline's M1 is almost zero: at the red edge (11,000 Å, 27 d) at rank 5, and in the UV near 2,480 Å at 29 d at ranks 10 and 15. At rank 15 it is 1.3× B-spline's M1 maximum.
- **The B-band normalization is not fixed.** M0's B-band flux at peak is 0.9–2.4% below B-spline's. M1 carries between −0.5% and +1.5% of M0's B-band flux at peak, against 0.23% for B-spline. Nothing holds either value, because `fixbbandfluxes` is skipped, `m0prior` and `m1prior` are off and the final rescaling is skipped.
- **More negative flux, and M1 rougher.** TT has 4.9–6.1× as many significantly negative M0 points as B-spline, and 1.7–2.5× as many M1 points. M0's roughness is close to B-spline's (equal at rank 5, +6% at rank 10, +10% at rank 15). M1's grows with rank: +6%, +46% and +79% over B-spline.

**Effect of rank:**
- **What improves.** From rank 5 to 10, the M0 spectrum at peak moves much closer to B-spline (2.4% to 0.8%), and so do the per-SN parameters and the B-band normalization. Rank 15 changes these little or moves slightly back. The color law moves closer at every step. The red end also moves closer from rank 5 to 10 (M0 2.22 to 1.45, M1 26.9 to 23.0), though it stays far from B-spline.
- **What gets worse.** The UV and early phases move further from B-spline with every step in rank (M0 below 3,000 Å: 0.47, 0.56, 0.68; M1: 1.76, 2.33, 3.68). Negative-flux counts and M1's roughness grow steadily with rank.
- Without regularization, extra rank improves the well-constrained optical region up to rank 10. Beyond that it mostly adds structure in the UV, at early phases and in M1. M0 is close to B-spline in the optical at ranks 10 and 15. M1, the UV and the red end are not close at any rank.

M0 and M1 are not unique on their own: part of M1 can move into M0 if x1 shifts to compensate. Some of the component-level differences may therefore be this degeneracy rather than differences in the model flux. The red-end and UV divergence of M1 and the B-band offsets are each large enough to matter regardless.

### Timing

Times come from the timestamps in each run's `testing.log`. All runs used the same laptop, one at a time.

B-spline was run twice with the same configuration. Both runs took exactly the same number of iterations and function evaluations, so the difference between their times is run-to-run noise. Run 2 was 7.6% slower overall: setup took 37 s longer, and the optimizer 7% longer. Differences smaller than about 8% are therefore within the noise.

**Whole run**

| Phase | B-spline run 1 | B-spline run 2 | TT rank 5 | TT rank 10 | TT rank 15 |
|---|---:|---:|---:|---:|---:|
| Reading data files | 69.2 s | 71.6 s | 68.7 s | 71.3 s | 77.1 s |
| Cuts, batching and cached quantities | 42.0 s | 69.8 s | 44.9 s | 43.6 s | 43.1 s |
| Initial chi² (includes compiling) | 41.1 s | 47.9 s | 41.8 s | 43.0 s | 43.4 s |
| **Setup total** | **152.4 s** | **189.3 s** | **155.4 s** | **158.0 s** | **163.7 s** |
| Optimizer, from initial to final chi² | 478.0 s | 512.5 s | 471.5 s | 422.7 s | 397.0 s |
| Final chi² breakdown and rescaling check | 29.1 s | 28.5 s | 21.7 s | 21.9 s | 21.3 s |
| Final log-likelihood and writing output | 186.8 s | 180.1 s | 177.5 s | 169.4 s | 175.5 s |
| **Total** | **846.3 s (14.1 min)** | **910.5 s (15.2 min)** | **826.0 s (13.8 min)** | **772.0 s (12.9 min)** | **757.5 s (12.6 min)** |
| Relative to B-spline run 1 / run 2 | — | +7.6% / — | −2.4% / −9.3% | −8.8% / −15.2% | −10.5% / −16.8% |

**Optimizer stages**

Iterations and function evaluations were identical in the two B-spline runs, so those columns list B-spline once. The time column lists both B-spline runs.

| Stage | Parameters (B-spline / r5 / r10 / r15) | Iterations (B-spline / r5 / r10 / r15) | Function evaluations (B-spline / r5 / r10 / r15) | Time (B-spline run 1 / run 2 / r5 / r10 / r15) |
|---|---|---|---|---|
| SN parameter fit | 4,388 / 4,388 / 4,388 / 4,388 | 99 / 99 / 99 / 99 | 615 / 616 / 613 / 613 | 131.0 / 152.4 / 128.5 / 130.0 / 127.3 s |
| Flux-model burn-in | 13,048 / 9,468 / 10,928 / 12,388 | 99 / 99 / 99 / 99 | 1,204 / 1,205 / 1,189 / 1,187 | 40.3 / 40.8 / 40.2 / 39.0 / 39.9 s |
| All-parameter fit | 13,510 / 9,930 / 11,390 / 12,850 | 509 / 490 / 494 / 289 | 4,376 / 4,233 / 4,202 / 3,007 | 201.3 / 212.5 / 199.0 / 196.3 / 113.9 s |
| Color-scatter fit | 1,533 / 1,533 / 1,533 / 1,533 | 249 / 224 / 120 / 251 | 5,849 / 5,577 / 4,940 / 4,489 | 97.4 / 97.8 / 95.8 / 48.9 / 107.9 s |
| **Total** | | **956 / 912 / 812 / 738** | **12,044 / 11,631 / 10,944 / 9,296** | **470.0 / 503.6 / 463.5 / 414.3 / 389.1 s** |

The SN parameter stage includes the first, compiling iteration. That took 88.5 s and 108.2 s for the two B-spline runs, and 86.7 s, 86.6 s and 82.9 s at ranks 5, 10 and 15.

**Time per iteration, not counting the first iteration**

| Stage | B-spline run 1 | B-spline run 2 | TT rank 5 | TT rank 10 | TT rank 15 |
|---|---:|---:|---:|---:|---:|
| SN parameter fit | 0.43 s | 0.45 s | 0.42 s | 0.44 s | 0.45 s |
| Flux-model burn-in | 0.41 s | 0.41 s | 0.41 s | 0.39 s | 0.40 s |
| All-parameter fit | 0.40 s | 0.42 s | 0.41 s | 0.40 s | 0.39 s |
| Color-scatter fit | 0.39 s | 0.39 s | 0.43 s | 0.41 s | 0.43 s |

Each iteration includes a backtracking line search of about 5–40 function evaluations. The number of evaluations per iteration varies between stages and runs, so time per function evaluation is not a stable measure. The logs' `First iteration took` lines (about 0.1 s) time only the first step of a stage and are not a per-iteration cost.

**What the timing shows**

- **Same cost per iteration.** An iteration costs 0.39–0.45 s in every stage for all four models. That spread is the same as between the two identical B-spline runs.
  - The TT cores are multiplied out to the full 2,520 B-spline coefficients per component before every model evaluation.
  - The data side (the photometric and spectroscopic model evaluation and its gradient) is unchanged and dominates the cost.
  - Having 660–3,600 fewer parameters therefore saves no time per step.
- **Run-to-run noise is about 8%.** The two identical B-spline runs differ by 7.6% in total time. Most of that is setup: cached quantities took 44 s against 26 s, and the first, compiling iteration took 108 s against 89 s. The optimizer stages differ by 7%.
- **Run times are set by iteration counts.** Because the optimizer is deterministic, iteration-count differences are real rather than noise.
  - **Rank 5:** its 2.4% saving is within the noise.
  - **Rank 10:** its color-scatter stage needs 120 iterations instead of 224–251, saving about 48 s.
  - **Rank 15:** its all-parameter fit converges in 289 iterations instead of 490–509, saving about 85 s.

  These savings come from where the optimizer stops, not from TT being cheaper per step. They don't follow a trend with rank.
- **Output.** Writing output costs about 3 minutes in every run. Most of it is per-SN output after the final log-likelihood.

### Log messages

- The rank-5 TT log has 49 `Uninitialized learning rates` warnings, naming `specx0_1992A_15` and `specx0_1992A_17`. The B-spline, rank-10 and rank-15 logs each have only 2 such warnings, naming `specx0_1992A_15`, `specx0_1992A_18` and `specx0_CSS160428_0`. So the many repeats are not a general feature of TT. The cause has not been investigated.
- All logs have the same `Possible conflict in index mapping` warnings and an XLA constant-folding alarm (about 1 s of compile time).

## Conclusions

1. **The TT path works end to end on the full sample.** TT training at ranks 5, 10 and 15 runs on the full Pantheon+ training set on a 4 GB laptop GPU in 12.6–13.8 minutes, against 14.1–15.2 minutes for B-spline. That is with 71%, 42% and 13% fewer surface parameters.
2. **chi² does not rank the models.** Most of TT's lower total chi² comes from regularization terms that are zero under TT. The data chi² does not improve with rank (rank 5 lowest, rank 10 highest), even though each higher rank includes every lower-rank surface, so the optimizer's end point varies with rank. The log-likelihood improves steadily with rank, in a different order from chi².
3. **Where the data constrain it, TT M0 matches B-spline, and higher rank helps up to rank 10.**
   - In every TT run M0 peaks at −1 d, 4,090 Å, as for B-spline. Its B-band light curve also peaks at −1 d.
   - The M0 spectrum at peak (3,500–8,000 Å) differs from B-spline by 2.4% at rank 5 and 0.8–0.9% at ranks 10 and 15. The color law moves closer at every rank.
   - The per-SN parameters move much closer from rank 5 to 10: the x0 scatter drops from 0.020 to 0.008 mag, and the x1 rms difference from 0.20 to 0.09.
   - At rank 15 they stay at about that level (0.010 mag; 0.11), but a different set of SNe become x1 outliers.
4. **Without regularization, the weakly constrained regions are not usable.** M1 differs from B-spline by 17–27× above 9,000 Å and by 1.8–3.7× below 3,000 Å, and its largest absolute value lies where B-spline's M1 is almost zero. TT has 5–6× as many negative M0 points as B-spline. The UV, early phases, negative flux and M1's roughness get worse with every step in rank. The red end improves from rank 5 to 10 but stays far from B-spline.
5. **Color is robust.** The color law and per-SN c change very little at any rank.
6. **No speed gain from TT itself.** An iteration costs the same with TT. Shorter run times at ranks 10 and 15 come from individual optimizer stages converging in fewer iterations, not from cheaper steps, and don't follow a trend with rank. A real speed-up would need the TT cores contracted directly in the model evaluation, without expanding to B-spline coefficients.

## Next steps

1. **Implement regularization for TT.** The rank sweep shows this is needed before more rank is useful: without it, each step in rank adds structure in the UV, at early phases and in M1. The cores are already expanded to B-spline coefficients, so the existing regularization can act on the expanded coefficients. The design and implementation plan is in `TT_REGULARIZATION.md`.
2. **Enable the normalization priors.** Turn on `m0prior` and `m1prior`, which already handle TT. This replaces the skipped `fixbbandfluxes` constraint.
3. **Repeat the rank sweep, once regularization is in place.** A truncated SVD of the trained B-spline templates gives these rms errors:

   | Rank | M0 rms error | M1 rms error |
   |---|---:|---:|
   | 5 | 3% | 21% |
   | 10 | 0.9% | 6% |
   | 15 | 0.25% | 1.7% |

   Rank 5 cannot represent the B-spline M1. Ranks 10–15 should, once regularization keeps the extra freedom out of regions with few data. Rank 15 still has fewer parameters per component than B-spline: 2,190 vs 2,520.
4. **Check the optimizer's end point.** Repeating a run gives the same result, as the two B-spline runs show. To test whether higher ranks stop at worse points, start rank 10 from the rank-5 solution (rank-5 cores padded with zeros). Check whether its data chi² ends at or below rank 5's.
5. **Final definitions for TT.** Rescale the expanded surfaces so that the output follows SALT conventions, then compare x0 and the templates directly.
6. **Validation.** Run validation (light-curve fits and held-out SNe) on all models before drawing conclusions about accuracy.
7. **Investigate the warnings.** Find out why the rank-5 run logged so many `Uninitialized learning rates` warnings.
