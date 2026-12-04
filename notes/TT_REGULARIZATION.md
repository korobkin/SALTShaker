# Regularization for TT surfaces: design and implementation plan

Date: 2026-12-03, updated 2026-12-04. Branch: `tt-regularization`. Status: step 0 (TT template output) and steps 1–6 (regularization code, docs and tests) done, in commits `faa1ca03` and `822b3117`. Validation runs at ranks 5, 10 and 15 done with the B-spline weights; see **Validation results**. Regularization works; 4 of 5 success criteria met, and the per-SN criterion is narrowly missed.

Related: `BSPLINE_VS_TT.md` (B-spline vs TT ranks 5, 10 and 15, with and without regularization).

## Summary

- TT surfaces are trained with no smoothness regularization. The cause is a single condition in `saltresids.py` that builds the regularization matrices empty under TT.
- The existing B-spline regularization can be reused unchanged by applying it to the B-spline coefficients that TT already expands to. This takes about 30–50 lines in `saltresids.py`, plus tests.
- **Step 0, done: fix the template output first.** For TT, the templates written to `salt3_template_*.dat` were not the trained model. This bug affects every TT comparison made before the fix, and it had to be fixed before the effect of regularization can be measured.
- The main work after the code is tuning the weights and validating with training runs, about 13 min each on the GPU.
- **Result (2026-12-04):** with the B-spline weights unchanged, regularization fixes the UV, the red end, negative flux and M1 roughness at every rank, and the surfaces now approach B-spline as the rank grows. The data chi² is lower than without regularization. The per-SN parameters are about as close to B-spline as before, not closer. The optical spectrum at peak is slightly further from B-spline, and the prior chi² grows from about 25 to 117–236. No weight scan was needed.

## Step 0 (prerequisite): TT templates are written from the wrong surface — DONE

**Done on 2026-12-03** on branch `tt-regularization`; see "Fix" below for what changed. TT output directories written before the fix contain the wrong templates, but their `salt3_parameters.dat` files are correct. For `output_tt_gpu`, `output_tt_gpu_r10` and `output_tt_gpu_r15`, the templates were rebuilt from the parameters with the fixed `SALTModel` (script `rebuild_tt_templates.py` in the session scratchpad). The old files are kept as `salt3_template_*.dat.interp_bug`.

### What is wrong

The two code paths read the TT core product `C = core_phase @ core_wave` (20 × 126) differently:

| Code path | How `C` is used |
|---|---|
| Training: `datamodels.correctedcomponents` → `_expand_tt_components_impl`, also `priors._expand_m0/_expand_m1` | As **B-spline coefficients** on `phaseknotloc` × `waveknotloc`, exactly like the B-spline model |
| Output: `saltresids.SALTModel` (`saltresids.py:2280`) → `tt_surface_on_grid` | As **surface values** at the knot-interval centres, interpolated with `scipy.interpolate.RectBivariateSpline` |

B-spline coefficients are not values of the surface, so the written templates differ from the model the likelihood was fitted with. The difference is worst near the clamped ends of the knot vectors. The phase knots are `[-20, -20, -20, -20, -7.8, -4.8, …, 34.8, 37.8, 49, 49, 49, 49]`, so the "centres" near the ends are unevenly spaced and do not lie where the coefficients have their influence.

`SALTModel` is used for `salt3_template_*.dat`, for the bootstrap surfaces (`TrainSALT.py:1065`), and in the TT-skipped final-definition and error-propagation steps. Per-SN parameters, chi², color law and color scatter are not affected, because they come from the training path.

### Evidence

Script: `tt_output_check.py` and `tt_trained_metrics.py` in the session scratchpad. They use the exact knot vectors returned by `init_salt2` with the run's options.

- The written TT templates equal `RectBivariateSpline(centres, C)` to 1e-14: the output path is as described above.
- The B-spline run's written template equals `bisplev(knots, parameters)` to 3e-16, which validates the reconstruction method.
- The trained TT surfaces, from `salt3_parameters.dat` with `bisplev` on the real knots, differ substantially from the written files:

| M0 | B-spline | TT r5 trained | TT r5 file | TT r10 trained | TT r10 file | TT r15 trained | TT r15 file |
|---|---|---|---|---|---|---|---|
| Largest value | 0.523 | 0.510 | 0.764 | 0.516 | 0.816 | 0.517 | 0.831 |
| … at phase | −1 d | −1 d | −6 d | −1 d | −7 d | −1 d | −7 d |
| … at wavelength | 4,090 Å | 4,090 Å | 3,590 Å | 4,090 Å | 3,890 Å | 4,090 Å | 3,890 Å |
| B-band (top-hat 3,900–4,900 Å) peak | −1 d | −1 d | −6 d | −1 d | −6 d | −1 d | −6 d |
| B(−6 d) / B(0) | 0.792 | 0.799 | 1.317 | 0.796 | 1.305 | 0.796 | 1.318 |

The pre-maximum "bump" at −6 d and the inflated M0 maxima reported in `BSPLINE_VS_TT.md` therefore come from the output code, not from training. The trained TT M0 peaks where the B-spline M0 does.

### Fix (done)

`SALTModel` now expands the cores to coefficients, as training does, and evaluates them with the same `bisplev` call as the B-spline branch:

```python
if getattr(self, 'surface_type', 'bspline') == 'tt':
    core_phase, core_wave, core_mass = params_to_tt_cores(
        np.asarray(comppars), self.tt_core_sizes[i])
    if core_mass is not None and self.tt_mass_knots is not None:
        core_phase = core_phase @ np.asarray(_interp_mass_core(
            core_mass, 10.0, jnp.asarray(self.tt_mass_knots)))
    comppars = (core_phase @ core_wave).ravel()        # same expansion as training
# then the usual B-spline branch: bisplev(phase, wave, (phaseknotloc, waveknotloc, comppars, ...))
```

- **TT mass axis** (`tt_mass_bins > 0`): the output surface is the one at host log-mass 10, the value training gives SNe without a mass. The old output code ignored the mass core.
- **Removed:** `tt_surface_on_grid` (no callers left) with its `RectBivariateSpline` import, and `tt_phase_centers`/`tt_wave_centers` in `_setup_tt_surfaces`.
- **Test:** `test_tt_saltmodel_matches_training_expansion` in `saltshaker/tests/test_tt_training.py`. It checks that `SALTModel` under TT equals scipy's `bisplev` of the coefficients from training's `_expand_tt_components_impl`, with and without a mass axis, on clamped knot vectors.
- **Checks:** run on the saved parameters of TT ranks 5, 10 and 15, the fixed `SALTModel` gives M0's largest value as 0.510, 0.516 and 0.517 at −1 d and 4,090 Å, with the B-band peak at −1 d. This matches the trained-surface column of the table above. Plain `pytest` from the repository root: 122 passed.

### What still holds after the fix

From the trained surfaces, without regularization, relative to B-spline:

| | B-spline | TT r5 | TT r10 | TT r15 |
|---|---|---|---|---|
| M0 rms difference / rms, whole grid | — | 0.17 | 0.13 | 0.14 |
| … below 3,000 Å | — | 0.47 | 0.56 | 0.68 |
| … above 9,000 Å | — | 2.22 | 1.45 | 1.59 |
| M1 rms difference / rms, whole grid | — | 0.81 | 0.77 | 0.93 |
| … above 9,000 Å | — | 26.9 | 23.0 | 17.4 |
| M0 points below −1% of M0 peak | 572 | 2,786 | 2,883 | 3,464 |
| M1 points below −1% of M0 peak | 2,698 | 4,633 | 5,914 | 6,774 |
| M0 wavelength roughness (2nd difference rms / M0 peak) | 1.26e-3 | 1.26e-3 | 1.34e-3 | 1.39e-3 |
| M1 wavelength roughness | 4.4e-4 | 4.6e-4 | 6.4e-4 | 7.8e-4 |
| M1/M0 B-band flux at phase 0 | 0.23% | 1.51% | −0.46% | −0.31% |

Grid: phases −20 to 50 d in 1-day steps, wavelengths 2,000–11,000 Å in 10 Å steps (the output grid).

The optical spectrum near peak agrees well. The red end, the UV, negative flux and M1 roughness are worse than B-spline and get worse with rank. These are the regions with few data, which is where regularization acts, so it is still the right next step.

## Why regularization is zero now

`saltresids.py:591–609` builds four sparse matrices: the surface and its phase, wavelength and mixed derivatives, evaluated at the regularization points. The dyadic, phase-gradient and wave-gradient penalties are these matrices times the component coefficients. Under TT the condition at line 594 makes all four matrices empty:

```python
if self.bsorder == 0 or getattr(self, 'surface_type', 'bspline') == 'tt':
    values, indices = np.zeros(0), np.zeros((0, 3), dtype=int)
```

The comment there says the regularization "is applied directly to TT cores". No such code exists. Nothing else turns it off: `regularize = True` is passed through, `updateEffectivePoints` computes `neff` normally, and the penalty functions are called. They just return zeros.

The matrices are also sized with `self.im0.size` columns. That equals the number of B-spline coefficients (2,520) for B-spline, but under TT it is the number of core parameters (r × 146). The zero-size matrices hide the mismatch.

## Design

### Regularize the expanded surface, not the cores

Training already expands each TT component to the full 20 × 126 B-spline coefficient matrix before every model evaluation (`core_phase @ core_wave`, optionally with the mass core in between). The proposal is to apply the existing regularization to those expanded coefficients, so the penalty is a function of the surface only.

Reasons:

1. **It is well defined.** The cores are not unique: `core_phase @ A` and `A⁻¹ @ core_wave` give the same surface for any invertible r × r matrix `A`. A penalty on the cores, such as smoothness of the columns of `core_phase`, would depend on this arbitrary choice. It would also push the optimizer along directions that do not change the model at all. A penalty on the surface has neither problem.
2. **It is the same penalty as for B-spline.** With the same weights, TT and B-spline runs minimize the same objective, and TT only restricts the space of surfaces. This makes B-spline vs TT comparisons meaningful.
3. **It reuses tested code.** The derivative matrices, the `neff` weighting, `clippedflux` scaling, `waveregularizationreweighting`, `relativeregularizationweights` and the suppressed-regularization path all work unchanged.
4. **The cost is small.** The expansion is a 20 × r by r × 126 matrix product. The sparse matrix products are the same ones the B-spline run already does every iteration.

### Alternatives considered

- **Penalize the cores directly**, for example with second differences of `core_phase` columns and `core_wave` rows. It is cheaper, but ill-defined unless the gauge is fixed first, for example with an orthonormal `core_wave`. It also does not penalize the surface's mixed (dyadic) term. It could still serve as an extra, weak penalty to stop the cores' norms from drifting.
- **Regularize the evaluated surface on the output grid** (as the old `fourierRegularization` sketch does). It needs a dense evaluation each iteration and a different `neff` mapping. There is no benefit over the coefficient-space version.

## Implementation steps

All in `saltshaker/training/saltresids.py` unless noted.

**Steps 1–6 done on 2026-12-03**, as planned below, with these details:

- **Steps 1–4.** The four matrices are built for TT with `n_bspline_coeffs` columns. `componentcoeffs(x)` expands the cores. The three penalty functions call it once each and pass the result on to `regularizedsurfaces(x, coeffs)`. The misleading comment is replaced.
- **Mass axis.** `SALTResids.__init__` raises `NotImplementedError` for `tt_mass_bins > 0` with `regularize = True`. Such runs previously trained silently without regularization; they now need `regularize = False`.
- **`priors.py:208`** stores `componentderiv` as `__componentderivs__`, but nothing reads it. No change was needed.
- **Step 5.** `docs/tt_surfaces.rst` has a new "Regularization" paragraph and a note in the mass-axis example. No new options.
- **Step 6.** New `saltshaker/tests/test_tt_regularization.py`, 6 tests, about 25 s. It builds real `SALTResids` objects from `testdata/`: B-spline, and TT at full rank (r = 20). The tests check that:
  - the matrix shapes are right and the matrices are non-empty;
  - the TT penalties equal the B-spline penalties of the expanded surface;
  - the penalties are unchanged when the cores are replaced by an equivalent pair;
  - the gradient matches finite differences;
  - the mass-axis case is refused.

  Five of the six fail on the old code; the core-replacement test passes there only because all penalties were zero.
- **The B-spline and TT starting points differ.** The B-spline start replaces negative M0 coefficients with 1e-4 (`TrainSALT.py:751`), and the TT start does not (156 of 5,040 coefficients on `testdata/`). The full-rank test allows for this. It is not related to regularization.
- **Checks.** Plain `pytest`: 128 passed. On `testdata/`, the B-spline regularization residuals and their gradient are bit-for-bit identical before and after the change.

### 1. Build the matrices for TT

At line 594, drop the TT condition and size the matrices by the number of B-spline coefficients:

```python
ncoeffs = self.n_bspline_coeffs if self.surface_type == 'tt' else self.im0.size
for dx, dy in [(0, 0), (1, 0), (0, 1), (1, 1)]:
    if self.bsorder == 0:
        values, indices = np.zeros(0), np.zeros((0, 3), dtype=int)
    else:
        values, indices = tensorproductnonzeros(...)   # unchanged
    ...
    regularizationDerivs.append(bcoofromnonzeros(..., (npoints, ncoeffs)))
```

`self.n_bspline_coeffs` is set in `_setup_tt_surfaces`, which runs at line 364, before this code.

`priors.py:208` keeps a reference to `componentderiv`. Check that no prior uses it with raw TT parameters. The TT-aware priors use their own matrices with `_expand_m0/_expand_m1`.

### 2. Add one expansion helper

```python
def componentcoeffs(self, x):
    """B-spline coefficients of each component, shape (n_components [+ host], n_bspline_coeffs)."""
    if self.surface_type != 'tt':
        return x[self.icomponents]
    out = []
    for idx, sizes in zip(self.icomponents, self.tt_core_sizes):
        core_phase, core_wave, core_mass = jax_params_to_tt_cores(x[idx], sizes)
        out.append((core_phase @ core_wave).ravel())
    return jnp.stack(out)
```

With a TT mass axis, the surface depends on host mass. The natural choice mirrors `regularizedsurfaces` for the host-mass correction: regularize the surface at every mass knot, `core_phase @ core_mass[:, k, :] @ core_wave` for each `k`. This can come later. For now, raise `NotImplementedError` for `tt_mass_bins > 0` with regularization on, rather than regularizing silently at one mass.

Later, the same helper can replace `_expand_m0/_expand_m1` in `priors.py` and `_expand_tt_components_impl` in `datamodels.py`, giving a single expansion.

### 3. Use the helper in the penalties

Replace `x[self.icomponents]` with `self.componentcoeffs(x)` in:

- `regularizedsurfaces` (line 2592)
- `dyadicRegularization` (line 2619)
- `phaseGradientRegularization` (line 2668)
- `waveGradientRegularization` (line 2712)

These are the only reads of raw component parameters in the regularization path. Compute the expansion once per call. If profiling shows it matters, the three penalty functions could share one expansion.

### 4. Remove the misleading comment

Replace the comment at line 592 with a short note saying that TT is regularized through its expanded B-spline coefficients.

### 5. Config and docs

No new options are needed for the first version. The existing weights apply.

- `docs/tt_surfaces.rst`: state that the B-spline regularization applies to TT surfaces and that the weights may need retuning.
- If separate TT weights turn out to be necessary (see below), add `tt_regularization_scale`, a single multiplier on all three weights. Register it in `configparsing.py`, add a default of 1 in `training.conf`, and document it, as `CLAUDE.md` requires.

### 6. Tests

In `saltshaker/tests/test_tt_training.py` or a new file:

- **Equivalence at full rank.** Initialize TT cores from a B-spline surface at full rank (r = 20, exact SVD). The three regularization residual vectors must equal those of the B-spline model to rounding.
- **Gauge invariance.** Replacing `core_phase → core_phase @ A`, `core_wave → A⁻¹ @ core_wave` with a random well-conditioned `A` leaves the residuals unchanged.
- **Gradient.** `jax.grad` of the summed squared residuals with respect to TT parameters matches finite differences.
- **Shapes.** Matrix column counts equal `n_bspline_coeffs` under TT.
- **Not zero.** With `regularize = True` and TT, at least one regularization residual is non-zero for a non-trivial surface. This guards against the current silent zero.
- **Output (step 0, done).** `SALTModel` under TT equals `bisplev` of the expanded coefficients (`test_tt_saltmodel_matches_training_expansion`).

Also run `test_likelihood.py`, `test_colorlaw.py` and `test_specrecal.py`, as `CLAUDE.md` requires for likelihood changes. The B-spline path must stay byte-identical: under B-spline, `componentcoeffs(x)` is exactly `x[self.icomponents]`.

## Weights

`testing_modelspec.conf` currently sets:

| Option | `testing_modelspec.conf` | Package default (`training.conf`) |
|---|---|---|
| `regulargradientphase` | 1 | 1e4 |
| `regulargradientwave` | 40 | 1e5 |
| `regulardyad` | 2e6 | 1e4 |
| `regularizationScaleMethod` | `clippedflux` | — |

Points to consider:

- **Start with the same weights as the B-spline run.** The surface-space penalty means equal weights give the same objective, so the first comparison is like for like.
- **The dyadic term competes with rank.** It penalizes surfaces that are not locally of the form g(phase)·h(wave), which is a rank-1 shape. A rank-1 TT surface makes it exactly zero, and at rank 10–15 it pulls the surface back toward rank 1. With `regulardyad = 2e6` this may cancel most of the benefit of higher rank. Expect to scan `regulardyad` (for example 2e6, 2e5, 2e4) at a fixed rank.
- **Fewer parameters may need less smoothing.** TT already restricts the surface, so the same weights may over-smooth. Lower weights are the second thing to try if the data chi² gets noticeably worse than B-spline's.

**Outcome with the B-spline weights:**
- **The dyadic term did not dominate.** It ends at 8–17 of about 84,000, at or below B-spline's 17. Most of the regularization chi² is the phase term: 948, 556 and 513 at ranks 5, 10 and 15, against 1,369 for B-spline. Higher rank still improves the surfaces, so the dyadic term is not cancelling the extra rank.
- **There is no sign of over-smoothing.** The data chi² is below both B-spline and unregularized TT at every rank.
- **Possible reasons to tune later:** M1 in the UV (0.95–1.18× B-spline's rms) and M0 at early phases (0.22–0.32) are the largest remaining differences. A `regulardyad` scan at rank 15 would show whether they can come closer.

## Validation plan

All runs on the GPU with `errors_from_hessianapprox = False`, on the same data and configuration as the runs in `BSPLINE_VS_TT.md`. Step 0 is done, so runs made from now on write correct templates. For runs made before it, template comparisons have to be computed from the parameters (as `tt_trained_metrics.py` does).

1. **Rerun the unregularized TT ranks 5, 10, 15** only if step 0 changes anything besides the output. It should not: the parameters are unchanged, so the existing runs can be re-analysed from `salt3_parameters.dat`. **Not needed:** the templates were rebuilt from the parameters.
2. **Regularized TT, rank 10, with the B-spline weights.** Compare with B-spline and with unregularized rank 10. **Done** (`output_tt_gpu_r10_reg`).
3. **Scan `regulardyad`** at rank 10 if step 2 shows the dyadic term dominating the prior/regularization chi². **Not needed:** the dyadic term is 17 of 84,182.
4. **Ranks 5 and 15** with the chosen weights, to see whether the trend with rank changes sign. **Done** (`output_tt_gpu_r5_reg`, `output_tt_gpu_r15_reg`). The trend did change sign.

Metrics, compared with the B-spline run:

- Data chi² (photometric + spectroscopic), regularization chi² per term, final log-likelihood.
- Per-SN x0 ratio and scatter, x1 and c rms differences and correlations, outliers.
- Color law coefficients.
- Template metrics from the trained surfaces: the table above (rms differences by region, negative points, roughness, M1/M0 B-band at peak), plus the B-band peak phase as a sanity check.
- Time per iteration and total time.

Success criteria for a first version:

- Data chi² within about 1% of the unregularized TT run at the same rank.
- Red-end (> 9,000 Å) and UV (< 3,000 Å) differences from B-spline reduced substantially, and negative-point counts close to B-spline's.
- M1 roughness no longer increasing with rank.
- Per-SN parameters at least as close to B-spline as unregularized rank 10 (x0 scatter ≤ 0.008 mag, x1 rms ≤ 0.09).
- No change in time per iteration beyond the ~8% run-to-run noise.

## Validation results

Runs of 2026-12-03, all on the GPU with the B-spline weights (`regulargradientphase = 1`, `regulargradientwave = 40`, `regulardyad = 2e6`). Full tables are in `BSPLINE_VS_TT.md`.

### Against the success criteria

| Criterion | Rank 5 | Rank 10 | Rank 15 | Verdict |
|---|---|---|---|---|
| Data chi² within ~1% of unregularized TT at the same rank | 82,762 vs 83,168 (−0.5%) | 83,323 vs 84,016 (−0.8%) | 83,394 vs 83,512 (−0.1%) | **met**, lower at every rank |
| Red end (> 9,000 Å) much closer to B-spline: M0 / M1 rms difference | 0.22 / 0.64 (was 2.22 / 26.9) | 0.60 / 0.60 (was 1.45 / 23.0) | 0.59 / 0.73 (was 1.59 / 17.4) | **met** |
| UV (< 3,000 Å) much closer to B-spline: M0 / M1 | 0.17 / 0.95 (was 0.47 / 1.76) | 0.21 / 1.18 (was 0.56 / 2.33) | 0.21 / 1.04 (was 0.68 / 3.68) | **met** for M0; M1 is 2–3.5× closer but still about 1× B-spline's rms |
| Negative points close to B-spline (M0 572, M1 2,698) | 405 / 1,388 | 592 / 1,886 | 597 / 1,751 | **met** (was 2,786–3,464 / 4,633–6,774) |
| M1 roughness not increasing with rank (B-spline 2.56e-3) | 1.55e-3 | 1.91e-3 | 1.91e-3 | **mostly met**: rises 5 → 10, flat 10 → 15, all below B-spline (was 2.71, 3.75, 4.57e-3) |
| Per-SN at least as close as unregularized rank 10 (x0 scatter ≤ 0.008 mag, x1 rms ≤ 0.09) | 0.014 mag / 0.202 | 0.010 mag / 0.105 | 0.009 mag / 0.093 | **not met**, narrowly at rank 15; fewer outliers (\|Δx1\| > 1: 3, 1, 1 against 4, 2, 3) |
| Time per iteration unchanged | 0.40 s | 0.41 s | 0.41 s | **met** |

### What improved

- **The weakly constrained regions.** M1's red end went from 17–27× B-spline's rms to 0.6–0.7×. Negative flux and roughness are at or below B-spline's, for both components and at every rank.
- **The trend with rank reversed.** The whole-grid difference from B-spline now falls with rank: M0 0.060, 0.057, 0.054; M1 0.42, 0.40, 0.36. Without regularization it got worse with rank for M1 and in the UV and early phases.
- **The fit.** The data chi² is lower than without regularization at every rank, and 0.5–1.3% below B-spline's.
- **Per-SN stability across rank.** With regularization, ranks 10 and 15 share their only large x1 outlier (2009kq). Without it, the outliers changed from rank to rank. Regularized rank 15 is closer to B-spline than unregularized rank 15 (x0 scatter 0.009 vs 0.010 mag, x1 rms 0.093 vs 0.112).

### What did not improve, or got worse

- **Per-SN parameters at rank 10** are slightly further from B-spline than without regularization: x0 scatter 0.010 vs 0.008 mag, x1 rms 0.105 vs 0.086, c rms 0.0061 vs 0.0046. Rank 5 is about twice as far off either way.
- **The optical spectrum at peak** (phase 0, 3,500–8,000 Å) is slightly further from B-spline: 3.3%, 1.1% and 1.2% at ranks 5, 10 and 15, against 2.4%, 0.8% and 0.9%.
- **M1 in the UV** stays at about 1× B-spline's rms and does not improve with rank. **M0 at −20 to −10 d** is 0.22–0.32.
- **The prior chi²** is 117–236, against 17–25 without regularization and 9 for B-spline. Which prior grows has not been examined.
- **The optimizer's end point still varies with rank.** Rank 5 has the lowest total chi² (83,912), although ranks 10 and 15 can represent its surface.
- **Rank 5 is slow to converge:** 1,301 iterations in the all-parameter fit, 20.8 min in total, against 13.8–14.9 min at ranks 10 and 15.
- **The B-band normalization is unaffected,** as expected: M0 is 1.0–3.1% low at peak, with x0 compensating. It needs `m0prior`/`m1prior` or a TT version of `fixbbandfluxes`.

### Conclusion

Regularizing the expanded coefficients with the B-spline weights does what it was designed to do, without retuning and at no cost per iteration. Regularized rank 15 is the closest TT model to B-spline. The remaining differences (normalization, M1 in the UV, M0 at early phases, the per-SN scatter) are small enough that the next steps are the normalization priors and a full-rank (r = 20) consistency run, rather than more regularization work.

## Effort

| Task | Estimate |
|---|---|
| Step 0: output fix + test | done |
| Steps 1–4: code | done |
| Step 6: tests | done |
| Validation runs (4–8 runs × ~13 min) and analysis | done: 3 runs (ranks 5, 10, 15) |
| Weight tuning | not needed for a first version; optional `regulardyad` scan at rank 15 |

## Effect on `BSPLINE_VS_TT.md`

The template sections of `BSPLINE_VS_TT.md` were computed from the written template files. For TT those are affected by the step-0 bug: the maxima rows, the region tables, the negative-point and roughness counts, the phase-0 difference and the M1/M0 B-band ratios. **Done:** these sections were redone on 2026-12-03 from the rebuilt templates, and the conclusions were revised to match. The fit summary, chi² breakdown, per-SN parameters, color law and timing sections are not affected.

## Open questions

- Should the TT mass axis be regularized across mass (smoothness between mass knots) as well as within each knot's surface?
- Is a weak core-norm penalty needed to stop `core_phase` and `core_wave` from drifting to very different scales, which can slow rprop? This is worth checking in the logs of the first regularized run before adding anything.
- With regularization, the `fixbbandfluxes`, `fixinitialflux` and final-definition steps (all skipped under TT) become the next largest difference from the B-spline training. They can be done through the same expansion helper.
