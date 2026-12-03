# Full Pantheon+ training: CPU vs GPU

Date: 2026-12-02. Branch: `fix/laptop_oom`.

## Setup

Both runs used `saltshaker-latest-training/traingradient.conf` with no changes. It covers all 1083 SNe that were read in; 1061 remain after cuts, with 61,196 photometric points, 173,563 spectroscopic points, 4,610 light curves and 1,205 spectra. Both runs computed errors from the approximate Hessian (`errors_from_hessianapprox = True`).

| | CPU run | GPU run |
|---|---|---|
| Output directory | `output_full_bspline/` | `output_full_gpu/` |
| Started | 14:37 | 20:56 |
| Commit | `64475afb` (Hessian chunk sizing only) | `79733830` (current branch head) |
| JAX platform | CPU (default) | `SALTSHAKER_JAX_PLATFORM=gpu`, GTX 1650 Ti (4 GB) |

GPU command, run from `saltshaker-latest-training/`:

```bash
SALTSHAKER_JAX_PLATFORM=gpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
  trainsalt -c traingradient.conf --skip_validation --outputdir output_full_gpu \
  2>&1 | tee output_full_gpu.log
```

The CPU run used the same command without the two environment variables, with `--outputdir output_full_bspline`. It ran before the B-spline edge fix (`0a0f7bf6`) and the cache-clearing commit (`69663214`). The cache clearing does not change the numbers. The edge fix changes only the template grid edges; see below.

## Results

### Logged values

Both logs show exactly the same values:

| Quantity | Value |
|---|---|
| Initial chi2 | 10,941,252.78 |
| Final chi2 | 85,561.99 |
| Photometric chi2/dof | 1.1 (80.40% of total) |
| Spectroscopic chi2/dof | 0.1 (17.59%) |
| Prior chi2/dof | 0.0 (0.01%) |
| Dyadic regularization chi2/dof | 0.0 (0.02%) |
| Phase regularization chi2/dof | 0.1 (1.60%) |
| Wave regularization chi2/dof | 0.0 (0.38%) |
| Final loglike | −33202.26 |
| Number of parameters | 13,515 |

### Output files

Each file was compared number by number (script: `compare_outputs.py`).

| File | Max difference (relative to the file's largest value) |
|---|---|
| `salt3_parameters.dat` | 2e-16 |
| `salt3_parameters_unscaled.dat` | 1.5e-24 |
| `salt3_color_correction.dat` | 3.4e-14 |
| `salt3_color_dispersion.dat` | 2e-20 |
| `salt3_lc_variance_0.dat`, `_1.dat` | 2.4e-15 |
| `salt3_lc_covariance_01.dat` | 8.6e-16 |
| `salt3_lc_model_variance_0.dat`, `_1.dat`, `salt3_lc_model_covariance_01.dat` | 1e-23 |
| `salt3_lc_dispersion_scaling.dat`, `salt3_loglikes.npy`, `salt3_mcmcchain.npy` | byte-identical |
| `salt3_template_0.dat`, `salt3_template_1.dat`, inside the edges | 2e-16 absolute |
| `salt3_template_0.dat`, `salt3_template_1.dat`, edges | differ (see below) |

**Template edges.** 1,871 grid points differ: the 11000 Å column and the 49 and 50 day rows. The CPU run has 0 at all 1,871 of them, and the GPU run has 0 at none. This is the `jax_bisplev` edge bug in the older CPU run, fixed by `0a0f7bf6`. It is not a CPU/GPU difference.

`SALT3.INFO` and `salt3train_snparams.txt` have a different layout in the two runs, so they could not be compared number by number. The SN order in `salt3train_snparams.txt` changes from run to run because the SNe are shuffled before precomputation.

### Run time

Times come from the log timestamps.

| Stage | CPU | GPU |
|---|---|---|
| Reading data, cuts and precomputation | 2.3 min | 2.6 min |
| First optimizer iteration (mostly compiling) | 72 s | 101 s |
| Later iterations | 0.6–1.2 s each | 0.08–0.11 s each |
| Fit, from initial to final chi2 | 16.1 min | 8.1 min |
| Hessian Jacobian (383,226 × 5,040) | 18.8 min | 6.5 min |
| Writing output | 3.0 min | 2.9 min |
| **Total** | **41.2 min** | **21.5 min** |

Hessian chunk sizing, as logged:

- CPU: 3 columns per chunk (0.59 GB per column, 4.3 GB available)
- GPU: 4 columns per chunk (0.27 GB per column, 2.3 GB free on the device)

## Notes

- Both logs have the same warnings, and none of them affect the results.
  - `Possible conflict in index mapping …`
  - `Uninitialized learning rates: specx0_1992A_15, specx0_1992A_18, specx0_CSS160428_0`
  - `Optimizer encountered iteration limit` during the SN-parameter and burn-in stages, which have fixed iteration limits. The final "Fitting all parameters" stage reports `Convergence achieved`.
- The GPU log also has an XLA warning, `Constant folding an instruction is taking > 1s` (`datamodels.py:932`). It costs about 1 s of compile time and is part of why the first GPU iteration is slower.
- Peak host RAM was not measured in these two runs. An earlier GPU test peaked at about 9.1 GB during the first iteration's compile.
- Neither run is compared with `main` here. Shorter, 3-iteration runs on `main` gave identical chi2 and byte-identical output files (see the PR draft).
