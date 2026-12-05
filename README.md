# jax-penning-pic

Standalone JAX implementation of the Penning-discharge PIC scenario
(`SimulationCircleGyroNEW`), packaged so it can be moved into its own Git
repository without the full WarpX or C++ reference tree.

## What Is Included

- `jax_penning_pic/` - importable Python package with the simulation kernels.
- `jax_penning_pic/data/cross_sections/` - collision cross-section tables used
  by the default configuration.
- `data/cross_sections/` - the same tables in a convenient top-level location
  for manual inspection and resampling tools.
- `scripts/` - command-line entry points for running and plotting results.
- `tools/analysis/` - animation and comparison utilities for `phi`, `rho_e`,
  `rho_i`, and particle counters.
- `tools/collisions/` - collision-table resampling helper.
- `tests/` - focused numerical and regression tests.
- `examples/` - example configuration snapshot.

Generated outputs are written under `outputs/` by default and are ignored by
Git.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
```

For GPU runs, install the JAX wheel that matches your CUDA setup if the default
`jax`/`jaxlib` packages are not appropriate for your machine.

## Run A Short Smoke Simulation

```bash
python scripts/run_simulation_circle_gyro_new.py \
  --it-num 1000 \
  --field-dump-interval 1000 \
  --particle-sample-stride 1000 \
  --log-interval 100
```

Equivalent installed console command:

```bash
jax-penning-run --it-num 1000 --field-dump-interval 1000
```

Default outputs:

```text
outputs/simulation_circle_gyro_new/
  counters.csv
  metadata.json
  poisson.csv
  rho_e_*.txt
  rho_i_*.txt
  phi_*.txt
  fields_*.vtu
  fields.pvd
  particles_*.vtp
  particles.pvd
```

Every run starts with empty electron and ion pools. Particles enter through the
configured emission sources, and `--macro-particle-weight` controls how many
physical particles each macroparticle represents (default `1e7`).

Open `fields.pvd` in ParaView to inspect or animate the Cartesian field grid.
Particle output is disabled by default. Set `--particle-sample-stride N` to
write a deterministic sample of approximately one in every `N` live particles
at field-dump checkpoints (`1` writes all particles). The point data includes a
persistent `particle_id`, `species` (`0` electron, `1` ion), `slot_id`, and
`generation`. A reused pool slot receives a new ID.

Existing simulation output is never appended to silently. Use a fresh
`--output-dir`, or explicitly pass `--overwrite-output`; overwrite mode removes
only known simulation artifacts and preserves unrelated files.

## Ring spectra on the 70×70 grid

`bash sbatch_grid_70_ring.sh` submits the 5,000,000-step GPU simulation
and a CPU analysis job with an Slurm `afterok` dependency. Run it from the
login node with the JAX environment active. The simulation requests one GPU
and one CPU. The analysis requests one CPU and runs its numerical libraries
with one thread. The preset uses the
direct Poisson solver without density filtering, macroparticle weight
110482368, and empty pools with room for 200000 macroparticles per species.
It writes electron and ion density profiles on rings at 0.35, 0.5 and 0.65
anode radii every 1000 steps, with 128 angular samples per ring. The
simulation writes counters every 100 steps and full fields every 100000 steps.
The submission script prints the shared run directory and both job IDs.

- `bash sbatch_grid_70_ring.sh --smoke` checks both jobs with 2000 steps.
  This window is for checking the workflow.
- `bash sbatch_grid_70_ring.sh --alias-check` runs 2,000,000 steps with a
  200-step ring interval. Compare the overlapping frequency band of
  `spectra-fast/` and `spectra-stride-1000/`. Both use the same window and the
  second uses deliberate unfiltered decimation to reproduce sparse sampling.
  The analysis outside the shared band is available in the fast output.

To resubmit the default analysis for a finished run, use
`bash sbatch_ring_spectra.sh /path/to/run`. To redraw the maps from zero to
40 MHz on the cluster, pass the analyzer options to the same script:

```bash
bash sbatch_ring_spectra.sh /path/to/run --fmin-mhz 0 --fmax-mhz 40 --frequency-points 4001
```

Use the simulation directory containing `ring_complete.json`, `metadata.json`,
and `ring_*.npz`. The new CPU job writes a fresh `spectra-*` subdirectory.
The run path is printed in the Slurm output log.

To change the analysis window and run the analyzer directly on a compute node:

```bash
PYTHONPATH=. python scripts/analyze_ring_spectra.py /path/to/run --start-step 1500000
```

Choose the window using the particle counters and mode amplitudes. The default
MUSIC fit estimates up to three components per series and allows zero when
the eigenvalues provide no distinct signal subspace. For a varying series
with zero detected components, the map still shows a rank-one score for
inspection. It contributes no automatic peak markers. Use `--music-order` and
`--embedding-length` to check sensitivity. The default displayed range is
−10 to +10 MHz in scaled model time. The analysis prints a new output
directory containing the plots, `spectra.npz`, `peaks.csv`, possible 2:1
harmonic pairs and the settings in `analysis.json`. A stable peak must recur
when varying the embedding and order and in both halves of the selected
window. MUSIC uses a common color scale with a unit pseudospectrum baseline.
Use `--music-vmax-db` to adjust the same upper limit across the map.
The companion Hann FFT shows power
spectral density. In `spectra.npz`, `music_pseudospectrum` contains the raw
values and `music` retains the per-mode normalized values. Frequencies use the
`cos(m*theta - 2*pi*f*t)` convention, with azimuth increasing from +x toward +y.

Ring output is off by default in the simulation CLI. With
`--ring-dump-interval N`, `ring_*.npz` stores both densities (m⁻² in the scaled
2D model) with axes `(sample, radius, theta)`. Rows store the pre-push
deposition step and its model time in seconds. The first row at output
checkpoint `N` therefore has deposition step `N-1`. Analysis requires a
complete record, as indicated by `ring_complete.json`, and checks the data
against the schedule in `metadata.json`.

## Useful Commands

Plot particle counts:

```bash
python scripts/plot_counters.py outputs/simulation_circle_gyro_new/counters.csv
```

Animate electron density:

```bash
python scripts/animate_rho_e.py
```

Animate ion density:

```bash
python scripts/animate_rho_i.py
```

Compare potential profiles from two folders:

```bash
python tools/analysis/animate_phi_profile_comparison.py \
  --reference-dir /path/to/reference/phi_hist \
  --jax-dir outputs/simulation_circle_gyro_new \
  --jax-pattern "phi_[0-9]*.txt" \
  --output phi_profile_comparison.gif
```

## Configuration

The default configuration lives in `jax_penning_pic/config.py`.

Important CLI overrides:

- `--output-dir`
- `--cross-section-dir`
- `--it-num`
- `--disable-rho-filter` disables smoothing of the deposited total charge density
- `--grid-size` (square Poisson grid, `N x N`; minimum `3`)
- `--hot-cathode-radius` (model-space radius before applying `scale`; default `0.01`, must be below `0.15`)
- `--macro-particle-weight` (physical particles represented by one macroparticle)
- `--ion-mass-ratio` (ion mass as a multiple of the electron mass; default `500`)
- `--ptcls-per-cell` is retained for CLI compatibility but does not seed particles
- `--log-interval`
- `--field-dump-interval`
- `--particle-sample-stride` (`0` disables particle snapshots)
- `--overwrite-output` safely replaces known artifacts in an existing output directory
- `--poisson-solver`
- `--poisson-iterations` (maximum iterations per CG/Jacobi field solve; default `250`)
- `--max-electrons`
- `--max-ions`

By default, cross sections are loaded from:

```text
jax_penning_pic/data/cross_sections/
```

## Tests

```bash
python -m pytest tests
```

The current tests cover deposition, Poisson helpers, geometry, collisions,
particle writing, source/sink behavior, and gyro-push behavior.
