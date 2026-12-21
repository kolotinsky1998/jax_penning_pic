from dataclasses import replace
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_penning_pic.config import EV, default_config
from jax_penning_pic.interpolation import rho_filter_new
from jax_penning_pic.plasmatron import (
    check_source, inject, sample_ions, source_center, validate_source,
)
from jax_penning_pic.plasmatron_analysis import merge_series, peak_summary, read_series, track_peak, width
from jax_penning_pic.ring_diagnostics import limit_source_block
from jax_penning_pic.simulation_circle_gyro_new import run_simulation
from jax_penning_pic.spectral_analysis import read_ring_series
from jax_penning_pic.state import create_initial_state


def config(**kwargs):
    base = replace(default_config(), grid_size=32, max_electrons=512,
                   max_ions=512, macro_particle_weight=110482368, plasmatron_enabled=True,
                   plasmatron_start_step=2, plasmatron_sigma_cells=1.3, it_num=10,
                   ring_dump_interval=2, ring_radii=(0.5, 0.65), plasmatron_diagnostics=True,
                   log_interval=2, field_dump_interval=10)
    return replace(base, **kwargs)


def test_distribution_and_temperature():
    c = config(plasmatron_theta_deg=85)
    g = create_initial_state(c).geometry
    x, y, *v = sample_ions(jax.random.PRNGKey(23), c, g, 30000)
    x0, y0 = source_center(c, g)
    xy = (np.array([x, y]) - np.array([[x0], [y0]])) / (g.dx * c.plasmatron_sigma_cells)
    assert np.max(np.linalg.norm(xy, axis=0)) <= 3.00001
    np.testing.assert_allclose(xy.mean(axis=1), 0, atol=.025)
    np.testing.assert_allclose(xy.var(axis=1), 1 - 4.5 / np.expm1(4.5), atol=.025)
    np.testing.assert_allclose(np.var(v, axis=1) * c.m_ion / EV, c.plasmatron_ti_ev, rtol=.03)
    assert (abs(np.mean(v, axis=1)) < .03 * np.std(v)).all()


def test_current_only_from_first_active_step_and_capacity():
    c = config(it_num=110, poisson_solver="jacobi", use_rho_filter=True)
    assert c.plasmatron_current == 5
    state = create_initial_state(c)
    validate_source(c, state.geometry)
    apply = jax.jit(lambda s: inject(s, c))
    key = state.rng_key
    for step in range(c.it_num):
        state = state._replace(step=jnp.int32(step))
        if step == c.plasmatron_start_step + 15:
            full = state._replace(ions=state.ions._replace(alive=jnp.ones(c.max_ions, bool)))
            with pytest.raises(RuntimeError, match="capacity"):
                check_source(apply(full), c, step + 1)
        state = apply(state)
        expected = int(max(0, step + 1 - c.plasmatron_start_step) * c.plasmatron_rate)
        assert int(state.ions.alive.sum()) == expected == int(state.counters.plasmatron_continuous)
        if step == c.plasmatron_start_step:
            assert expected == 0
    np.testing.assert_array_equal(key, state.rng_key)
    assert not state.electrons.alive.any()


def test_delayed_peak_or_no_peak():
    profiles = np.zeros((6, 128))
    profiles[:, 0] = [5, -5, -1, 3, 2, 0]
    rows = track_peak(np.arange(6), profiles, 1, 0, 0, 5, first_ion_step=1)
    assert np.isnan(rows[0]["peak_v"])
    assert rows[1]["source_phi_v"] == -5
    assert peak_summary(rows[:3])["lifetime_end"] == "not_observed"
    assert peak_summary(rows)["first_positive_s"] == 3
    assert peak_summary(rows)["positive_lifetime_lower_s"] == 1


@pytest.mark.parametrize("profile", [False, True])
def test_recorded_fields_and_injection(tmp_path, profile):
    c = config(output_dir=str(tmp_path), plasmatron_current=30)
    state = run_simulation(c, profile=profile)
    assert state.counters.plasmatron_continuous == int(c.plasmatron_rate * (c.it_num - c.plasmatron_start_step))
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    assert metadata["config"]["use_rho_filter"] is True
    raw = state.fields.rho_e + state.fields.rho_i
    expected_rho = rho_filter_new(raw, state.geometry.nr_anode)
    assert not np.array_equal(raw, expected_rho)
    np.testing.assert_allclose(state.fields.rho, expected_rho, rtol=1e-5, atol=1e-9)
    regular = read_series(tmp_path, metadata, "ring")
    onset = read_series(tmp_path, metadata, "onset")
    np.testing.assert_array_equal(regular.steps, [1, 3, 5, 7, 9])
    np.testing.assert_array_equal(onset.steps, np.arange(10))
    assert onset.phi[2].max() <= 0
    np.testing.assert_allclose(regular.phi, onset.phi[1::2])
    steps, phi = merge_series(regular, onset)
    np.testing.assert_array_equal(steps, onset.steps)
    np.testing.assert_allclose(phi, onset.phi)
    assert read_ring_series(tmp_path).values.shape == (2, 5, 2, 128)
    with np.load(tmp_path / "source_fields_000000000002.npz") as fields:
        assert fields["time_s"] == pytest.approx(2 * c.dt)
        for index, name in enumerate(("phi", "n_i", "n_e")):
            position = 16 + .65 * 15.5
            expected = np.interp(position, np.arange(32), fields[name][:, 16])
            assert onset.maps[2, index, 1, 0] == pytest.approx(expected, rel=1e-5)


def test_window_schedule_and_disabled_source():
    c = config(it_num=50000, plasmatron_start_step=1000)
    current = 0
    outputs = []
    while current < c.it_num:
        current += limit_source_block(c, current, 100 - current % 100)
        outputs.append(current - 1)
    assert set(range(900, 3001)) <= set(outputs)
    assert set(range(1000, 21001, 100)) <= set(outputs)
    assert set(range(99, 50000, 100)) <= set(outputs)
    disabled = config(plasmatron_enabled=False, plasmatron_diagnostics=False)
    assert limit_source_block(disabled, 0, 100) == 100
    with pytest.raises(ValueError, match="3 sigma"):
        validate_source(config(plasmatron_sigma_cells=10), create_initial_state(c).geometry)


def test_periodic_tracking_and_loss():
    angles = np.arange(360)
    peaks = np.array([357, 359, 361, 363, 365])
    offsets = (angles[None, :] - peaks[:, None] + 180) % 360 - 180
    profiles = 40 * np.exp(-0.5 * (offsets / 6)**2) - 10
    profiles[3] = -10
    rows = track_peak(np.arange(5), profiles, .5, 0, 357, 6)
    assert rows[2]["angle_deg"] == pytest.approx(1)
    assert rows[2]["angle_unwrapped_deg"] == pytest.approx(361)
    assert rows[2]["omega_rad_s"] == pytest.approx(np.deg2rad(4))
    assert rows[0]["fwhm_deg"] == pytest.approx(2.355 * 6, abs=.05)
    assert rows[0]["positive_arc_deg"] == pytest.approx(2 * np.sqrt(2*np.log(4))*6, abs=.05)
    assert np.isnan(rows[3]["peak_v"]) and np.isnan(rows[4]["peak_v"])
    assert width(np.ones(128), 0, 0) == 360


def test_slurm_pair_and_dependency(tmp_path):
    import shutil
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for script in root.glob("*plasmatron*.sh"):
        shutil.copy(script, tmp_path)
        subprocess.run(["bash", "-n", str(script)], check=True)
    # Exercise both array elements without using Slurm or touching the cluster.
    for preset, steps, start in (("", "5000000", "1500000"), ("--smoke", "3200", "1000")):
        commands = subprocess.run(
            ["bash", "-c", """
            sbatch() {
                echo "$@" >&2
                echo '42;local'
            }
            source submit_plasmatron.sh "$@"
            """, "bash", preset], cwd=tmp_path, text=True, capture_output=True, check=True,
        )
        assert "--dependency=afterok:42" in commands.stderr
        assert commands.stderr.count("sbatch_plasmatron") == 2
        for task in (0, 1):
            result = subprocess.run(
                ["bash", "-c", """
                srun() { echo "$@"; }
                SLURM_ARRAY_TASK_ID=$1
                source sbatch_plasmatron.sh run "$2"
                """, "bash", str(task), "smoke" if preset else "production"],
                cwd=tmp_path, text=True, capture_output=True, check=True,
            )
            assert f"--it-num {steps}" in result.stdout
            assert f"--plasmatron-start-step {start}" in result.stdout
            assert ("--plasmatron-enabled" in result.stdout) == bool(task)
            assert "--plasmatron-current 5" in result.stdout
            assert "--disable-rho-filter" not in result.stdout
            assert "--max-electrons 300000 --max-ions 300000" in result.stdout
            assert "--plasmatron-start-phi-v" not in result.stdout
            assert ("run/plasmatron_5A" if task else "run/reference") in result.stdout
