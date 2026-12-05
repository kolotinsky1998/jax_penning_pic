import json

import numpy as np
import pytest

from jax_penning_pic.io import prepare_output_dir, write_ring_block
from jax_penning_pic.spectral_analysis import (
    _candidate_indices,
    analyze_rings,
    azimuthal_modes,
    fft_power,
    harmonic_candidates,
    music_spectrum,
    read_ring_series,
)


def test_music_resolves_close_off_bin_lines_and_rotation_sign():
    dt = 10e-9
    t = np.arange(2048) * dt
    theta = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    tones = (1.71e6, 1.745e6, -2.13e6)
    density = sum(np.cos(2 * theta[None, :] - 2 * np.pi * f * t[:, None]) for f in tones)
    density += 0.4 * np.cos(3 * theta[None, :] - 2 * np.pi * 0.91e6 * t[:, None])
    modes = azimuthal_modes(density)
    np.testing.assert_allclose(modes[:, 1], 0, atol=1e-13)
    assert np.max(abs(modes[:, 3])) == pytest.approx(0.2)
    frequencies = np.linspace(-3e6, 3e6, 6001)
    music, gap, rank = music_spectrum(modes[:, 2], dt, frequencies, 512, 0)
    assert rank == 3
    peaks = _candidate_indices(music, rank, gap)
    np.testing.assert_allclose(np.sort(frequencies[peaks]), sorted(tones), atol=3000)
    fft_f, fft = fft_power(modes[:, 3], dt)
    assert fft_f[np.argmax(fft)] == pytest.approx(0.91e6, abs=1 / (len(t) * dt))


def test_music_does_not_accept_empty_or_noise_only_rows():
    rng = np.random.default_rng(13)
    frequency = np.linspace(-0.4, 0.4, 201)
    noise = rng.normal(size=512) + 1j * rng.normal(size=512)
    for z in (np.zeros(512), noise):
        spectrum, gap, rank = music_spectrum(z, 1.0, frequency, 32, 0)
        assert rank == 0
        assert not _candidate_indices(spectrum, rank, gap).size
    constant_spectrum, _, _ = music_spectrum(np.zeros(512), 1.0, frequency, 32, 0)
    np.testing.assert_array_equal(constant_spectrum, np.ones_like(frequency))


def test_music_map_keeps_weak_fft_line_without_promoting_it_to_a_peak():
    t = np.arange(1024)
    rng = np.random.default_rng(22)
    f0 = 0.173
    z = 0.2 * np.exp(-2j * np.pi * f0 * t) + rng.normal(size=t.size) + 1j * rng.normal(size=t.size)
    theta = np.arange(16) * (2 * np.pi / 16)
    density = 10 + 2 * (z[:, None] * np.exp(1j * theta)).real
    data = np.stack((density[:, None, :],) * 2)
    frequency = np.linspace(0, 0.4, 801)
    arrays, peaks = analyze_rings(data, 1.0, np.array([1.0]), [0.1, 0.1], 1, frequency, 48, 0)

    assert not peaks
    assert not arrays["music_order"].any()
    music = arrays["music_pseudospectrum"][0, 0, 0]
    fft = arrays["fft_power"][0, 0, 0]
    assert music.max() > 10
    assert frequency[music.argmax()] == pytest.approx(f0, abs=0.002)
    assert arrays["fft_frequency_hz"][fft.argmax()] == pytest.approx(f0, abs=0.002)


def test_music_centering_does_not_create_an_extra_zero_frequency_line():
    time = np.arange(192)
    f0 = 2.5 / time.size
    z = 7 + np.exp(-2j * np.pi * f0 * time)
    frequency = np.linspace(-0.04, 0.04, 801)
    spectrum, gap, rank = music_spectrum(z, 1.0, frequency, 64, 0)
    assert rank == 1
    peak, = _candidate_indices(spectrum, rank, gap)
    assert frequency[peak] == pytest.approx(f0, abs=1e-4)


def test_music_agrees_with_direct_noise_projection():
    rng = np.random.default_rng(29)
    dt, length, rank = 0.1, 24, 2
    time = np.arange(180) * dt
    frequency = np.linspace(-3, 3, 251)
    z = np.exp(-2j * np.pi * 1.13 * time) + 0.5 * np.exp(2j * np.pi * 1.8 * time)
    z += 0.2 * (rng.normal(size=time.size) + 1j * rng.normal(size=time.size))
    actual, _, _ = music_spectrum(z, dt, frequency, length, rank)

    snapshots = np.column_stack([z[k:k + length] for k in range(time.size - length + 1)])
    centered = snapshots - snapshots.mean(axis=1, keepdims=True)
    vectors, _, _ = np.linalg.svd(centered, full_matrices=False)
    steering = np.exp(-2j * np.pi * dt * np.outer(np.arange(length), frequency))
    expected = length / np.sum(abs(vectors[:, rank:].conj().T @ steering) ** 2, axis=0)
    np.testing.assert_allclose(actual, expected, rtol=1e-10)


def test_harmonic_phase_lock_handles_density_scale():
    theta = np.arange(16) * (2 * np.pi / 16)
    phase = theta[None, :] - np.arange(512)[:, None] * (2 * np.pi / 64)
    density = (1e17 * (5 + np.cos(phase) + np.cos(2 * phase))).astype(np.float32)
    values = np.stack((density[:, None], density[:, None]))
    peaks = [
        {"stable": True, "species": "n_e", "radius_m": 1.0, "m": m, "frequency_hz": f}
        for m, f in ((1, 1.7e6), (2, 3.4e6))
    ]
    harmonic, = harmonic_candidates(peaks, values, np.array([1.0]), tolerance_hz=1000)
    assert harmonic["whole_mode_phase_lock"] == pytest.approx(1)


def test_ring_reader_checks_completion_and_cadence(tmp_path):
    with pytest.raises(ValueError, match="did not finish"):
        read_ring_series(tmp_path)
    dt = 0.1
    metadata = {
        "config": {"it_num": 22}, "derived": {"dt": dt},
        "rings": {
            "schema_version": 1, "radii_m": [1.0], "grid_spacing_m": [0.1, 0.1],
            "theta_rad": (np.arange(8) * np.pi / 4).tolist(),
            "interval_steps": 5, "dt_s": dt,
        },
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    marker = tmp_path / "ring_complete.json"
    marker.write_text(json.dumps({"schema_version": 1, "final_step": 22, "sample_count": 4}))
    block = tmp_path / "ring_000000000004.npz"
    step = np.arange(4, 22, 5, dtype=np.int64)
    density = np.ones((4, 1, 8), dtype=np.float32)
    write_ring_block(block, step=step, time_s=step * dt, n_e=density, n_i=2 * density)
    series = read_ring_series(tmp_path)
    np.testing.assert_array_equal(series.step, step)
    np.testing.assert_array_equal(series.values[1], 2 * density)
    bad_step = step.copy()
    bad_step[2] = bad_step[1]
    write_ring_block(block, step=bad_step, time_s=bad_step * dt, n_e=density, n_i=density)
    with pytest.raises(ValueError, match="duplicated"):
        read_ring_series(tmp_path)
    prepare_output_dir(tmp_path, overwrite=True)
    assert not marker.exists()
    assert not block.exists()
