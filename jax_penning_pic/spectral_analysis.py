"""FFT in azimuth followed by signed-frequency MUSIC for the ring output."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .io import RING_SCHEMA_VERSION


SPECIES = ("n_e", "n_i")


@dataclass
class RingSeries:
    step: np.ndarray
    time_s: np.ndarray
    values: np.ndarray
    radii_m: np.ndarray
    theta_rad: np.ndarray
    metadata: dict

    @property
    def sample_interval_s(self) -> float:
        return self.metadata["dt_s"] * self.metadata["interval_steps"]


def read_ring_series(directory: Path) -> RingSeries:
    directory = Path(directory)
    marker = directory / "ring_complete.json"
    if not marker.is_file():
        raise ValueError("missing ring_complete.json: the ring recording did not finish")
    complete = json.loads(marker.read_text())
    simulation = json.loads((directory / "metadata.json").read_text())
    metadata = simulation.get("rings", {})
    if any(item.get("schema_version") != RING_SCHEMA_VERSION for item in (metadata, complete)):
        raise ValueError("unsupported ring recording schema")
    radii = np.asarray(metadata["radii_m"], dtype=float)
    theta = np.asarray(metadata["theta_rad"], dtype=float)
    spacing = np.asarray(metadata["grid_spacing_m"], dtype=float)
    if (radii.ndim != 1 or not radii.size or not np.all(np.isfinite(radii) & (radii > 0))
            or np.unique(radii).size != radii.size
            or theta.ndim != 1 or theta.size < 3
            or not np.allclose(theta, np.linspace(0, 2 * np.pi, theta.size, endpoint=False), rtol=0, atol=1e-12)
            or spacing.shape != (2,) or not np.all(np.isfinite(spacing) & (spacing > 0))):
        raise ValueError("invalid ring geometry metadata")
    interval = metadata["interval_steps"]
    dt = metadata["dt_s"]
    final_step = complete.get("final_step")
    if (not isinstance(interval, int) or interval <= 0 or not np.isfinite(dt) or dt <= 0
            or not isinstance(final_step, int) or final_step != simulation["config"]["it_num"]
            or dt != simulation["derived"]["dt"]):
        raise ValueError("ring time metadata disagrees with the completed simulation")
    expected = np.arange(interval - 1, final_step, interval, dtype=np.int64)
    if not expected.size or complete.get("sample_count") != expected.size:
        raise ValueError("ring sample count disagrees with the configured schedule")
    steps, times, densities = [], [], []
    for block in sorted(directory.glob("ring_[0-9]*.npz")):
        with np.load(block, allow_pickle=False) as data:
            step, time = data["step"], data["time_s"]
            values = np.stack([data[species] for species in SPECIES])
        if (step.ndim != 1 or not step.size or step.dtype != np.int64
                or time.shape != step.shape or time.dtype != np.float64
                or values.shape != (2, step.size, radii.size, theta.size)
                or values.dtype != np.float32 or not np.isfinite(values).all()):
            raise ValueError(f"invalid ring samples in {block.name}")
        steps.append(step)
        times.append(time)
        densities.append(values)
    if not steps:
        raise ValueError("no ring data blocks found")
    step = np.concatenate(steps)
    time = np.concatenate(times)
    if not np.array_equal(step, expected) or not np.allclose(time, expected * dt, rtol=0, atol=dt * 1e-6):
        raise ValueError("ring samples have missing, duplicated or nonuniform steps or times")
    return RingSeries(step, time, np.concatenate(densities, axis=1), radii, theta, metadata)


def azimuthal_modes(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.fft.rfft(values, axis=-1) / values.shape[-1]


def fft_power(z: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided density of spectral power under exp(-2πift) rotation."""
    taper = np.hanning(z.size)
    frequency = -np.fft.fftfreq(z.size, d=dt)
    order = np.argsort(frequency)
    return frequency[order], (dt / np.dot(taper, taper)) * abs(np.fft.fft(z * taper)[order]) ** 2


def music_spectrum(
    z: np.ndarray, dt: float, frequency: np.ndarray, length: int, order: int,
) -> tuple[np.ndarray, float, int]:
    """Return the MUSIC score, fit eigengap and detection rank.

    Automatic rank zero still yields a rank-one score for inspection when the
    series varies. Its detection rank prevents that score from labeling peaks.
    """
    z = np.asarray(z, dtype=np.complex128)
    if not 0 <= order < length <= z.size - max(1, order) or length < 2:
        raise ValueError("MUSIC requires 2 <= length, order < length and enough snapshots for that order")
    if np.all(z == z[0]):
        return np.ones_like(frequency, dtype=float), 0.0, 0
    snapshots = sliding_window_view(z, length).T.copy()
    # Center across snapshots at each lag. A static spatial component drops
    # out, and each nonzero frequency retains its exponential lag pattern.
    snapshots -= snapshots.mean(axis=1, keepdims=True)
    scale = np.linalg.norm(snapshots)
    if scale == 0:
        return np.ones_like(frequency, dtype=float), 0.0, 0
    snapshots /= scale
    values, vectors = np.linalg.eigh(snapshots @ snapshots.conj().T)
    eps = np.finfo(float).eps
    if order == 0:
        max_order = min(3, length - 1, z.size - length)
        ranks = np.arange(1, max_order + 1)
        ratios = values[-ranks] / np.maximum(values[-ranks - 1], eps)
        separated = ranks[(ratios >= 1.5) & (values[-ranks] >= values[-1] * 0.005)]
        if separated.size:
            order = int(separated[-1])
    fit_order = max(1, order)
    gap = float(values[-fit_order] / max(values[-fit_order - 1], eps))
    steering = np.exp(-2j * np.pi * dt * np.outer(np.arange(length), frequency)) / np.sqrt(length)
    # A unit steering vector has complementary squared projections in the two subspaces.
    noise_projection = 1.0 - np.sum(abs(vectors[:, -fit_order:].conj().T @ steering) ** 2, axis=0)
    return 1.0 / np.maximum(noise_projection, eps), gap, order


def _candidate_indices(spectrum: np.ndarray, order: int, gap: float) -> np.ndarray:
    if order == 0 or gap < 1.5:
        return np.empty(0, dtype=int)
    local = np.flatnonzero((spectrum[1:-1] > spectrum[:-2]) & (spectrum[1:-1] > spectrum[2:])) + 1
    strong = local[spectrum[local] >= 4]
    return strong[np.argsort(spectrum[strong])[::-1][:order]]


def _support(frequency: np.ndarray, indices: np.ndarray, reference: np.ndarray, tolerance: float) -> np.ndarray:
    """Match reference peaks one-to-one so one peak cannot confirm two candidates."""
    matches = np.zeros(indices.size, dtype=bool)
    available = list(reference)
    for i, index in enumerate(indices):
        if not available:
            break
        nearest = min(available, key=lambda other: abs(frequency[index] - frequency[other]))
        if abs(frequency[index] - frequency[nearest]) <= tolerance:
            matches[i] = True
            available.remove(nearest)
    return matches


def _checked_peaks(z, dt, frequency, spectrum, gap, length, order):
    peaks = _candidate_indices(spectrum, order, gap)
    if not peaks.size:
        return peaks, np.empty((0, 3), dtype=bool)

    def estimate(series, delays, rank):
        ps, ratio, _ = music_spectrum(series, dt, frequency, delays, rank)
        return _candidate_indices(ps, rank, ratio)

    tolerance = max(2.0 / (z.size * dt), 3 * (frequency[1] - frequency[0]))
    alternative_length = min(2 * length, z.size - order)
    if alternative_length == length:
        alternative_length = max(order + 1, length // 2)
    length_ok = _support(frequency, peaks, estimate(z, alternative_length, order), tolerance)
    # An eigenvalue gap can disappear when the rank is deliberately overestimated.
    # Compare peak locations from that fit while retaining the rank gate on the primary fit.
    alternative_order = order + 1
    if alternative_order < length and length <= z.size - alternative_order:
        ps, _, _ = music_spectrum(z, dt, frequency, length, alternative_order)
        order_ok = _support(frequency, peaks, _candidate_indices(ps, alternative_order, np.inf), tolerance)
    else:
        order_ok = np.zeros(peaks.size, dtype=bool)
    half_length = min(length, z.size // 2 - order)
    half_ok = np.zeros(peaks.size, dtype=bool)
    if half_length > order:
        first, second = np.array_split(z, 2)
        half_ok = (
            _support(frequency, peaks, estimate(first, half_length, order), tolerance)
            & _support(frequency, peaks, estimate(second, half_length, order), tolerance)
        )
    return peaks, np.column_stack((length_ok, order_ok, half_ok))


def analyze_rings(values, dt, radii_m, grid_spacing_m, max_mode, frequency, length, order):
    """Return numerical FFT/MUSIC maps and candidate peaks with sensitivity flags."""
    limits = np.floor(2 * np.pi * radii_m / (6 * max(grid_spacing_m))).astype(int)
    modes = np.arange(1, min(max_mode, (values.shape[-1] - 1) // 2, limits.max()) + 1)
    if not modes.size:
        raise ValueError("no azimuthal modes within the grid resolution and requested range")
    coefficients = azimuthal_modes(values)
    means = coefficients[..., 0].real
    coefficients = coefficients[..., 1:modes.size + 1]
    shape = (len(SPECIES), radii_m.size, modes.size)
    ps = np.full((*shape, frequency.size), np.nan)
    fft_frequency = np.sort(-np.fft.fftfreq(values.shape[1], d=dt))
    fft = np.full((*shape, fft_frequency.size), np.nan)
    eigenvalue_gap = np.full(shape, np.nan)
    music_order = np.zeros(shape, dtype=int)
    peaks = []
    for i, species in enumerate(SPECIES):
        for j, radius in enumerate(radii_m):
            for k, mode in enumerate(modes):
                if mode > limits[j]:
                    continue
                z = coefficients[i, :, j, k]
                _, fft[i, j, k] = fft_power(z - z.mean(), dt)
                spectrum, gap, rank = music_spectrum(z, dt, frequency, length, order)
                eigenvalue_gap[i, j, k] = gap
                music_order[i, j, k] = rank
                ps[i, j, k] = spectrum
                indices, checks = _checked_peaks(z, dt, frequency, spectrum, gap, length, rank)
                for index, (delay_ok, rank_ok, time_ok) in zip(indices, checks):
                    f = frequency[index]
                    nearest = np.argmin(abs(fft_frequency - f))
                    peaks.append({
                        "species": species, "radius_m": float(radius), "m": int(mode),
                        "k_theta_rad_m": float(mode / radius), "frequency_hz": float(f),
                        "fft_power_nearest_bin": float(fft[i, j, k, nearest]),
                        "music_order": rank, "eigenvalue_gap": gap, "embedding_stable": bool(delay_ok),
                        "order_stable": bool(rank_ok), "both_half_windows": bool(time_ok),
                        "stable": bool(delay_ok and rank_ok and time_ok),
                    })
    return {
        "m": modes, "m_resolution_limit": limits, "k_theta_rad_m": modes / radii_m[:, None],
        "frequency_hz": frequency, "fft_frequency_hz": fft_frequency,
        "music": ps / np.max(ps, axis=-1, keepdims=True), "music_pseudospectrum": ps,
        "fft_power": fft, "eigenvalue_gap": eigenvalue_gap, "music_order": music_order, "azimuthal_mean": means,
    }, peaks


def harmonic_candidates(peaks, values, radii_m, tolerance_hz):
    """Report near-2:1 stable peaks and the concentration of their relative phase."""
    if values.shape[-1] < 5:
        return []
    modes = azimuthal_modes(values)[..., 1:3]
    modes -= modes.mean(axis=1, keepdims=True)
    result = []
    for i, species in enumerate(SPECIES):
        for j, radius in enumerate(radii_m):
            local = [p for p in peaks if p["stable"] and p["species"] == species and p["radius_m"] == radius]
            first, second = modes[i, :, j, :].T
            squared = first ** 2
            normalization = np.linalg.norm(second) * np.linalg.norm(squared)
            phase_lock = float(abs(np.vdot(squared, second)) / normalization) if normalization else 0.0
            for fundamental in (p for p in local if p["m"] == 1):
                f1 = fundamental["frequency_hz"]
                for higher in (p for p in local if p["m"] == 2):
                    f2 = higher["frequency_hz"]
                    if abs(f2 - 2 * f1) <= tolerance_hz:
                        result.append({
                            "species": species, "radius_m": float(radius), "f1_hz": f1,
                            "f2_hz": f2, "detuning_hz": f2 - 2 * f1,
                            "whole_mode_phase_lock": phase_lock,
                        })
    return result
