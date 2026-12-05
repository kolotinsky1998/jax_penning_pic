from __future__ import annotations

import argparse
import csv
from pathlib import Path
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from jax_penning_pic.io import write_json
from jax_penning_pic.spectral_analysis import SPECIES, analyze_rings, harmonic_candidates, read_ring_series


PEAK_COLUMNS = [
    "species", "radius_m", "m", "k_theta_rad_m", "frequency_hz", "fft_power_nearest_bin",
    "music_order", "eigenvalue_gap", "embedding_stable", "order_stable", "both_half_windows", "stable",
]
HARMONIC_COLUMNS = [
    "species", "radius_m", "f1_hz", "f2_hz", "detuning_hz", "whole_mode_phase_lock",
]


def write_table(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def plot_spectra(path, arrays, species_index, radius_index, peaks, args, density_unit):
    modes = arrays["m"]
    m_count = min(modes.size, arrays["m_resolution_limit"][radius_index])
    frequency = arrays["frequency_hz"] / 1e6
    fft_frequency = arrays["fft_frequency_hz"] / 1e6
    in_band = (fft_frequency >= frequency[0]) & (fft_frequency <= frequency[-1])
    spectrum = arrays["music_pseudospectrum"][species_index, radius_index, :m_count]
    power = arrays["fft_power"][species_index, radius_index, :m_count][:, in_band]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, layout="constrained")
    music_half_bin = (frequency[1] - frequency[0]) / 2
    music_image = axes[0].imshow(
        (10 * np.log10(spectrum)).T, origin="lower", aspect="auto",
        extent=(0.5, m_count + 0.5, frequency[0] - music_half_bin, frequency[-1] + music_half_bin),
        vmin=0, vmax=args.music_vmax_db, interpolation="nearest",
    )
    fft_centers = fft_frequency[in_band]
    fft_half_bin = (fft_centers[1] - fft_centers[0]) / 2
    fft_image = axes[1].imshow(
        (10 * np.log10(np.maximum(power, 1e-300))).T, origin="lower", aspect="auto",
        extent=(0.5, m_count + 0.5, fft_centers[0] - fft_half_bin, fft_centers[-1] + fft_half_bin),
        interpolation="nearest",
    )
    fig.colorbar(music_image, ax=axes[0], label="MUSIC score (dB re 1)", extend="max")
    fig.colorbar(fft_image, ax=axes[1], label=f"dB re 1 ({density_unit})²/Hz")
    axes[0].set_title("MUSIC pseudospectrum (markers: screened peaks)")
    axes[1].set_title("Hann FFT power spectral density")
    for ax in axes:
        ax.set_xlabel("Azimuthal mode m")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(args.fmin_mhz, args.fmax_mhz)
    for stable, marker in ((True, "o"), (False, "x")):
        selected = [p for p in peaks if p["stable"] == stable]
        if selected:
            axes[0].scatter(
                [p["m"] for p in selected], [p["frequency_hz"] / 1e6 for p in selected],
                marker=marker, s=26, c="white", label="Stable" if stable else "Candidate", linewidths=1,
            )
    if peaks:
        axes[0].legend(loc="upper left", fontsize="small")
    axes[0].set_ylabel("Signed model frequency (MHz)")
    fig.suptitle(f"{SPECIES[species_index]} at r = {arrays['radii_m'][radius_index] * 1000:.3f} mm (model)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot signed FFT and MUSIC spectra of a completed ring recording.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, help="New analysis directory (default: a fresh spectra-* in run_dir).")
    parser.add_argument("--start-step", type=int, default=0, help="First allowed deposition step.")
    parser.add_argument("--end-step", type=int, help="Last allowed deposition step, inclusive.")
    parser.add_argument("--decimation", type=int, default=1, help="Keep every Nth sample without filtering for alias checks.")
    parser.add_argument("--m-max", type=int, default=18)
    parser.add_argument("--fmin-mhz", type=float, default=-10.0)
    parser.add_argument("--fmax-mhz", type=float, default=10.0)
    parser.add_argument("--frequency-points", type=int, default=2001)
    parser.add_argument("--embedding-length", type=int, default=256)
    parser.add_argument("--music-order", type=int, default=0, help="0 estimates detection rank for each series.")
    parser.add_argument("--music-vmax-db", type=float, default=20.0, help="Upper color limit for the MUSIC plot.")
    args = parser.parse_args()
    if (args.start_step < 0 or args.decimation < 1 or args.m_max < 1 or args.frequency_points < 3
            or args.embedding_length < 2 or not 0 <= args.music_order < args.embedding_length
            or not np.isfinite([args.fmin_mhz, args.fmax_mhz]).all() or args.fmin_mhz >= args.fmax_mhz
            or not np.isfinite(args.music_vmax_db) or args.music_vmax_db <= 0
            or (args.end_step is not None and args.end_step < args.start_step)):
        parser.error("invalid time window, mode range, frequency grid or MUSIC settings")

    try:
        series = read_ring_series(args.run_dir)
        start = np.searchsorted(series.step, args.start_step)
        stop = len(series.step) if args.end_step is None else np.searchsorted(series.step, args.end_step, side="right")
        # Full-rate row zero is at checkpoint N. Match the slower checkpoints
        # N*decimation, 2*N*decimation, ... regardless of the selected window.
        start += (-1 - start) % args.decimation
        selection = slice(start, stop, args.decimation)
        steps, times = series.step[selection], series.time_s[selection]
        dt = series.sample_interval_s * args.decimation
        if steps.size < args.embedding_length + max(1, args.music_order):
            raise ValueError("too few samples in the analysis window for the requested MUSIC embedding and order")
        if max(abs(args.fmin_mhz), abs(args.fmax_mhz)) * 1e6 >= 0.5 / dt:
            raise ValueError("the requested frequency grid reaches or exceeds the Nyquist limit")
        frequency = np.linspace(args.fmin_mhz * 1e6, args.fmax_mhz * 1e6, args.frequency_points)
        fft_frequency = -np.fft.fftfreq(steps.size, d=dt)
        if np.count_nonzero((fft_frequency >= frequency[0]) & (fft_frequency <= frequency[-1])) < 2:
            raise ValueError("the requested frequency band contains fewer than two FFT bins")
        values = series.values[:, selection]
        arrays, peaks = analyze_rings(
            values, dt, series.radii_m, series.metadata["grid_spacing_m"],
            args.m_max, frequency, args.embedding_length, args.music_order,
        )
        harmonics = harmonic_candidates(peaks, values, series.radii_m, 2 / (steps.size * dt))
        if args.output_dir is None:
            output = Path(tempfile.mkdtemp(prefix="spectra-", dir=args.run_dir))
        else:
            output = args.output_dir
            output.mkdir(parents=True)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))

    arrays.update(step=steps, time_s=times, radii_m=series.radii_m, species=np.asarray(SPECIES))
    np.savez(output / "spectra.npz", **arrays)
    write_table(output / "peaks.csv", PEAK_COLUMNS, peaks)
    write_table(output / "harmonic_candidates.csv", HARMONIC_COLUMNS, harmonics)
    for i, species in enumerate(SPECIES):
        for j, radius in enumerate(series.radii_m):
            if arrays["m_resolution_limit"][j] < 1:
                continue
            local = [p for p in peaks if p["species"] == species and p["radius_m"] == radius]
            plot_spectra(output / f"{species}_ring{j:02d}.png", arrays, i, j, local, args, series.metadata["density_unit"])
    write_json(output / "analysis.json", {
        "run_dir": str(args.run_dir.resolve()), "start_step": int(steps[0]), "end_step": int(steps[-1]),
        "sample_count": steps.size, "sample_interval_s": dt, "decimation": args.decimation,
        "fft_bin_hz": 1 / (steps.size * dt), "frequency_points": args.frequency_points,
        "frequency_min_hz": float(frequency[0]), "frequency_max_hz": float(frequency[-1]),
        "frequency_grid_step_hz": float(frequency[1] - frequency[0]), "m_max": args.m_max,
        "embedding_length": args.embedding_length, "requested_music_order": args.music_order,
        "auto_rank_max": 3, "score_min": 4, "eigenvalue_gap_min": 1.5,
        "minimum_wavelength_grid_cells": 6, "density_unit": series.metadata["density_unit"],
        "frequency_convention": "cos(m*theta - 2*pi*f*t); theta increases from +x toward +y",
        "music_color": "10 log10 of raw MUSIC pseudospectrum; common scale with unit baseline",
        "music_vmax_db": args.music_vmax_db,
        "music_rank_zero_map": "rank-one score for nonconstant data; no automatic peak markers",
        "music_snapshot_centering": "subtract the mean across snapshots separately at each lag",
    })
    print(f"Wrote FFT and MUSIC results to {output}")


if __name__ == "__main__":
    main()
