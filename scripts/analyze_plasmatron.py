#!/usr/bin/env python3
"""Compare matched runs and measure the angular spread of the first peak."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from jax_penning_pic.config import EV
from jax_penning_pic.plasmatron_analysis import (
    injection_rows, merge_series, peak_summary, read_series, track_peak, write_csv,
)


def save(fig, path):
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def time_axis(steps, config):
    time = (steps - config["plasmatron_start_step"]) * config["dt"]
    scale, unit = (1e9, "нс") if np.ptp(time) < 1e-6 else (1e6, "мкс")
    return time * scale, f"Время от включения, {unit}"


def draw_maps(ref, src, config, out, label):
    times, unit = time_axis(src.map_steps, config)
    spacing = 360 / src.maps.shape[-1]
    half = (times[1] - times[0]) / 2 if len(times) > 1 else 0.5
    extent = [-180 - spacing/2, 180 - spacing/2, times[0] - half, times[-1] + half]
    quantities = ["φ, В", "φ − ⟨φ⟩, В", "nᵢ, м⁻²", "nₑ, м⁻²"]
    for j, radius in enumerate(config["ring_radii"]):
        fig, axes = plt.subplots(3, 4, figsize=(16, 9), layout="constrained")
        control, active = ref.maps[:, :, j], src.maps[:, :, j]
        for k, field in enumerate([0, 0, 1, 2]):
            a, b = control[:, field], active[:, field]
            if k == 1:
                a = a - a.mean(axis=1, keepdims=True)
                b = b - b.mean(axis=1, keepdims=True)
            for i, values in enumerate((a, b, b - a)):
                ax = axes[i, k]
                if i == 2 or k == 1:
                    bound = abs(values).max() if i == 2 else max(abs(a).max(), abs(b).max())
                    low, high, cmap = -bound, bound, "RdBu_r"
                else:
                    low, high = min(a.min(), b.min()), max(a.max(), b.max())
                    cmap = "viridis" if k == 0 else "magma"
                if low == high:
                    ax.set_facecolor("#f0f3f7")
                    ax.text(.5, .5, f"Везде {low:g}", transform=ax.transAxes, ha="center")
                    ax.set(xlim=extent[:2], ylim=extent[2:])
                else:
                    shifted = np.fft.fftshift(values, axes=-1)
                    im = ax.imshow(shifted, origin="lower", extent=extent,
                               interpolation="nearest", aspect="auto", vmin=low, vmax=high, cmap=cmap)
                    fig.colorbar(im, ax=ax, shrink=.82)
                    if k == 0 and i != 2 and low < 0 < high and len(times) > 1:
                        ax.contour(np.arange(shifted.shape[1]) * spacing - 180, times, shifted,
                                   levels=[0], colors="white", linewidths=.75)
                ax.axhline(0, color="white", alpha=0.7, lw=0.7, ls="--")
                ax.axvline((config["plasmatron_theta_deg"] + 180) % 360 - 180, color="white", alpha=.4, lw=.7)
                ax.set_xticks([-180, -90, 0, 90, 180])
                if i == 0:
                    ax.set_title(quantities[k])
                if i == 2:
                    ax.set_xlabel("Азимут, °")
                if k == 0:
                    ax.set_ylabel(["Контроль", "Плазмотрон", "Разность"][i] + "\n" + unit)
        period = "Включение источника" if label == "onset" else "Весь расчёт"
        fig.suptitle(f"r/R = {radius:g}   ·   {period}   ·   Белый контур φ = 0 В")
        save(fig, out / "maps" / f"{label}_r{radius:.3f}.png")


def snapshots(paths, config, out):
    start = config["plasmatron_start_step"]
    offsets = np.arange(0, min(config["it_num"] - start, 20001), 100)
    select = np.unique(np.r_[0, min(1, len(offsets)-1), np.linspace(0, len(offsets)-1, 6).astype(int)])
    angle = np.deg2rad(config["plasmatron_theta_deg"])
    r = config["plasmatron_radius_fraction"]
    for offset in offsets[select]:
        name = f"source_fields_{start+offset:012d}.npz"
        fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
        with np.load(paths[0] / name) as ref, np.load(paths[1] / name) as src:
            for k, (field, title) in enumerate(zip(("phi", "n_i", "n_e"), ("φ, В", "nᵢ, м⁻²", "nₑ, м⁻²"))):
                a, b = ref[field], src[field]
                n = len(a)
                coords = (np.arange(n) - n/2) / ((n-1)/2)
                mask = coords[:, None]**2 + coords[None, :]**2 >= 1
                edge = [coords[0] - 1/(n-1), coords[-1] + 1/(n-1)]
                for i, values in enumerate((a, b)):
                    ax = axes[i, k]
                    im = ax.imshow(np.ma.masked_where(mask, values.T), extent=edge * 2, origin="lower",
                                   vmin=min(a.min(), b.min()), vmax=max(a.max(), b.max()),
                                   cmap="viridis" if k == 0 else "magma")
                    ax.plot(r*np.cos(angle), r*np.sin(angle), marker="+", color="cyan", ms=12, mew=1.6)
                    ax.set_xlabel("x/R")
                    ax.set_ylabel(("Контроль" if i == 0 else "Плазмотрон") + "  ·  y/R")
                    ax.set_title(title)
                    fig.colorbar(im, ax=ax, shrink=.76)
        fig.suptitle(f"После включения   ·   {offset * config['dt'] * 1e9:.3f} нс")
        save(fig, out / "snapshots" / f"fields_{offset:05d}.png")


def comparison(ref, src, rows, config, out, label):
    time, unit = time_axis(src.steps, config)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    n = src.phi.shape[1]
    center = int(round(config["plasmatron_theta_deg"] * n / 360))
    for ax, index, title in zip(axes[0], (center, center + n//2), ("У источника", "С противоположной стороны")):
        for s, legend in ((ref, "Контроль"), (src, "Плазмотрон")):
            ax.plot(time, s.phi[:, index % n], label=legend, lw=1)
        ax.axhline(0, lw=.6, color="black")
        ax.set(title=title, ylabel="φ, В")
        ax.legend()
    subset = [row for row in rows if row["step"] <= src.steps[-1]]
    t = np.array([row["elapsed_s"] for row in subset]) * (1e9 if unit.endswith("нс") else 1e6)
    axes[1, 0].plot(t, [row["angle_unwrapped_deg"] for row in subset], color="#087c79")
    axes[1, 0].set_title("Положение максимума, °")
    for field, label_text in (("fwhm_deg", "На половине высоты"), ("positive_arc_deg", "Выше 0 В")):
        axes[1, 1].plot(t, [row[field] for row in subset], lw=1.2, label=label_text)
    axes[1, 1].set_title("Угловая ширина горба, °")
    axes[1, 1].legend()
    if not any(np.isfinite(row["peak_v"]) for row in subset):
        for ax in axes[1]:
            ax.text(.5, .5, "Положительный пик не обнаружен", transform=ax.transAxes, ha="center")
    for ax in axes.flat:
        ax.axvline(0, color="grey", ls="--", lw=.8)
        ax.set_xlabel(unit)
        ax.grid(alpha=.18)
    save(fig, out / "comparison" / f"{label}.png")


def analyze(root):
    sources = [p for p in root.glob("plasmatron_*") if (p / "metadata.json").is_file()]
    if len(sources) != 1:
        raise ValueError(f"Expected one plasmatron run under {root}")
    paths = [root / "reference", sources[0]]
    metadata = [json.loads((d / "metadata.json").read_text()) for d in paths]
    ref, src = metadata
    if ref["config"]["plasmatron_enabled"] or not src["config"]["plasmatron_enabled"]:
        raise ValueError("Expected an inactive control and an active source")
    for key, value in src["config"].items():
        if key not in ("output_dir", "plasmatron_enabled") and ref["config"][key] != value:
            raise ValueError(f"Incompatible runs: {key}")
    if ref["rings"] != src["rings"]:
        raise ValueError("Incompatible ring geometry or time grid")
    c = dict(src["config"], dt=src["derived"]["dt"])
    out = root / "analysis"
    for name in ("maps", "snapshots", "comparison"):
        (out / name).mkdir(parents=True, exist_ok=True)
    regular, onset = [
        [read_series(d, m, prefix) for d, m in zip(paths, metadata)]
        for prefix in ("ring", "onset")
    ]
    steps, phi = merge_series(regular[1], onset[1])
    start = c["plasmatron_start_step"]
    sigma = np.rad2deg(2 * c["plasmatron_sigma_cells"] / ((c["grid_size"] - 1) * c["plasmatron_radius_fraction"]))
    injection = injection_rows(paths[1], src)
    rate = c["plasmatron_current"] * c["scale"] * c["dt"] / (EV * c["macro_particle_weight"])
    first_ion_step = start if injection[-1]["initial"] else start + int(np.ceil(1 / rate)) - 1
    rows = track_peak(steps, phi, c["dt"], start, c["plasmatron_theta_deg"], sigma,
                      first_ion_step=first_ion_step)
    write_csv(out / "peak_dynamics.csv", rows)
    write_csv(out / "injection.csv", injection)
    pre = onset[0].steps < start
    pre_difference = np.abs(onset[1].phi[pre] - onset[0].phi[pre])
    summary = dict(
        max_pre_onset_control_difference_v=float(pre_difference.max()) if pre_difference.size else None,
        current_a=c["plasmatron_current"],
        **peak_summary(rows),
        injection=injection[-1],
        max_ion_fill=max(r["ion_fill"] for r in injection),
        max_electron_fill=max(r["electron_fill"] for r in injection),
    )
    for label, pair in (("onset", onset), ("full", regular)):
        draw_maps(*pair, c, out, label)
        comparison(*pair, rows, c, out, label)
    snapshots(paths, c, out)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    analyze(parser.parse_args().root)
