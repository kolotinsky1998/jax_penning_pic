"""Time-resolved diagnostics for a pair of plasmatron experiments."""
from __future__ import annotations

from dataclasses import dataclass
import csv
import json

import numpy as np

from .config import EV


@dataclass
class Series:
    steps: np.ndarray
    phi: np.ndarray  # Full cadence on the source ring.
    map_steps: np.ndarray
    maps: np.ndarray  # Time-binned for rendering only.


def read_series(directory, metadata, prefix):
    c = metadata["config"]
    rings = metadata["rings"]
    end, start = c["it_num"], c["plasmatron_start_step"]
    dt = metadata["derived"]["dt"]
    interval = rings["interval_steps"]
    if prefix == "ring":
        steps = np.arange(interval - 1, end, interval)
    else:
        steps = np.arange(max(0, start - 100), min(end, start + 2001))
    complete = json.loads((directory / f"{prefix}_complete.json").read_text())
    if not steps.size or complete["sample_count"] != len(steps) or complete["final_step"] != end:
        raise ValueError(f"Incomplete {prefix} series in {directory}")
    radii = rings["radii_fraction"]
    source = radii.index(c["plasmatron_radius_fraction"])
    n = len(rings["theta_rad"])
    phi = np.empty((len(steps), n), np.float32)
    stride = int(np.ceil(len(steps) / 1600)) if prefix == "ring" else 1
    bins = np.arange(len(steps)) // stride
    sizes = np.bincount(bins)
    maps = np.zeros((len(sizes), 3, len(radii), n), np.float32)
    offset = 0
    for path in sorted(directory.glob(f"{prefix}_[0-9]*.npz")):
        with np.load(path, allow_pickle=False) as data:
            block = data["step"]
            window = slice(offset, offset + len(block))
            if not np.array_equal(block, steps[window]) or not np.allclose(
                data["time_s"], block * dt, atol=dt * 1e-6, rtol=0
            ):
                raise ValueError(f"Inconsistent sample times in {path}")
            for i, field in enumerate(("phi", "n_i", "n_e")):
                values = data[field]
                if values.shape != (len(block), len(radii), n) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid {field} in {path}")
                if field == "phi":
                    phi[window] = values[:, source]
                np.add.at(maps[:, i], bins[window], values)
            offset += len(block)
    if offset != len(steps):
        raise ValueError(f"Missing {prefix} blocks in {directory}")
    maps /= sizes[:, None, None, None]
    return Series(steps, phi, np.bincount(bins, weights=steps) / sizes, maps)


def width(profile, peak, threshold):
    """Extent of the connected arc around peak, with interpolated crossings."""
    if profile[peak] <= threshold:
        return 0.0
    n = len(profile)
    span = 0.0
    for direction in (-1, 1):
        for k in range(1, n + 1):
            index = (peak + direction * k) % n
            if profile[index] <= threshold:
                previous = profile[(index - direction) % n]
                span += k - 1 + (previous - threshold) / (previous - profile[index])
                break
        else:
            return 360.0
    return float(360 * span / n)


def track_peak(steps, phi, dt, start, theta_deg, sigma_deg, *, first_ion_step=None):
    """Follow one connected feature. Do not re-acquire unrelated later maxima."""
    n = phi.shape[1]
    spacing = 360 / n
    source_index = round(theta_deg / spacing) % n
    angle = theta_deg
    gate = sigma_deg
    previous_step = None
    lost = False
    rows = []
    for step, profile in zip(steps, phi):
        if step < start:
            continue
        row = dict(step=int(step), time_s=step * dt, elapsed_s=(step - start) * dt,
                   source_phi_v=float(profile[source_index]),
                   ring_max_v=float(profile.max()), positive_total_deg=float((profile > 0).sum() * spacing),
                   peak_v=np.nan, amplitude_v=np.nan, angle_deg=np.nan, angle_unwrapped_deg=np.nan,
                   omega_rad_s=np.nan, fwhm_deg=np.nan, positive_arc_deg=np.nan)
        rows.append(row)
        if lost or (first_ion_step is not None and step < first_ion_step):
            continue
        profile = profile.astype(float)
        median = np.median(profile)
        noise = np.median(np.abs(profile - np.roll(profile, 1)))
        candidates = np.flatnonzero((profile > np.roll(profile, 1)) & (profile >= np.roll(profile, -1))
                                    & (profile - median > max(1e-5, 3 * noise)))
        if previous_step is None:
            candidates = candidates[profile[candidates] > 0]
        delta = (candidates * spacing - angle + 180) % 360 - 180
        allowed = np.flatnonzero(np.abs(delta) <= gate + 1e-8)
        if not allowed.size:
            lost = previous_step is not None
            continue
        j = (allowed[np.argmax(profile[candidates[allowed]])] if previous_step is None
             else allowed[np.argmin(np.abs(delta[allowed]))])
        peak = candidates[j]
        amplitude = profile[peak] - median
        fwhm = width(profile, peak, median + amplitude / 2)
        if previous_step is not None:
            row["omega_rad_s"] = np.deg2rad(delta[j]) / ((step - previous_step) * dt)
        angle += delta[j]
        previous_step = step
        gate = max(1.5 * spacing, fwhm / 2)
        row.update(peak_v=profile[peak], amplitude_v=amplitude, angle_deg=angle % 360,
                   angle_unwrapped_deg=angle, fwhm_deg=fwhm, positive_arc_deg=width(profile, peak, 0))
    return rows


def merge_series(regular, onset):
    outside = (regular.steps < onset.steps[0]) | (regular.steps > onset.steps[-1])
    steps = np.concatenate([regular.steps[outside], onset.steps])
    phi = np.concatenate([regular.phi[outside], onset.phi])
    order = np.argsort(steps)
    return steps[order], phi[order]


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def injection_rows(directory, metadata):
    c = metadata["config"]
    dt = metadata["derived"]["dt"]
    start = c["plasmatron_start_step"]
    rows = []
    previous = 0
    with (directory / "counters.csv").open() as handle:
        for row in csv.DictReader(handle):
            step = int(row["step"])
            continuous = int(row["plasmatron_continuous"])
            charge = EV * c["macro_particle_weight"] / c["scale"]
            elapsed = max(0, step - start)
            interval = step - rows[-1]["step"] if rows else 0
            rows.append(dict(step=step, time_s=step * dt, initial=int(row.get("plasmatron_initial", 0)),
                             continuous=continuous, missing=int(row["plasmatron_missing"]),
                             interval_current_a=(continuous - previous) * charge / (interval * dt) if interval else 0,
                             mean_current_a=continuous * charge / (elapsed * dt) if elapsed else 0,
                             electron_fill=int(row["ne"]) / c["max_electrons"],
                             ion_fill=int(row["ni"]) / c["max_ions"]))
            previous = continuous
    return rows


def peak_summary(rows):
    """Bracket duration from first observed positive peak near the source."""
    first = next((i for i, row in enumerate(rows) if row["peak_v"] > 0), None)
    if first is None:
        return dict(first_positive_s=None, first_positive_v=None, lifetime_end="not_observed",
                    positive_lifetime_lower_s=None, positive_lifetime_upper_s=None)
    end = next((i for i in range(first + 1, len(rows)) if not rows[i]["peak_v"] > 0), len(rows))
    start = rows[first]["elapsed_s"]
    reason = "record_end" if end == len(rows) else (
        "below_zero" if np.isfinite(rows[end]["peak_v"]) else "track_lost"
    )
    upper = None
    if reason == "below_zero":
        upper = rows[end]["elapsed_s"] - rows[max(first - 1, 0)]["elapsed_s"]
    return dict(first_positive_s=start, first_positive_v=rows[first]["peak_v"], lifetime_end=reason,
                positive_lifetime_lower_s=rows[end - 1]["elapsed_s"] - start,
                positive_lifetime_upper_s=upper)
