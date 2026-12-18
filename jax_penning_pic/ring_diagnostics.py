"""Sample the deposited species densities and potential on fixed rings."""

from __future__ import annotations

from numbers import Integral
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .config import EV, SimulationConfig
from .io import RING_SCHEMA_VERSION, write_json, write_ring_block
from .state import GeometryState, SimState


BLOCK_SAMPLES = 256


def validate_ring_config(config: SimulationConfig) -> None:
    if not isinstance(config.ring_dump_interval, Integral) or config.ring_dump_interval < 0:
        raise ValueError("ring_dump_interval must be a non-negative integer")
    if not isinstance(config.ring_n_theta, Integral) or config.ring_n_theta < 3:
        raise ValueError("ring_n_theta must be an integer of at least 3")
    radii = np.asarray(config.ring_radii, dtype=float)
    if radii.ndim != 1 or not radii.size or not np.all((radii > 0) & (radii < 1)):
        raise ValueError("ring_radii must contain fractions strictly between zero and one")
    if np.unique(radii).size != radii.size:
        raise ValueError("ring_radii must be distinct")


@jax.jit
def _sample_fields(rho_e, rho_i, phi, ix, iy, weights):
    e = jnp.sum(rho_e[ix, iy] * weights, axis=-1)
    i = jnp.sum(rho_i[ix, iy] * weights, axis=-1)
    return jnp.stack((-e / EV, i / EV, jnp.sum(phi[ix, iy] * weights, axis=-1)))


class RingRecorder:
    def __init__(self, directory: Path, config: SimulationConfig, geometry: GeometryState, dt: float, *, onset=False):
        self.directory = directory
        self.prefix = "onset" if onset else "ring"
        self.interval = 1 if onset else config.ring_dump_interval
        self.dt = dt
        self.radii = np.asarray(config.ring_radii) * float(geometry.radius_anode)
        self.theta = np.linspace(0, 2 * np.pi, config.ring_n_theta, endpoint=False)
        dx, dy = float(geometry.dx), float(geometry.dy)
        x = (float(geometry.x_center) + self.radii[:, None] * np.cos(self.theta)) / dx
        y = (float(geometry.y_center) + self.radii[:, None] * np.sin(self.theta)) / dy
        if np.any((x < 0) | (x > geometry.nx - 1) | (y < 0) | (y > geometry.ny - 1)):
            raise ValueError("at least one ring extends outside the Cartesian node grid")
        ix = np.minimum(np.floor(x).astype(int), geometry.nx - 2)
        iy = np.minimum(np.floor(y).astype(int), geometry.ny - 2)
        wx, wy = x - ix, y - iy
        self.ix = jnp.asarray(np.stack((ix, ix + 1, ix, ix + 1), axis=-1), dtype=jnp.int32)
        self.iy = jnp.asarray(np.stack((iy, iy, iy + 1, iy + 1), axis=-1), dtype=jnp.int32)
        self.weights = jnp.asarray(np.stack(
            ((1 - wx) * (1 - wy), wx * (1 - wy), (1 - wx) * wy, wx * wy), axis=-1
        ), dtype=jnp.float32)
        self.steps: list[int] = []
        self.samples: list[np.ndarray] = []
        self.sample_count = 0
        self.metadata = {
            "schema_version": RING_SCHEMA_VERSION,
            "axes": ["sample", "radius", "theta"],
            "radii_fraction": list(config.ring_radii),
            "radii_m": self.radii.tolist(),
            "theta_rad": self.theta.tolist(),
            "center_m": [float(geometry.x_center), float(geometry.y_center)],
            "grid_spacing_m": [dx, dy],
            "scale": config.scale,
            "potential_unit": "V",
            "density_unit": "m^-2",
            "density_convention": "macroparticle-weighted areal number density in the scaled 2D model",
            "dt_s": dt,
            "interval_steps": self.interval,
            "step_convention": "pre-push deposition; published state.step minus one",
        }

    def record_if_due(self, state: SimState, published_step: int) -> None:
        if published_step % self.interval:
            return
        fields = state.fields
        densities = _sample_fields(fields.rho_e, fields.rho_i, fields.phi, self.ix, self.iy, self.weights)
        self.steps.append(published_step - 1)
        self.samples.append(np.asarray(jax.device_get(densities), dtype=np.float32))
        self.sample_count += 1
        if len(self.steps) == BLOCK_SAMPLES:
            self.flush()

    def flush(self) -> None:
        if not self.steps:
            return
        step = np.asarray(self.steps, dtype=np.int64)
        values = np.stack(self.samples)
        write_ring_block(
            self.directory / f"{self.prefix}_{step[0]:012d}.npz", step=step, time_s=step * self.dt,
            n_e=values[:, 0], n_i=values[:, 1], phi=values[:, 2],
        )
        self.steps.clear()
        self.samples.clear()

    def finish(self, final_step: int) -> None:
        self.flush()
        write_json(self.directory / f"{self.prefix}_complete.json", {
            "schema_version": RING_SCHEMA_VERSION,
            "sample_count": self.sample_count,
            "final_step": final_step,
        })


class SourceWindow:
    """Additional output, indexed by the deposition step rather than the push."""
    def __init__(self, directory, config, state):
        self.directory = directory
        self.start = config.plasmatron_start_step
        self.onset = RingRecorder(directory, config, state.geometry, float(state.runtime.dt), onset=True)

    def record(self, state, published_step):
        step = published_step - 1
        offset = step - self.start
        if -100 <= offset <= 2000:
            self.onset.record_if_due(state, published_step)
        if 0 <= offset <= 20_000 and offset % 100 == 0:
            fields = state.fields
            write_ring_block(
                self.directory / f"source_fields_{step:012d}.npz",
                step=np.int64(step), time_s=np.float64(step * self.onset.dt),
                n_e=-np.asarray(fields.rho_e) / EV, n_i=np.asarray(fields.rho_i) / EV,
                phi=np.asarray(fields.phi),
            )


def limit_source_block(config, done, count):
    """Stop at the next extra output or initial verification boundary."""
    if not (config.plasmatron_diagnostics or config.plasmatron_enabled):
        return count
    start = config.plasmatron_start_step
    if done <= start:
        count = min(count, start + 1 - done)
    if config.plasmatron_diagnostics:
        if done <= start + 2000:
            count = min(count, max(1, start - 100 + 1 - done))
        elif done <= start + 20_000:
            count = min(count, (start - done) % 100 + 1)
    return count
