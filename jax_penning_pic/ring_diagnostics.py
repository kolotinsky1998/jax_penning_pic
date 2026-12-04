"""Sample the deposited species densities on fixed rings."""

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
def _sample_densities(rho_e, rho_i, ix, iy, weights):
    e = jnp.sum(rho_e[ix, iy] * weights, axis=-1)
    i = jnp.sum(rho_i[ix, iy] * weights, axis=-1)
    return jnp.stack((-e / EV, i / EV))


class RingRecorder:
    def __init__(self, directory: Path, config: SimulationConfig, geometry: GeometryState, dt: float):
        self.directory = directory
        self.interval = config.ring_dump_interval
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
        self.densities: list[np.ndarray] = []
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
        densities = _sample_densities(fields.rho_e, fields.rho_i, self.ix, self.iy, self.weights)
        self.steps.append(published_step - 1)
        self.densities.append(np.asarray(jax.device_get(densities), dtype=np.float32))
        self.sample_count += 1
        if len(self.steps) == BLOCK_SAMPLES:
            self.flush()

    def flush(self) -> None:
        if not self.steps:
            return
        step = np.asarray(self.steps, dtype=np.int64)
        values = np.stack(self.densities)
        write_ring_block(
            self.directory / f"ring_{step[0]:012d}.npz", step=step, time_s=step * self.dt,
            n_e=values[:, 0], n_i=values[:, 1],
        )
        self.steps.clear()
        self.densities.clear()

    def finish(self, final_step: int) -> None:
        self.flush()
        write_json(self.directory / "ring_complete.json", {
            "schema_version": RING_SCHEMA_VERSION,
            "sample_count": self.sample_count,
            "final_step": final_step,
        })
