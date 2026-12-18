"""Ion-only source. Calibrate a single initial packet, then run open loop."""
from __future__ import annotations

import math
from numbers import Integral

import jax
import jax.numpy as jnp
import numpy as np

from .config import EV
from .interpolation import linear_charge_deposition
from .particles import first_free_slots, write_particles
from .poisson import EPSILON_0, solve_poisson_direct


def validate_source(config, geometry):
    if not (config.plasmatron_enabled or config.plasmatron_diagnostics):
        return
    if not isinstance(config.plasmatron_start_step, Integral) or not 0 <= config.plasmatron_start_step < config.it_num:
        raise ValueError("plasmatron_start_step must be within the simulation")
    if config.plasmatron_diagnostics and not config.ring_dump_interval:
        raise ValueError("plasmatron diagnostics require ring recording")
    if config.plasmatron_enabled and (config.poisson_solver != "direct_inverse" or config.use_rho_filter):
        raise ValueError("plasmatron calibration requires direct_inverse and --disable-rho-filter")
    for value in (config.plasmatron_sigma_cells, config.plasmatron_current, config.plasmatron_ti_ev,
                  config.plasmatron_start_phi_v, config.plasmatron_radius_fraction):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("plasmatron parameters must be finite and positive")
    if not math.isfinite(config.plasmatron_theta_deg):
        raise ValueError("plasmatron angle must be finite")
    if (1 - config.plasmatron_radius_fraction) * geometry.radius_anode <= 3 * config.plasmatron_sigma_cells * geometry.dx:
        raise ValueError("plasmatron spot out to 3 sigma must fit inside the anode")
    if config.plasmatron_rate > config.max_ions:
        raise ValueError("plasmatron current exceeds the ion pool capacity per step")


def source_center(config, geometry):
    theta = math.radians(config.plasmatron_theta_deg)
    radius = config.plasmatron_radius_fraction * geometry.radius_anode
    return geometry.x_center + radius * math.cos(theta), geometry.y_center + radius * math.sin(theta)


def sample_ions(key, config, geometry, size):
    radial, angular, thermal = jax.random.split(key, 3)
    # Inverse CDF of a Rayleigh radius conditioned on r <= 3 sigma.
    u = jax.random.uniform(radial, (size,), dtype=jnp.float32)
    r = config.plasmatron_sigma_cells * geometry.dx * jnp.sqrt(-2 * jnp.log1p(-u * (1 - math.exp(-4.5))))
    theta = 2 * jnp.pi * jax.random.uniform(angular, (size,), dtype=jnp.float32)
    x0, y0 = source_center(config, geometry)
    velocity = jax.random.normal(thermal, (3, size), dtype=jnp.float32) * math.sqrt(
        config.plasmatron_ti_ev * EV / config.m_ion
    )
    return x0 + r * jnp.cos(theta), y0 + r * jnp.sin(theta), *velocity


def probe_stencil(config, nx):
    """Bilinear probes within one sigma on the source ring, plus two neighbours."""
    radius = config.plasmatron_radius_fraction * (nx - 1) / 2
    spacing = min(2 * np.pi / config.ring_n_theta, config.plasmatron_sigma_cells / radius)
    half = min(int(config.plasmatron_sigma_cells / (radius * spacing) + 1e-9),
               int(np.pi / spacing) - 1)
    angles = np.deg2rad(config.plasmatron_theta_deg) + spacing * np.arange(-half - 1, half + 2)
    x, y = nx / 2 + radius * np.cos(angles), nx / 2 + radius * np.sin(angles)
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    a, b = x - ix, y - iy
    indices = (ix * nx + iy)[:, None] + np.array([0, nx, 1, nx + 1])
    weights = np.stack(((1-a)*(1-b), a*(1-b), (1-a)*b, a*b), axis=1)
    return indices, weights.astype(np.float32)


def qualifying(values, target):
    center = values[1:-1]
    return (center >= target) & (center > values[:-2]) & (center > values[2:])


def initial_count(state, config, direct, x, y):
    """Compute the exact CIC response of each prefix of a fixed random sample.

    Only the inverse rows at the angular probes are needed. This avoids a full
    Poisson solve per trial and does not assume a monotonic peak location.
    """
    g, fields = state.geometry, state.fields
    nx = fields.phi.shape[0]
    q = EV * config.macro_particle_weight
    rho = (linear_charge_deposition(state.electrons, g, -q, fields.rho_e)
           + linear_charge_deposition(state.ions, g, q, fields.rho_i))
    background = solve_poisson_direct(rho, direct)
    nodes, weights = probe_stencil(config, nx)
    baseline = (background.ravel()[nodes] * weights).sum(axis=1)
    interior = direct.interior_indices
    # Extend the inverse by zero at grounded nodes.
    lookup = jnp.full(nx * nx, -1, jnp.int32).at[interior].set(jnp.arange(interior.size, dtype=jnp.int32))
    rows = lookup[nodes]
    green = (direct.inverse_operator[rows] * (weights * (rows >= 0))[:, :, None]).sum(axis=1)
    green = jnp.zeros((len(nodes), nx * nx), jnp.float32).at[:, interior].set(green)
    fx, fy = x / g.dx, y / g.dy
    ix, iy = jnp.floor(fx).astype(jnp.int32), jnp.floor(fy).astype(jnp.int32)
    a, b = fx - ix, fy - iy
    cell = ix * nx + iy
    response = ((1-a)*(1-b)*green[:, cell] + a*(1-b)*green[:, cell + nx]
                + (1-a)*b*green[:, cell + 1] + a*b*green[:, cell + nx + 1])
    profiles = baseline[:, None] + jnp.cumsum(response * (q / (EPSILON_0 * g.dx * g.dy)), axis=1)
    valid = qualifying(profiles, config.plasmatron_start_phi_v).any(axis=0)
    # A count above capacity signals a failed calibration to the host.
    return jnp.where(valid.any(), jnp.argmax(valid).astype(jnp.int32) + 1, x.size + 1)


def _insert(state, config, direct, initial, requested=0):
    size = config.max_ions if initial else math.ceil(config.plasmatron_rate)
    key = jax.random.fold_in(jax.random.PRNGKey(config.seed), 0x504C4153)
    key = jax.random.fold_in(jax.random.fold_in(key, state.step), int(initial))
    samples = sample_ions(key, config, state.geometry, size)
    if initial:
        requested = initial_count(state, config, direct, *samples[:2])
    indices, free = first_free_slots(state.ions.alive, size)
    valid = free & (jnp.arange(size) < requested)
    actual = valid.sum(dtype=jnp.int32)
    ions = write_particles(state.ions, indices, valid, *samples)
    c = state.counters
    c = c._replace(
        plasmatron_initial=actual if initial else c.plasmatron_initial,
        plasmatron_continuous=c.plasmatron_continuous if initial else c.plasmatron_continuous + actual,
        plasmatron_missing=c.plasmatron_missing + requested - actual,
    )
    return state._replace(ions=ions, counters=c)


def inject(state, config, direct):
    """Called before deposition. Keep the background random stream unchanged."""
    start = config.plasmatron_start_step
    state = jax.lax.cond(state.step == start, lambda s: _insert(s, config, direct, True), lambda s: s, state)
    target = state.plasmatron_remainder + jnp.where(state.step >= start, config.plasmatron_rate, 0.0)
    count = jnp.floor(target).astype(jnp.int32)
    state = state._replace(plasmatron_remainder=target - count)
    return jax.lax.cond(count > 0, lambda s: _insert(s, config, direct, False, count), lambda s: s, state)


def check_source(state, config, published_step):
    if not config.plasmatron_enabled or published_step <= config.plasmatron_start_step:
        return
    missing = int(state.counters.plasmatron_missing)
    if missing:
        raise RuntimeError(f"Plasmatron injection failed by step {published_step}: {missing} missing ions. "
                           "Check the ion pool capacity and the requested initial peak.")
    if published_step == config.plasmatron_start_step + 1:
        phi = np.asarray(state.fields.phi)
        nodes, weights = probe_stencil(config, phi.shape[0])
        profile = (phi.ravel()[nodes] * weights).sum(axis=1)
        if not qualifying(profile, config.plasmatron_start_phi_v).any():
            raise RuntimeError(f"Initial plasmatron peak failed verification: {profile} V")
