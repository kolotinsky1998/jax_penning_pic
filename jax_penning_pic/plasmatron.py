"""Continuous current-driven ion source."""
from __future__ import annotations

import math
from numbers import Integral

import jax
import jax.numpy as jnp

from .config import EV
from .particles import first_free_slots, write_particles


def validate_source(config, geometry):
    if not (config.plasmatron_enabled or config.plasmatron_diagnostics):
        return
    if not isinstance(config.plasmatron_start_step, Integral) or not 0 <= config.plasmatron_start_step < config.it_num:
        raise ValueError("plasmatron_start_step must be within the simulation")
    if config.plasmatron_diagnostics and not config.ring_dump_interval:
        raise ValueError("plasmatron diagnostics require ring recording")
    for value in (config.plasmatron_sigma_cells, config.plasmatron_current, config.plasmatron_ti_ev,
                  config.plasmatron_radius_fraction):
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


def _insert(state, config, requested):
    size = math.ceil(config.plasmatron_rate)
    key = jax.random.fold_in(jax.random.PRNGKey(config.seed), 0x504C4153)
    key = jax.random.fold_in(jax.random.fold_in(key, state.step), 0)
    samples = sample_ions(key, config, state.geometry, size)
    indices, free = first_free_slots(state.ions.alive, size)
    valid = free & (jnp.arange(size) < requested)
    actual = valid.sum(dtype=jnp.int32)
    ions = write_particles(state.ions, indices, valid, *samples)
    counters = state.counters._replace(
        plasmatron_continuous=state.counters.plasmatron_continuous + actual,
        plasmatron_missing=state.counters.plasmatron_missing + requested - actual,
    )
    return state._replace(ions=ions, counters=counters)


def inject(state, config):
    """Accumulate only the specified current, starting at the switch-on step."""
    rate = jnp.where(state.step >= config.plasmatron_start_step, config.plasmatron_rate, 0.0)
    target = state.plasmatron_remainder + rate
    count = jnp.floor(target).astype(jnp.int32)
    state = state._replace(plasmatron_remainder=target - count)
    return jax.lax.cond(count > 0, lambda s: _insert(s, config, count), lambda s: s, state)


def check_source(state, config, published_step):
    if not config.plasmatron_enabled or published_step <= config.plasmatron_start_step:
        return
    missing = int(state.counters.plasmatron_missing)
    if missing:
        raise RuntimeError(f"Plasmatron injection failed by step {published_step}: {missing} missing ions. "
                           "Check the ion pool capacity.")
