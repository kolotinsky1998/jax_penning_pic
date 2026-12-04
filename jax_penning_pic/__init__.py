"""JAX implementation of a Penning-discharge PIC scenario."""

from .config import SimulationConfig, default_config
__all__ = ["SimulationConfig", "default_config", "run_simulation"]


def __getattr__(name: str):
    if name == "run_simulation":
        from .simulation_circle_gyro_new import run_simulation

        return run_simulation
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
