"""
plant_acados.py
===============
AcadosSimSolver-based plant — the fast, pure-math simulation plant.

This integrates the CasADi ODE forward by exactly one timestep dt using
an acados-generated RK4 integrator. It is used for:
  - Phase 1 testing (dynamics verification)
  - Phase 4 closed-loop development (fast iteration)
  - Phase 7 TuRBO weight tuning (~0.1 ms/step, 100 evals in ~20 min)

PlantInterface API (abstract base):
    reset(x0)              → x: np.ndarray
    get_state()            → x: np.ndarray
    send_control(u, dt)    → x: np.ndarray
    has_crashed()          → bool

There is zero model mismatch here — the integrator uses the exact same
dynamics as the acados OCP. This is intentional during early development.
Model mismatch is introduced by switching to AirSimPlant (Phase 8).

Dependencies
------------
    acados (built + LD_LIBRARY_PATH set)
    pip install casadi acados-template numpy
"""

from __future__ import annotations

import os
import shutil
import tempfile
from typing import Optional

import numpy as np
from acados_template import AcadosSim, AcadosSimSolver

from models.quadrotor_model import (
    export_quadrotor_model,
    hover_state,
    hover_control,
    NX, NU,
    IDX_PX, IDX_PY, IDX_PZ,
    IDX_QW, IDX_QX, IDX_QY, IDX_QZ,
)


# ─────────────────────────────────────────────────────────────────────────────
# Abstract base class (minimal — avoids abc import complexity)
# ─────────────────────────────────────────────────────────────────────────────

class PlantInterface:
    """
    Abstract interface for any plant (simulation or hardware).
    All plants must implement these four methods so that closed_loop.py
    works identically regardless of which plant is active.
    """

    def reset(self, x0: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def get_state(self) -> np.ndarray:
        raise NotImplementedError

    def send_control(self, u: np.ndarray, dt: float) -> np.ndarray:
        raise NotImplementedError

    def has_crashed(self) -> bool:
        raise NotImplementedError


# ─────────────────────────────────────────────────────────────────────────────
# Crash detection configuration
# ─────────────────────────────────────────────────────────────────────────────

class CrashDetector:
    """
    Simple bounds-based crash detection for the acados plant.
    AirSimPlant uses the Unreal collision API instead.
    """

    def __init__(
        self,
        min_altitude: float  = 0.05,   # m  — below this = ground impact
        max_position: float  = 300.0,  # m  — outside this cube = lost
        max_velocity: float  = 30.0,   # m/s — above this = likely uncontrolled
        max_rate: float      = 20.0,   # rad/s — above this = likely tumbling
    ):
        self.min_altitude = min_altitude
        self.max_position = max_position
        self.max_velocity = max_velocity
        self.max_rate     = max_rate

    def check(self, x: np.ndarray) -> bool:
        """Return True if the state indicates a crash."""
        p = x[IDX_PX:IDX_PZ + 1]
        v = x[7:10]
        w = x[10:13]

        if x[IDX_PZ] < self.min_altitude:
            return True
        if np.any(np.abs(p) > self.max_position):
            return True
        if np.linalg.norm(v) > self.max_velocity:
            return True
        if np.linalg.norm(w) > self.max_rate:
            return True

        return False


# ─────────────────────────────────────────────────────────────────────────────
# Main plant class
# ─────────────────────────────────────────────────────────────────────────────

class AcadosSimPlant(PlantInterface):
    """
    Fast simulation plant using acados' RK4 integrator.

    Parameters
    ----------
    dt : float
        Integration timestep [s]. Must match the OCP dt (default 0.02 s = 50 Hz).
    num_stages : int
        Number of Runge-Kutta stages. 4 = classical RK4.
    num_steps : int
        Number of RK4 sub-steps per call to send_control().
        num_steps=1 with num_stages=4 is standard RK4 at the full dt.
        num_steps=2 halves the effective step size (more accurate but slower).
    mass, gravity : float
        Drone physical parameters — must match what the OCP uses.
    crash_detector : CrashDetector or None
        If None, a default CrashDetector is constructed.
    build_dir : str or None
        Directory for acados C code generation. If None, a temp directory is used
        and cleaned up when the plant is destroyed.

    Example
    -------
    >>> plant = AcadosSimPlant(dt=0.02)
    >>> x0 = hover_state(height=1.0)
    >>> x = plant.reset(x0)
    >>> u = hover_control()
    >>> for _ in range(50):
    ...     x = plant.send_control(u, 0.02)
    >>> print(f"altitude after 1s: {x[IDX_PZ]:.3f} m")  # should be ~1.0
    """

    def __init__(
        self,
        dt: float               = 0.02,
        num_stages: int         = 4,
        num_steps: int          = 1,
        mass: float             = 0.5,
        gravity: float          = 9.81,
        crash_detector: Optional[CrashDetector] = None,
        build_dir: Optional[str] = None,
        verbose: bool           = False,
    ):
        self.dt       = dt
        self._state   = np.zeros(NX)
        self._crashed = False
        self._crash   = crash_detector or CrashDetector()
        self._verbose = verbose

        # ── Handle build directory ──────────────────────────────────────
        self._owns_build_dir = build_dir is None
        if self._owns_build_dir:
            self._build_dir = tempfile.mkdtemp(prefix="acados_sim_plant_")
        else:
            self._build_dir = build_dir
            os.makedirs(self._build_dir, exist_ok=True)

        # ── Build AcadosSim ─────────────────────────────────────────────
        sim               = AcadosSim()
        sim.model         = export_quadrotor_model(mass=mass, gravity=gravity,
                                                   name="quadrotor_sim")
        sim.solver_options.T                  = dt
        sim.solver_options.integrator_type    = "ERK"
        sim.solver_options.num_stages         = num_stages
        sim.solver_options.num_steps          = num_steps
        sim.solver_options.newton_iter        = 3
        sim.solver_options.sens_forw          = False  # no sensitivities needed

        if not verbose:
            sim.solver_options.print_level = 0

        # ── Compile and load ────────────────────────────────────────────
        original_dir = os.getcwd()
        try:
            os.chdir(self._build_dir)
            self._integrator = AcadosSimSolver(sim, json_file="sim_plant.json",
                                               verbose=verbose)
        finally:
            os.chdir(original_dir)

        if verbose:
            print(f"[AcadosSimPlant] Integrator built in {self._build_dir}")

    # ── PlantInterface implementation ────────────────────────────────────────

    def reset(self, x0: np.ndarray) -> np.ndarray:
        """
        Reset the plant to state x0.

        Parameters
        ----------
        x0 : np.ndarray, shape (13,)
            Desired initial state.  Quaternion will be normalised automatically.

        Returns
        -------
        x : np.ndarray, shape (13,)
            Actual initial state (after quaternion normalisation).
        """
        x0 = np.asarray(x0, dtype=np.float64).copy()

        # Normalise quaternion
        q = x0[IDX_QW:IDX_QZ + 1]
        q_norm = np.linalg.norm(q)
        if q_norm < 1e-9:
            raise ValueError("Initial quaternion has near-zero norm — check x0.")
        x0[IDX_QW:IDX_QZ + 1] = q / q_norm

        self._state   = x0.copy()
        self._crashed = False
        return self._state.copy()

    def get_state(self) -> np.ndarray:
        """Return a copy of the current state vector."""
        return self._state.copy()

    def send_control(self, u: np.ndarray, dt: float) -> np.ndarray:
        """
        Apply control u for duration dt and advance the integrator.

        Note: dt is accepted as a parameter to match the PlantInterface
        signature, but the integrator was built with a fixed timestep.
        Passing a different dt will raise a warning; call reset() or
        rebuild with the new dt instead.

        Parameters
        ----------
        u : np.ndarray, shape (4,)
            Rotor thrusts [N].
        dt : float
            Timestep — should match the dt used at construction.

        Returns
        -------
        x_next : np.ndarray, shape (13,)
            State after integration.
        """
        if abs(dt - self.dt) > 1e-6:
            import warnings
            warnings.warn(
                f"send_control dt={dt:.4f} differs from plant dt={self.dt:.4f}. "
                "Integrator uses the fixed dt from construction.",
                stacklevel=2,
            )

        u = np.asarray(u, dtype=np.float64).flatten()
        if u.shape != (NU,):
            raise ValueError(f"Control must have shape ({NU},), got {u.shape}")

        # Set state and control, then integrate one step
        self._integrator.set("x", self._state)
        self._integrator.set("u", u)

        status = self._integrator.solve()
        if status != 0:
            import warnings
            warnings.warn(
                f"AcadosSimSolver returned status {status} (expected 0). "
                "State may be unreliable.",
                stacklevel=2,
            )

        self._state = self._integrator.get("x").flatten()

        # Re-normalise quaternion to prevent drift over long episodes
        q     = self._state[IDX_QW:IDX_QZ + 1]
        q_norm = np.linalg.norm(q)
        if q_norm > 1e-9:
            self._state[IDX_QW:IDX_QZ + 1] = q / q_norm

        # Update crash flag
        if not self._crashed:
            self._crashed = self._crash.check(self._state)

        return self._state.copy()

    def has_crashed(self) -> bool:
        """
        Return True if the drone has violated any safety bound since the last reset().
        Once True, it stays True until reset() is called.
        """
        return self._crashed

    # ── Convenience / diagnostics ────────────────────────────────────────────

    def get_quaternion_norm(self) -> float:
        """Useful for debugging quaternion drift."""
        q = self._state[IDX_QW:IDX_QZ + 1]
        return float(np.linalg.norm(q))

    def get_altitude(self) -> float:
        return float(self._state[IDX_PZ])

    def get_position(self) -> np.ndarray:
        return self._state[IDX_PX:IDX_PZ + 1].copy()

    def get_velocity(self) -> np.ndarray:
        return self._state[7:10].copy()

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def __del__(self):
        """Clean up temp build directory if we own it."""
        if self._owns_build_dir and os.path.exists(self._build_dir):
            try:
                shutil.rmtree(self._build_dir)
            except Exception:
                pass

    def __repr__(self) -> str:
        return (
            f"AcadosSimPlant(dt={self.dt}, "
            f"crashed={self._crashed}, "
            f"alt={self.get_altitude():.2f}m)"
        )