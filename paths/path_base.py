"""
path_base.py
============
Abstract base classes for the drone MPCC path layer.

Design mirrors PathWeaver's three-primitive structure:
    HermiteSpline  →  SplineBase   (geometry + arc-length)
    FrenetFrame    →  FrameResult  (Bishop moving frame at a query point)
    Tunnel         →  TunnelResult (four halfspace constraints + Jacobians)

All coordinates are in **ENU** (x=East, y=North, z=Up).
PathWeaver's YAML uses AirSim NED; SplinePath converts on load.

Arc-length parameter:
    s ∈ [0, total_length]   metres along the centreline.
    This maps directly to the MPCC progress variable θ.

Cubic polynomial coefficient convention:
    P_local(u) = a0 + a1*u + a2*u² + a3*u³,   u ∈ [0, ds]
    get_local_coefficients(s) returns 12 floats:
        [a0x, a1x, a2x, a3x,
         a0y, a1y, a2y, a3y,
         a0z, a1z, a2z, a3z]
    evaluated around arc-length s so the acados parameter vector
    can reconstruct P(θ) ≈ P_local(θ − s_left) for nodes near s.

Dependencies: numpy only (no acados / casadi here).
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Data containers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FrameResult:
    """
    Moving Frenet-Serret frame at arc-length s, computed by Bishop
    parallel transport (twist-free, avoids artificial rotation at
    inflection points).

    Mirrors PathWeaver's ``Frame`` struct: {t, n, b, position, s}.

    All vectors are unit vectors in ENU world frame.
    """
    s:        float            # arc-length at which frame was computed [m]
    position: np.ndarray       # centreline point P(s)          shape (3,)
    tangent:  np.ndarray       # unit tangent  t̂ = dP/ds / |dP/ds|  shape (3,)
    normal:   np.ndarray       # unit normal   n̂  (Bishop)           shape (3,)
    binormal: np.ndarray       # unit binormal b̂ = t̂ × n̂             shape (3,)

    def is_orthonormal(self, tol: float = 1e-8) -> bool:
        """Return True if {t, n, b} form a right-handed orthonormal frame."""
        t, n, b = self.tangent, self.normal, self.binormal
        checks = [
            abs(np.dot(t, t) - 1.0) < tol,
            abs(np.dot(n, n) - 1.0) < tol,
            abs(np.dot(b, b) - 1.0) < tol,
            abs(np.dot(t, n))       < tol,
            abs(np.dot(t, b))       < tol,
            abs(np.dot(n, b))       < tol,
            np.linalg.norm(np.cross(t, n) - b) < tol,   # right-handed
        ]
        return all(checks)

    def project(self, point: np.ndarray) -> np.ndarray:
        """
        Project a world-frame point into the local frame.
        Returns [along_tangent, along_normal, along_binormal] (dn, dt, db).
        Mirrors FrenetFrame::projectToFrame().
        """
        delta = point - self.position
        return np.array([
            np.dot(delta, self.tangent),
            np.dot(delta, self.normal),
            np.dot(delta, self.binormal),
        ])


@dataclass
class TunnelConstraints:
    """
    Four halfspace distances from the tunnel walls at a given (position, s).

    All four ≥ 0  ↔  drone is inside the tunnel.
    Mirrors PathWeaver's ``TunnelConstraints`` struct.

    The four constraints correspond to:
        c1 : +normal  wall  (right of centreline in Bishop frame)
        c2 : -normal  wall  (left)
        c3 : +binormal wall (top  in world-upward sense)
        c4 : -binormal wall (bottom)
    """
    c1: float
    c2: float
    c3: float
    c4: float

    def is_feasible(self) -> bool:
        """Return True if the point is strictly inside the tunnel."""
        return self.c1 >= 0 and self.c2 >= 0 and self.c3 >= 0 and self.c4 >= 0

    def min_margin(self) -> float:
        """Smallest margin to any wall (negative = violated)."""
        return min(self.c1, self.c2, self.c3, self.c4)

    def as_array(self) -> np.ndarray:
        return np.array([self.c1, self.c2, self.c3, self.c4])


@dataclass
class TunnelParams:
    """
    Tunnel geometry configuration.
    Mirrors PathWeaver's ``TunnelParams`` struct.

    Attributes
    ----------
    Wn       : nominal half-width between gates [m]
    Wgate    : half-width at gate opening [m]
    sigmoidK : sigmoid steepness (higher = sharper transition)
    sigmoidD : onset distance from gate centre [m]
    """
    Wn:        float = 1.5
    Wgate:     float = 0.45
    sigmoidK:  float = 5.0
    sigmoidD:  float = 0.5


# ─────────────────────────────────────────────────────────────────────────────
# Abstract base class
# ─────────────────────────────────────────────────────────────────────────────

class PathBase(ABC):
    """
    Abstract base for all path representations used by the MPCC.

    Concrete implementations must override every abstract method.
    SplinePath (spline_path.py) is the primary implementation.

    Arc-length s is the canonical progress variable — it maps directly
    to the MPCC virtual parameter θ.
    """

    # ── Geometry ──────────────────────────────────────────────────────────

    @abstractmethod
    def position(self, s: float) -> np.ndarray:
        """
        Centreline position P(s) in ENU world frame.

        Parameters
        ----------
        s : float
            Arc-length [m], clamped to [0, total_length].

        Returns
        -------
        np.ndarray, shape (3,)
        """

    @abstractmethod
    def tangent(self, s: float) -> np.ndarray:
        """
        Unit tangent vector t̂(s) = dP/ds / |dP/ds|.

        Returns
        -------
        np.ndarray, shape (3,)  — unit vector
        """

    @abstractmethod
    def frame(self, s: float) -> FrameResult:
        """
        Full Bishop moving frame at arc-length s.

        Returns
        -------
        FrameResult with orthonormal {tangent, normal, binormal}.
        """

    @abstractmethod
    def curvature(self, s: float) -> float:
        """
        Signed curvature κ(s) = |d²P/ds²| [1/m].
        """

    # ── Path coefficient extraction (for acados parameter vector) ─────────

    @abstractmethod
    def get_local_coefficients(self, s: float) -> np.ndarray:
        """
        Cubic polynomial coefficients for the path segment containing s.

        The polynomial is parameterised by local arc-length u = s - s_left,
        where s_left is the left endpoint of the segment:

            P_x(u) = a0x + a1x·u + a2x·u² + a3x·u³
            P_y(u) = a0y + a1y·u + a2y·u² + a3y·u³
            P_z(u) = a0z + a1z·u + a2z·u² + a3z·u³

        The 12 coefficients are packed as:
            [a0x, a1x, a2x, a3x,
             a0y, a1y, a2y, a3y,
             a0z, a1z, a2z, a3z]

        This vector is set directly into acados' model.p at each
        shooting node.

        Returns
        -------
        np.ndarray, shape (12,)
        """

    @abstractmethod
    def segment_start(self, s: float) -> float:
        """
        Arc-length s_left of the segment boundary to the left of s.
        Used to compute u = s - s_left for local polynomial evaluation.
        """

    # ── Tunnel ────────────────────────────────────────────────────────────

    @abstractmethod
    def tunnel_width(self, s: float) -> float:
        """
        Half-width of the prismatic tunnel at arc-length s [m].
        Sigmoid-blended between Wn (mid-segment) and Wgate (at gates).
        Mirrors PathWeaver's Tunnel::width().
        """

    @abstractmethod
    def tunnel_constraints(
        self,
        position: np.ndarray,
        s: float,
    ) -> TunnelConstraints:
        """
        Four halfspace distances for a drone at world-frame position,
        evaluated against the tunnel cross-section at arc-length s.

        Mirrors PathWeaver's Tunnel::evaluate().

        Returns
        -------
        TunnelConstraints — all four ≥ 0 means inside tunnel.
        """

    @abstractmethod
    def tunnel_position_jacobian(self, s: float) -> np.ndarray:
        """
        ∂c/∂position — Jacobian of the four constraints w.r.t. world
        position [4×3].
        Mirrors PathWeaver's Tunnel::positionJacobian().
        Used by the acados OCP for constraint linearisation.
        """

    @abstractmethod
    def tunnel_theta_jacobian(
        self,
        position: np.ndarray,
        s: float,
    ) -> np.ndarray:
        """
        ∂c/∂s — Jacobian of the four constraints w.r.t. arc-length s
        [shape (4,)].
        Mirrors PathWeaver's Tunnel::thetaJacobian().
        """

    # ── Metadata ──────────────────────────────────────────────────────────

    @property
    @abstractmethod
    def total_length(self) -> float:
        """Total arc-length of the path [m]."""

    @property
    @abstractmethod
    def num_gates(self) -> int:
        """Number of gate waypoints."""

    @abstractmethod
    def gate_arc_lengths(self) -> np.ndarray:
        """
        Arc-length of each gate waypoint [m].
        Shape: (num_gates,).
        """

    # ── Convenience helpers (concrete, built on abstract methods) ─────────

    def get_start_state(self, height_offset: float = 0.0) -> np.ndarray:
        """
        Return a 13-element state vector initialised at the path start.
        Orientation = identity quaternion (level hover).
        Useful for initialising the acados solver at episode start.
        """
        from models.quadrotor_model import NX, IDX_QW, IDX_PZ
        x0 = np.zeros(NX)
        p0 = self.position(0.0)
        x0[:3]     = p0
        x0[:3][2] += height_offset
        x0[IDX_QW] = 1.0   # identity quaternion
        return x0

    def is_inside_tunnel(self, position: np.ndarray, s: float) -> bool:
        """Convenience wrapper around tunnel_constraints().is_feasible()."""
        return self.tunnel_constraints(position, s).is_feasible()

    def clamp_s(self, s: float) -> float:
        """Clamp s to the valid domain [0, total_length]."""
        return float(np.clip(s, 0.0, self.total_length))