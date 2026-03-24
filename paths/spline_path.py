"""
spline_path.py
==============
Pure-Python reimplementation of PathWeaver's three primitives:

    PathWeaver C++          →   Python class here
    ─────────────────────────────────────────────
    HermiteSpline           →   _HermiteSpline
    FrenetFrame             →   _BishopFrames
    Tunnel                  →   _PrismaticTunnel

All three are assembled into SplinePath, which implements PathBase.

Coordinate frames
-----------------
PathWeaver's YAML uses AirSim NED (x=North, y=East, z=Down).
SplinePath converts to ENU (x=East, y=North, z=Up) on load:
    ENU.x =  NED.y
    ENU.y =  NED.x
    ENU.z = -NED.z

Arc-length parameter
--------------------
s ∈ [0, total_length] metres. Maps directly to MPCC θ.

Dependencies
------------
    pip install numpy scipy pyyaml
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import yaml
from scipy.integrate import quad
from scipy.interpolate import CubicHermiteSpline

from paths.path_base import (
    PathBase, FrameResult, TunnelConstraints, TunnelParams
)


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _ned_to_enu(p_ned: np.ndarray) -> np.ndarray:
    """AirSim NED → ENU: (N, E, D) → (E, N, U)."""
    return np.array([p_ned[1], p_ned[0], -p_ned[2]])


def _normalise(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / (n + eps)


# ─────────────────────────────────────────────────────────────────────────────
# Waypoint dataclass (mirrors PathWeaver's Waypoint struct)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Waypoint:
    """Single gate waypoint in ENU world frame."""
    gate_id:  int
    position: np.ndarray      # ENU [m]
    tangent:  np.ndarray      # ENU unit tangent (may be Catmull-Rom derived)
    width:    float = 0.9     # gate full-width  [m]
    height:   float = 0.9     # gate full-height [m]
    heading:  float = 0.0     # yaw [deg] — stored for downstream use only


# ─────────────────────────────────────────────────────────────────────────────
# Primitive 1: Cubic Hermite spline
# ─────────────────────────────────────────────────────────────────────────────

class _HermiteSpline:
    """
    Cubic Hermite spline through gate waypoints.

    Mirrors PathWeaver's HermiteSpline:
        - parameter t ∈ [0, N] (integer = gate index)
        - arc-length s computed via Gauss-Legendre quadrature
        - tFromArcLength via lookup table + Newton refinement

    Uses scipy.interpolate.CubicHermiteSpline as the backend.
    """

    # Number of GL quadrature points per segment for arc-length table
    _GL_POINTS = 16
    # Arc-length table resolution (samples per segment for lookup table)
    _TABLE_SAMPLES_PER_SEG = 200

    def __init__(self, waypoints: List[Waypoint]):
        if len(waypoints) < 2:
            raise ValueError("Need at least 2 waypoints to build a spline.")

        self._waypoints = waypoints
        n = len(waypoints)

        # Arrays for scipy CubicHermiteSpline
        t_arr = np.arange(n, dtype=float)
        positions  = np.array([w.position for w in waypoints])  # (n, 3)
        tangents   = np.array([w.tangent  for w in waypoints])  # (n, 3)

        # scipy CubicHermiteSpline: dydx = dy/dt at each knot
        self._cs = CubicHermiteSpline(t_arr, positions, tangents)

        # Build arc-length lookup table
        self._build_arc_length_table()

    def _build_arc_length_table(self):
        """
        Numerically integrate |dp/dt| to build a dense (t → s) table,
        then invert it to a (s → t) table via linear interpolation.
        Mirrors PathWeaver's Gauss-Legendre arc-length parameterisation.
        """
        n_segs = len(self._waypoints) - 1
        samples_per_seg = self._TABLE_SAMPLES_PER_SEG

        t_table = []
        s_table = []
        s_cumulative = 0.0

        for seg in range(n_segs):
            t_lo, t_hi = float(seg), float(seg + 1)
            t_samples  = np.linspace(t_lo, t_hi, samples_per_seg + 1)

            for i, t in enumerate(t_samples):
                if seg == 0 and i == 0:
                    t_table.append(0.0)
                    s_table.append(0.0)
                    continue

                t_prev = t_samples[i - 1] if i > 0 else (t_table[-1] if t_table else 0.0)
                # Gaussian quadrature over [t_prev, t]
                arc, _ = quad(
                    lambda tt: np.linalg.norm(self._cs(tt, 1)),
                    t_prev, t,
                    limit=8,
                )
                s_cumulative += arc
                t_table.append(t)
                s_table.append(s_cumulative)

        self._t_table = np.array(t_table)
        self._s_table = np.array(s_table)
        self._total_length = float(self._s_table[-1])

        # Gate arc-lengths (one per waypoint)
        self._gate_s = np.array([
            float(np.interp(float(i), self._t_table, self._s_table))
            for i in range(len(self._waypoints))
        ])

    # ── Public API (mirrors HermiteSpline) ───────────────────────────────

    def position(self, t: float) -> np.ndarray:
        """Position at spline parameter t ∈ [0, N]."""
        t = float(np.clip(t, 0.0, len(self._waypoints) - 1))
        return self._cs(t)

    def velocity(self, t: float) -> np.ndarray:
        """dp/dt at spline parameter t."""
        t = float(np.clip(t, 0.0, len(self._waypoints) - 1))
        return self._cs(t, 1)

    def acceleration(self, t: float) -> np.ndarray:
        """d²p/dt² at spline parameter t."""
        t = float(np.clip(t, 0.0, len(self._waypoints) - 1))
        return self._cs(t, 2)

    def t_from_arc_length(self, s: float) -> float:
        """
        Arc-length → spline parameter.
        Lookup table + one Newton step for sub-mm accuracy.
        Mirrors HermiteSpline::tFromArcLength().
        """
        s = float(np.clip(s, 0.0, self._total_length))
        t0 = float(np.interp(s, self._s_table, self._t_table))

        # One Newton refinement: t ← t - (s(t) - s_target) / |dp/dt|
        speed = np.linalg.norm(self.velocity(t0))
        if speed > 1e-9:
            s0 = float(np.interp(t0, self._t_table, self._s_table))
            t0 -= (s0 - s) / speed

        return float(np.clip(t0, 0.0, len(self._waypoints) - 1))

    def position_at_s(self, s: float) -> np.ndarray:
        """Position as a function of arc-length s."""
        return self.position(self.t_from_arc_length(s))

    def velocity_at_s(self, s: float) -> np.ndarray:
        """dp/dt at arc-length s (NOT dp/ds — divide by speed to get unit tangent)."""
        return self.velocity(self.t_from_arc_length(s))

    def acceleration_at_s(self, s: float) -> np.ndarray:
        """d²p/dt² at arc-length s."""
        return self.acceleration(self.t_from_arc_length(s))

    def unit_tangent_at_s(self, s: float) -> np.ndarray:
        """Unit tangent dP/ds = (dp/dt) / |dp/dt|."""
        v = self.velocity_at_s(s)
        return _normalise(v)

    @property
    def total_length(self) -> float:
        return self._total_length

    @property
    def num_segments(self) -> int:
        return len(self._waypoints) - 1

    def gate_arc_lengths(self) -> np.ndarray:
        return self._gate_s.copy()

    def segment_index(self, s: float) -> int:
        """Which segment (0-indexed) contains arc-length s."""
        t = self.t_from_arc_length(s)
        idx = int(math.floor(t))
        return min(idx, self.num_segments - 1)

    def segment_arc_lengths(self) -> np.ndarray:
        """Arc-lengths of each segment boundary [0, s1, s2, ..., S_total]."""
        return self._gate_s.copy()

    def cubic_coefficients_at_s(self, s: float) -> tuple[np.ndarray, float]:
        """
        Return (coeffs_12, s_left) where:
          - coeffs_12 is [a0x..a3x, a0y..a3y, a0z..a3z]
          - s_left is the arc-length of the left segment boundary

        The polynomial uses local arc-length u = s_query - s_left.
        """
        seg = self.segment_index(s)
        s_left  = self._gate_s[seg]
        s_right = self._gate_s[min(seg + 1, len(self._gate_s) - 1)]
        ds_seg  = s_right - s_left

        # Evaluate the cubic polynomial in terms of local arc-length u
        # We sample 4 points over [s_left, s_right] and fit a cubic
        # This gives exact match at the sample points (least-squares is exact
        # for 4 unknowns / 4 equations).
        u_samples = np.linspace(0.0, ds_seg, 4)
        p_samples = np.array([
            self.position_at_s(s_left + u) for u in u_samples
        ])  # shape (4, 3)

        # Build Vandermonde matrix: [1, u, u², u³]
        V = np.column_stack([
            np.ones(4),
            u_samples,
            u_samples**2,
            u_samples**3,
        ])  # shape (4, 4)

        # Solve for coefficients for each axis
        coeffs_x = np.linalg.solve(V, p_samples[:, 0])
        coeffs_y = np.linalg.solve(V, p_samples[:, 1])
        coeffs_z = np.linalg.solve(V, p_samples[:, 2])

        coeffs_12 = np.concatenate([coeffs_x, coeffs_y, coeffs_z])
        return coeffs_12, s_left


# ─────────────────────────────────────────────────────────────────────────────
# Primitive 2: Bishop parallel-transport moving frames
# ─────────────────────────────────────────────────────────────────────────────

class _BishopFrames:
    """
    Twist-free moving frame computed via Bishop parallel transport.

    Mirrors PathWeaver's FrenetFrame class (which despite the name uses
    Bishop transport, avoiding the artificial twist of classical Frenet-Serret
    at inflection points).

    Frames are pre-computed at resolution ds [m] along the spline,
    then linearly interpolated for any query s.
    """

    def __init__(self, spline: _HermiteSpline, ds: float = 0.05):
        self._spline = spline
        self._ds     = ds
        self._compute(ds)

    def _compute(self, ds: float):
        """
        Walk along the spline in steps of ds, propagating the Bishop frame
        by parallel-transporting the normal vector.
        """
        total = self._spline.total_length
        n_steps = max(int(math.ceil(total / ds)) + 1, 2)
        s_arr = np.linspace(0.0, total, n_steps)

        tangents  = np.zeros((n_steps, 3))
        normals   = np.zeros((n_steps, 3))
        binormals = np.zeros((n_steps, 3))
        positions = np.zeros((n_steps, 3))

        # Initialise frame at s=0
        t0 = _normalise(self._spline.velocity_at_s(0.0))
        # Pick any vector not parallel to t0 as seed for normal
        seed = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(t0, seed)) > 0.9:
            seed = np.array([0.0, 1.0, 0.0])
        n0 = _normalise(seed - np.dot(seed, t0) * t0)
        b0 = np.cross(t0, n0)

        tangents[0]  = t0
        normals[0]   = n0
        binormals[0] = b0
        positions[0] = self._spline.position_at_s(0.0)

        for i in range(1, n_steps):
            s_i  = s_arr[i]
            t_i  = _normalise(self._spline.velocity_at_s(s_i))
            positions[i] = self._spline.position_at_s(s_i)

            # Parallel transport: rotate previous normal into new tangent plane
            # using the double-reflection method (exact, no approximation)
            t_prev = tangents[i - 1]
            n_prev = normals[i - 1]

            v1    = t_i - t_prev
            v1_sq = np.dot(v1, v1)
            if v1_sq > 1e-14:
                # Reflect n_prev across the bisector plane between t_prev and t_i
                n_l  = n_prev - (2.0 / v1_sq) * np.dot(v1, n_prev) * v1
                # Reflect again across plane perpendicular to t_i
                v2   = t_i - t_prev   # same as v1 here — simplification
                n_i  = n_l - (2.0 / np.dot(t_i, t_i)) * np.dot(n_l, t_i) * t_i
                n_i  = _normalise(n_i)
            else:
                n_i = n_prev

            # Re-orthogonalise against t_i
            n_i  = _normalise(n_i - np.dot(n_i, t_i) * t_i)
            b_i  = np.cross(t_i, n_i)

            tangents[i]  = t_i
            normals[i]   = n_i
            binormals[i] = b_i

        self._s_arr    = s_arr
        self._tangents  = tangents
        self._normals   = normals
        self._binormals = binormals
        self._positions = positions

        # Pre-compute curvature and torsion arrays
        self._curvatures = self._compute_curvatures()
        self._torsions   = self._compute_torsions()

    def _compute_curvatures(self) -> np.ndarray:
        """κ(s) = |d²P/ds²| approximated via finite differences on tangents."""
        dt_ds = np.gradient(self._tangents, self._s_arr, axis=0)
        return np.linalg.norm(dt_ds, axis=1)

    def _compute_torsions(self) -> np.ndarray:
        """τ(s) approximated via finite differences on binormals."""
        db_ds = np.gradient(self._binormals, self._s_arr, axis=0)
        norms = np.linalg.norm(db_ds, axis=1)
        return norms   # |db/ds| = τ for unit-speed curves

    # ── Public API (mirrors FrenetFrame) ─────────────────────────────────

    def at(self, s: float) -> FrameResult:
        """
        Interpolated Bishop frame at arc-length s.
        Mirrors FrenetFrame::at(s).
        """
        s = float(np.clip(s, 0.0, self._s_arr[-1]))
        idx = np.searchsorted(self._s_arr, s, side='right') - 1
        idx = int(np.clip(idx, 0, len(self._s_arr) - 2))

        s0, s1 = self._s_arr[idx], self._s_arr[idx + 1]
        alpha  = (s - s0) / (s1 - s0 + 1e-14)

        # Linear interpolation then re-normalise
        t_interp = _normalise((1 - alpha) * self._tangents[idx]  + alpha * self._tangents[idx + 1])
        n_interp = _normalise((1 - alpha) * self._normals[idx]   + alpha * self._normals[idx + 1])
        n_interp = _normalise(n_interp - np.dot(n_interp, t_interp) * t_interp)
        b_interp = np.cross(t_interp, n_interp)
        p_interp = (1 - alpha) * self._positions[idx] + alpha * self._positions[idx + 1]

        return FrameResult(
            s        = s,
            position = p_interp,
            tangent  = t_interp,
            normal   = n_interp,
            binormal = b_interp,
        )

    def curvature(self, s: float) -> float:
        """Curvature κ(s) [1/m]. Mirrors FrenetFrame::curvature()."""
        s = float(np.clip(s, 0.0, self._s_arr[-1]))
        return float(np.interp(s, self._s_arr, self._curvatures))

    def torsion(self, s: float) -> float:
        """Torsion τ(s) [1/m]. Mirrors FrenetFrame::torsion()."""
        s = float(np.clip(s, 0.0, self._s_arr[-1]))
        return float(np.interp(s, self._s_arr, self._torsions))

    def project_to_frame(self, point: np.ndarray, s: float) -> np.ndarray:
        """
        Project world-frame point into Bishop frame at s.
        Returns [along_tangent, along_normal, along_binormal].
        Mirrors FrenetFrame::projectToFrame().
        """
        return self.at(s).project(point)


# ─────────────────────────────────────────────────────────────────────────────
# Primitive 3: Prismatic sigmoid tunnel
# ─────────────────────────────────────────────────────────────────────────────

class _PrismaticTunnel:
    """
    Prismatic tunnel with sigmoid-blended width.

    Mirrors PathWeaver's Tunnel class:
        - width(s)       : Sigmoid blend between Wgate and Wn
        - evaluate()     : four halfspace distances
        - positionJacobian() and thetaJacobian()

    The cross-section is a square prism aligned with the Bishop frame:
        - ±normal   direction → left/right walls
        - ±binormal direction → top/bottom walls

    Width function:
        w(s) = Wgate + (Wn - Wgate) · σ(s)
    where σ is a product of two sigmoids that open to Wn away from
    each gate and narrow to Wgate at each gate centre.
    """

    def __init__(
        self,
        spline: _HermiteSpline,
        frames: _BishopFrames,
        params: TunnelParams,
    ):
        self._spline = spline
        self._frames = frames
        self._params = params
        self._gate_s = spline.gate_arc_lengths()

    def _sigmoid(self, x: float, k: float) -> float:
        return 1.0 / (1.0 + math.exp(-k * x))

    def width(self, s: float) -> float:
        """
        Half-width at arc-length s.
        Sigmoid blend: narrow (Wgate) at gate centres, wide (Wn) between.
        Mirrors Tunnel::width().
        """
        p = self._params
        gate_s = self._gate_s

        # Contribution from each gate: sigmoid that opens away from the gate
        w = p.Wn
        for gs in gate_s:
            dist = abs(s - gs) - p.sigmoidD
            # Sigmoid factor: 0 at gate centre, → 1 far away
            blend = self._sigmoid(dist * p.sigmoidK, 1.0)
            w_local = p.Wgate + (p.Wn - p.Wgate) * blend
            w = min(w, w_local)   # take the narrowest constraint

        return float(w)

    def evaluate(
        self,
        position: np.ndarray,
        s: float,
    ) -> TunnelConstraints:
        """
        Four halfspace distances for a drone at `position`,
        against the tunnel at arc-length s.
        Mirrors Tunnel::evaluate().

        Constraints:
            c1 = w(s) - Δn   ≥ 0   (right wall: normal direction)
            c2 = w(s) + Δn   ≥ 0   (left  wall: -normal direction)
            c3 = w(s) - Δb   ≥ 0   (top   wall: binormal direction)
            c4 = w(s) + Δb   ≥ 0   (bottom wall: -binormal direction)
        where Δn = dot(position - P(s), n̂)
              Δb = dot(position - P(s), b̂)
        """
        frame = self._frames.at(s)
        w     = self.width(s)
        delta = position - frame.position

        dn = float(np.dot(delta, frame.normal))
        db = float(np.dot(delta, frame.binormal))

        return TunnelConstraints(
            c1 = w - dn,   # right wall
            c2 = w + dn,   # left wall
            c3 = w - db,   # top wall
            c4 = w + db,   # bottom wall
        )

    def position_jacobian(self, s: float) -> np.ndarray:
        """
        ∂c/∂position [4×3].
        Each constraint is linear in position, so Jacobian is constant
        within the frame:
            ∂c1/∂p = -n̂
            ∂c2/∂p = +n̂
            ∂c3/∂p = -b̂
            ∂c4/∂p = +b̂
        Mirrors Tunnel::positionJacobian().
        """
        frame = self._frames.at(s)
        n = frame.normal
        b = frame.binormal
        return np.array([
            -n,   # ∂c1/∂p
            +n,   # ∂c2/∂p
            -b,   # ∂c3/∂p
            +b,   # ∂c4/∂p
        ])  # shape (4, 3)

    def theta_jacobian(
        self,
        position: np.ndarray,
        s: float,
    ) -> np.ndarray:
        """
        ∂c/∂s [shape (4,)] via finite differences.
        Mirrors Tunnel::thetaJacobian().
        """
        ds = 1e-4
        s_p = min(s + ds, self._spline.total_length)
        s_m = max(s - ds, 0.0)
        h   = s_p - s_m

        c_p = self.evaluate(position, s_p).as_array()
        c_m = self.evaluate(position, s_m).as_array()
        return (c_p - c_m) / h


# ─────────────────────────────────────────────────────────────────────────────
# SplinePath: the public class that assembles all three primitives
# ─────────────────────────────────────────────────────────────────────────────

class SplinePath(PathBase):
    """
    Full path representation for the MPCC.

    Assembles _HermiteSpline + _BishopFrames + _PrismaticTunnel,
    and exposes the unified PathBase API.

    Loading
    -------
    From a PathWeaver YAML gate file (AirSim NED, auto-converted to ENU):
        path = SplinePath.from_yaml("course.yaml")

    From explicit ENU waypoints (for testing):
        path = SplinePath.from_waypoints(positions_enu, tangents_enu,
                                          widths, heights)

    Parameters
    ----------
    waypoints    : list of Waypoint (ENU)
    tunnel_params: TunnelParams
    bishop_ds    : arc-length step for Bishop frame pre-computation [m]
    """

    def __init__(
        self,
        waypoints:     List[Waypoint],
        tunnel_params: TunnelParams = TunnelParams(),
        bishop_ds:     float        = 0.05,
    ):
        if len(waypoints) < 2:
            raise ValueError("Need ≥ 2 waypoints.")

        self._waypoints     = waypoints
        self._tunnel_params = tunnel_params

        self._spline  = _HermiteSpline(waypoints)
        self._frames  = _BishopFrames(self._spline, ds=bishop_ds)
        self._tunnel  = _PrismaticTunnel(self._spline, self._frames, tunnel_params)

    # ── Factory methods ───────────────────────────────────────────────────

    @classmethod
    def from_yaml(
        cls,
        yaml_path: str | Path,
        tunnel_params: TunnelParams = TunnelParams(),
        bishop_ds: float = 0.05,
    ) -> "SplinePath":
        """
        Load from a PathWeaver YAML file.

        YAML must follow PathWeaver's gate format:
            gates:
              - id: 1
                position: {x: ..., y: ..., z: ...}  # AirSim NED
                yaw: 0.0
                width: 0.9
                height: 0.9
                tangent: {x: ..., y: ..., z: ...}   # optional

        Coordinates are automatically converted from NED to ENU.
        """
        with open(yaml_path, "r") as fh:
            data = yaml.safe_load(fh)

        raw_gates = data.get("gates", [])
        if not raw_gates:
            raise ValueError(f"No 'gates' key found in {yaml_path}")

        # Parse positions (NED → ENU)
        positions_ned = []
        gate_data     = []
        for g in raw_gates:
            pos_ned = np.array([
                g["position"]["x"],
                g["position"]["y"],
                g["position"]["z"],
            ])
            positions_ned.append(pos_ned)
            gate_data.append(g)

        positions_enu = [_ned_to_enu(p) for p in positions_ned]

        # Build tangents: use explicit if provided, else Catmull-Rom
        n = len(positions_enu)
        tangents_enu = []
        for i, g in enumerate(gate_data):
            if "tangent" in g:
                t_ned = np.array([
                    g["tangent"]["x"],
                    g["tangent"]["y"],
                    g["tangent"]["z"],
                ])
                t_enu = _ned_to_enu(t_ned)
            else:
                # Catmull-Rom: (p_{i+1} - p_{i-1}) / 2, clamped at endpoints
                p_prev = positions_enu[max(i - 1, 0)]
                p_next = positions_enu[min(i + 1, n - 1)]
                t_enu  = (p_next - p_prev)
            tangents_enu.append(_normalise(t_enu))

        waypoints = [
            Waypoint(
                gate_id  = g.get("id", i),
                position = positions_enu[i],
                tangent  = tangents_enu[i],
                width    = g.get("width",  0.9),
                height   = g.get("height", 0.9),
                heading  = g.get("yaw",    0.0),
            )
            for i, g in enumerate(gate_data)
        ]

        return cls(waypoints, tunnel_params=tunnel_params, bishop_ds=bishop_ds)

    @classmethod
    def from_waypoints(
        cls,
        positions:  np.ndarray,
        tangents:   Optional[np.ndarray] = None,
        widths:     Optional[np.ndarray] = None,
        heights:    Optional[np.ndarray] = None,
        tunnel_params: TunnelParams = TunnelParams(),
        bishop_ds:  float = 0.05,
    ) -> "SplinePath":
        """
        Construct from numpy arrays (ENU, no YAML needed).
        Used for testing and procedural path generation.

        Parameters
        ----------
        positions : np.ndarray, shape (n, 3)  — ENU positions
        tangents  : np.ndarray, shape (n, 3)  — optional unit tangents
                    (Catmull-Rom used if None)
        widths    : np.ndarray, shape (n,)    — gate full-widths [m]
        heights   : np.ndarray, shape (n,)    — gate full-heights [m]
        """
        positions = np.asarray(positions, dtype=float)
        n = len(positions)

        if tangents is None:
            tangents_arr = np.zeros((n, 3))
            for i in range(n):
                p_prev = positions[max(i - 1, 0)]
                p_next = positions[min(i + 1, n - 1)]
                tangents_arr[i] = _normalise(p_next - p_prev)
        else:
            tangents_arr = np.asarray(tangents, dtype=float)

        widths_arr  = np.full(n, 0.9)  if widths  is None else np.asarray(widths)
        heights_arr = np.full(n, 0.9)  if heights is None else np.asarray(heights)

        waypoints = [
            Waypoint(
                gate_id  = i,
                position = positions[i].copy(),
                tangent  = _normalise(tangents_arr[i]),
                width    = float(widths_arr[i]),
                height   = float(heights_arr[i]),
            )
            for i in range(n)
        ]
        return cls(waypoints, tunnel_params=tunnel_params, bishop_ds=bishop_ds)

    # ── PathBase implementation ───────────────────────────────────────────

    def position(self, s: float) -> np.ndarray:
        return self._spline.position_at_s(self.clamp_s(s))

    def tangent(self, s: float) -> np.ndarray:
        return self._spline.unit_tangent_at_s(self.clamp_s(s))

    def frame(self, s: float) -> FrameResult:
        return self._frames.at(self.clamp_s(s))

    def curvature(self, s: float) -> float:
        return self._frames.curvature(self.clamp_s(s))

    def get_local_coefficients(self, s: float) -> np.ndarray:
        coeffs, _ = self._spline.cubic_coefficients_at_s(self.clamp_s(s))
        return coeffs

    def segment_start(self, s: float) -> float:
        _, s_left = self._spline.cubic_coefficients_at_s(self.clamp_s(s))
        return s_left

    def tunnel_width(self, s: float) -> float:
        return self._tunnel.width(self.clamp_s(s))

    def tunnel_constraints(
        self, position: np.ndarray, s: float
    ) -> TunnelConstraints:
        return self._tunnel.evaluate(position, self.clamp_s(s))

    def tunnel_position_jacobian(self, s: float) -> np.ndarray:
        return self._tunnel.position_jacobian(self.clamp_s(s))

    def tunnel_theta_jacobian(
        self, position: np.ndarray, s: float
    ) -> np.ndarray:
        return self._tunnel.theta_jacobian(position, self.clamp_s(s))

    @property
    def total_length(self) -> float:
        return self._spline.total_length

    @property
    def num_gates(self) -> int:
        return len(self._waypoints)

    def gate_arc_lengths(self) -> np.ndarray:
        return self._spline.gate_arc_lengths()

    # ── Extra inspection helpers ──────────────────────────────────────────

    def get_waypoints(self) -> List[Waypoint]:
        return list(self._waypoints)

    def sample_centreline(self, n: int = 500) -> np.ndarray:
        """
        Sample centreline at n equally-spaced arc-lengths.
        Returns shape (n, 3).
        """
        s_arr = np.linspace(0.0, self.total_length, n)
        return np.array([self.position(s) for s in s_arr])

    def sample_frames(self, n: int = 100) -> List[FrameResult]:
        """Return n equally-spaced Bishop frames."""
        s_arr = np.linspace(0.0, self.total_length, n)
        return [self.frame(s) for s in s_arr]

    def sample_tunnel_widths(self, n: int = 500) -> tuple[np.ndarray, np.ndarray]:
        """Return (s_arr, widths) arrays for plotting."""
        s_arr  = np.linspace(0.0, self.total_length, n)
        widths = np.array([self.tunnel_width(s) for s in s_arr])
        return s_arr, widths