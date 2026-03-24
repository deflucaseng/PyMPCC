"""
test_path.py
============
Unit tests for paths/spline_path.py and paths/path_base.py.

Mirrors the structure of PathWeaver's C++ test suite:
    test_spline.cpp  → TestHermiteSpline
    test_tunnel.cpp  → TestTunnel
Plus:
    TestBishopFrames   (FrenetFrame equivalent)
    TestPathBase       (PathBase convenience methods)

Run with:
    python -m pytest tests/test_path.py -v
"""

import sys
import os
import math

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from paths.path_base import (
    FrameResult, TunnelConstraints, TunnelParams, PathBase
)
from paths.spline_path import SplinePath, Waypoint, _ned_to_enu, _normalise

# ─────────────────────────────────────────────────────────────────────────────
# Shared test fixtures
# ─────────────────────────────────────────────────────────────────────────────

# ── Straight line path: known analytic answers ────────────────────────────

def make_straight_line_path(
    length: float = 20.0,
    n_gates: int = 5,
    tunnel_params: TunnelParams = TunnelParams(),
) -> SplinePath:
    """
    Straight path along world-x axis: P(s) = [s, 0, 1].
    Tangent everywhere = [1, 0, 0].
    All curvature and torsion = 0.
    Mirrors PathWeaver's straight_line.yaml fixture.
    """
    positions = np.array([
        [i * length / (n_gates - 1), 0.0, 1.0]
        for i in range(n_gates)
    ])
    tangents = np.tile([1.0, 0.0, 0.0], (n_gates, 1))
    return SplinePath.from_waypoints(
        positions, tangents,
        tunnel_params=tunnel_params,
        bishop_ds=0.05,
    )


# ── Figure-eight path: tests 3D curvature ─────────────────────────────────

def make_figure_eight_path(R: float = 5.0) -> SplinePath:
    """
    Figure-eight in the XY plane at z=2.
    Waypoints sampled from a Lissajous curve.
    """
    t_vals = np.linspace(0, 2 * math.pi, 13, endpoint=False)
    positions = np.column_stack([
        R * np.sin(t_vals),
        R * np.sin(2 * t_vals),
        np.full(len(t_vals), 2.0),
    ])
    return SplinePath.from_waypoints(positions, bishop_ds=0.05)


# ── Helix path: tests 3D torsion ──────────────────────────────────────────

def make_helix_path(R: float = 3.0, rise: float = 2.0, n_gates: int = 9) -> SplinePath:
    """
    Helical path: (R cos θ, R sin θ, rise·θ/2π).
    """
    t_vals    = np.linspace(0, 2 * math.pi, n_gates)
    positions = np.column_stack([
        R * np.cos(t_vals),
        R * np.sin(t_vals),
        rise * t_vals / (2 * math.pi),
    ])
    return SplinePath.from_waypoints(positions, bishop_ds=0.05)


# ─────────────────────────────────────────────────────────────────────────────
# 1. NED ↔ ENU conversion
# ─────────────────────────────────────────────────────────────────────────────

class TestNEDToENU:
    """Mirrors PathWeaver's coordinate frame assumption (NED input → ENU internal)."""

    def test_north_becomes_enu_y(self):
        ned = np.array([1.0, 0.0, 0.0])   # North
        enu = _ned_to_enu(ned)
        np.testing.assert_allclose(enu, [0.0, 1.0, 0.0], atol=1e-12)

    def test_east_becomes_enu_x(self):
        ned = np.array([0.0, 1.0, 0.0])   # East
        enu = _ned_to_enu(ned)
        np.testing.assert_allclose(enu, [1.0, 0.0, 0.0], atol=1e-12)

    def test_down_becomes_negative_enu_z(self):
        ned = np.array([0.0, 0.0, 1.0])   # Down
        enu = _ned_to_enu(ned)
        np.testing.assert_allclose(enu, [0.0, 0.0, -1.0], atol=1e-12)

    def test_round_trip_is_identity(self):
        """NED → ENU → NED should recover original."""
        for ned in [np.array([3.0, -2.0, 1.0]),
                    np.array([0.0,  0.0, -5.0])]:
            enu = _ned_to_enu(ned)
            # ENU → NED is: x→y, y→x, z→-z
            ned_recovered = np.array([enu[1], enu[0], -enu[2]])
            np.testing.assert_allclose(ned_recovered, ned, atol=1e-12)


# ─────────────────────────────────────────────────────────────────────────────
# 2. HermiteSpline tests  (mirrors test_spline.cpp)
# ─────────────────────────────────────────────────────────────────────────────

class TestHermiteSpline:

    @pytest.fixture(scope="class")
    def straight(self):
        return make_straight_line_path(length=20.0, n_gates=5)

    def test_endpoint_interpolation_start(self, straight):
        """P(0) must equal first waypoint. Mirrors 'endpoint interpolation' test."""
        p0 = straight.position(0.0)
        wp0 = straight.get_waypoints()[0].position
        np.testing.assert_allclose(p0, wp0, atol=1e-6,
                                   err_msg="P(s=0) must equal first waypoint position")

    def test_endpoint_interpolation_end(self, straight):
        """P(S) must equal last waypoint."""
        S  = straight.total_length
        pS = straight.position(S)
        wpN = straight.get_waypoints()[-1].position
        np.testing.assert_allclose(pS, wpN, atol=1e-4,
                                   err_msg="P(s=S) must equal last waypoint position")

    def test_total_length_positive(self, straight):
        assert straight.total_length > 0.0

    def test_total_length_straight_line_accuracy(self):
        """
        For a straight-line path of known length, total_length must be accurate.
        Mirrors 'arc-length accuracy' test in PathWeaver.
        """
        LENGTH = 20.0
        path   = make_straight_line_path(length=LENGTH, n_gates=5)
        np.testing.assert_allclose(
            path.total_length, LENGTH, rtol=1e-3,
            err_msg=f"Straight-line total length should be ≈{LENGTH}m"
        )

    def test_position_monotone_along_x_for_straight_path(self, straight):
        """
        On a straight path along x, P(s).x must be strictly increasing.
        """
        S = straight.total_length
        s_vals = np.linspace(0.0, S, 50)
        x_vals = np.array([straight.position(s)[0] for s in s_vals])
        diffs  = np.diff(x_vals)
        assert np.all(diffs >= -1e-6), (
            f"X-coordinate not monotone: min diff = {diffs.min():.6f}"
        )

    def test_tangent_unit_norm_everywhere(self, straight):
        """
        |t̂(s)| = 1 at all sampled points.
        Mirrors 'unit tangent' test in PathWeaver.
        """
        S = straight.total_length
        s_vals = np.linspace(0.0, S, 100)
        for s in s_vals:
            t = straight.tangent(s)
            norm = np.linalg.norm(t)
            assert abs(norm - 1.0) < 1e-8, (
                f"|t̂({s:.2f})| = {norm:.10f}, expected 1.0"
            )

    def test_tangent_direction_straight_path(self, straight):
        """
        On a straight path along x, tangent must be [1, 0, 0] everywhere.
        """
        S = straight.total_length
        s_vals = np.linspace(0.05, S - 0.05, 20)   # avoid exact endpoints
        for s in s_vals:
            t = straight.tangent(s)
            np.testing.assert_allclose(
                t, [1.0, 0.0, 0.0], atol=1e-4,
                err_msg=f"Tangent at s={s:.2f} should be [1,0,0] on straight path"
            )

    def test_arc_length_round_trip(self, straight):
        """
        s → t → s round trip should be accurate.
        Mirrors 'tFromArcLength round-trips' test in PathWeaver.
        """
        S = straight.total_length
        s_vals = np.linspace(0.5, S - 0.5, 30)
        for s_in in s_vals:
            t  = straight._spline.t_from_arc_length(s_in)
            s_out = float(np.interp(t, straight._spline._t_table,
                                    straight._spline._s_table))
            assert abs(s_out - s_in) < 0.01, (
                f"Arc-length round-trip: s_in={s_in:.3f}, s_out={s_out:.3f}"
            )

    def test_local_coefficients_shape(self, straight):
        """get_local_coefficients must return shape (12,)."""
        coeffs = straight.get_local_coefficients(5.0)
        assert coeffs.shape == (12,), f"Expected (12,), got {coeffs.shape}"

    def test_local_coefficients_reconstruct_position(self, straight):
        """
        Cubic polynomial with returned coefficients must reproduce P(s)
        within tolerance near the query point.
        """
        S = straight.total_length
        for s_q in np.linspace(1.0, S - 1.0, 10):
            coeffs  = straight.get_local_coefficients(s_q)
            s_left  = straight.segment_start(s_q)
            u       = s_q - s_left

            # Evaluate polynomial at u
            a0x, a1x, a2x, a3x = coeffs[0:4]
            a0y, a1y, a2y, a3y = coeffs[4:8]
            a0z, a1z, a2z, a3z = coeffs[8:12]

            px_poly = a0x + a1x*u + a2x*u**2 + a3x*u**3
            py_poly = a0y + a1y*u + a2y*u**2 + a3y*u**3
            pz_poly = a0z + a1z*u + a2z*u**2 + a3z*u**3
            p_poly  = np.array([px_poly, py_poly, pz_poly])

            p_true  = straight.position(s_q)
            np.testing.assert_allclose(
                p_poly, p_true, atol=1e-4,
                err_msg=f"Coefficient reconstruction failed at s={s_q:.2f}"
            )

    def test_no_nan_anywhere(self, straight):
        """No NaN in position, tangent, or curvature at any sampled s."""
        S = straight.total_length
        for s in np.linspace(0, S, 50):
            assert not np.any(np.isnan(straight.position(s))), f"NaN in position at s={s}"
            assert not np.any(np.isnan(straight.tangent(s))),  f"NaN in tangent at s={s}"
            assert not math.isnan(straight.curvature(s)),       f"NaN in curvature at s={s}"


# ─────────────────────────────────────────────────────────────────────────────
# 3. Bishop frames tests  (mirrors test_spline.cpp FrenetFrame section)
# ─────────────────────────────────────────────────────────────────────────────

class TestBishopFrames:

    @pytest.fixture(scope="class")
    def straight(self):
        return make_straight_line_path()

    @pytest.fixture(scope="class")
    def helix(self):
        return make_helix_path()

    def test_frame_orthonormality(self, straight):
        """
        {t̂, n̂, b̂} must be orthonormal at all sample points.
        Mirrors PathWeaver FrenetFrame 'orthonormality' test.
        """
        S = straight.total_length
        for s in np.linspace(0.0, S, 50):
            fr = straight.frame(s)
            assert fr.is_orthonormal(tol=1e-6), (
                f"Frame at s={s:.2f} not orthonormal:\n"
                f"  t={fr.tangent}, n={fr.normal}, b={fr.binormal}"
            )

    def test_tangent_matches_spline_tangent(self, straight):
        """Frame tangent must match spline tangent."""
        S = straight.total_length
        for s in np.linspace(0.1, S - 0.1, 20):
            fr  = straight.frame(s)
            t_s = straight.tangent(s)
            np.testing.assert_allclose(
                fr.tangent, t_s, atol=1e-4,
                err_msg=f"Frame tangent ≠ spline tangent at s={s:.2f}"
            )

    def test_curvature_near_zero_for_straight_path(self, straight):
        """
        Curvature must be ≈ 0 everywhere on a straight path.
        Mirrors PathWeaver 'curvature/torsion for straight-line case' test.
        """
        S = straight.total_length
        for s in np.linspace(0.5, S - 0.5, 20):
            kappa = straight.curvature(s)
            assert kappa < 0.05, (
                f"Expected near-zero curvature on straight path, got κ={kappa:.4f} at s={s:.2f}"
            )

    def test_frame_position_matches_spline_position(self, straight):
        """Frame position must match P(s) from the spline."""
        S = straight.total_length
        for s in np.linspace(0.0, S, 30):
            fr = straight.frame(s)
            p  = straight.position(s)
            np.testing.assert_allclose(fr.position, p, atol=0.05,
                                       err_msg=f"Frame position ≠ P(s) at s={s:.2f}")

    def test_project_to_frame_centreline_gives_zero_normal_binormal(self, straight):
        """
        A point ON the centreline projected into the frame should have
        zero normal and binormal components.
        Mirrors PathWeaver 'projectToFrame on centreline' test.
        """
        S = straight.total_length
        for s in np.linspace(1.0, S - 1.0, 15):
            p  = straight.position(s)
            fr = straight.frame(s)
            coords = fr.project(p)
            np.testing.assert_allclose(
                coords[1:], [0.0, 0.0], atol=0.05,
                err_msg=f"Centreline project: normal/binormal should be ~0 at s={s:.2f}"
            )

    def test_right_handed_frame(self, straight):
        """b̂ = t̂ × n̂ (right-handed)."""
        S = straight.total_length
        for s in np.linspace(0.0, S, 20):
            fr = straight.frame(s)
            b_expected = np.cross(fr.tangent, fr.normal)
            np.testing.assert_allclose(
                fr.binormal, b_expected, atol=1e-8,
                err_msg=f"Frame not right-handed at s={s:.2f}"
            )

    def test_no_twist_bishop_transport(self, helix):
        """
        Bishop transport must not accumulate twist.
        Test: normal vector must not rotate faster than curvature requires.
        We check that dn̂/ds is always perpendicular to n̂ (no spurious rotation).
        """
        S = helix.total_length
        ds = 0.5
        s_vals = np.arange(ds, S - ds, ds)
        for s in s_vals:
            fr0 = helix.frame(s - ds/2)
            fr1 = helix.frame(s + ds/2)
            dn_ds = (fr1.normal - fr0.normal) / ds
            n_dot_dnds = abs(np.dot(fr0.normal, dn_ds))
            # For Bishop transport, d(n·n)/ds = 0 → n · dn/ds = 0
            assert n_dot_dnds < 0.1, (
                f"Potential twist at s={s:.2f}: n̂·(dn̂/ds)={n_dot_dnds:.4f}"
            )

    def test_orthonormality_on_3d_helix(self, helix):
        """Orthonormality must hold on a 3D helical path too."""
        S = helix.total_length
        for s in np.linspace(0.0, S, 40):
            fr = helix.frame(s)
            assert fr.is_orthonormal(tol=1e-5), (
                f"Helix frame not orthonormal at s={s:.2f}"
            )


# ─────────────────────────────────────────────────────────────────────────────
# 4. Tunnel tests  (mirrors test_tunnel.cpp)
# ─────────────────────────────────────────────────────────────────────────────

class TestTunnel:

    @pytest.fixture(scope="class")
    def tunnel_params(self):
        return TunnelParams(Wn=1.5, Wgate=0.45, sigmoidK=5.0, sigmoidD=0.5)

    @pytest.fixture(scope="class")
    def straight(self, tunnel_params):
        return make_straight_line_path(tunnel_params=tunnel_params)

    def test_centreline_is_feasible(self, straight):
        """
        A point exactly on the centreline must be inside the tunnel.
        Mirrors PathWeaver 'feasibility of centreline' test.
        """
        S = straight.total_length
        for s in np.linspace(0.5, S - 0.5, 20):
            p  = straight.position(s)
            tc = straight.tunnel_constraints(p, s)
            assert tc.is_feasible(), (
                f"Centreline point at s={s:.2f} is NOT inside tunnel: {tc}"
            )

    def test_infeasible_outside_tunnel(self, straight):
        """
        A point far outside the tunnel must not be feasible.
        Mirrors PathWeaver 'infeasibility outside tunnel' test.
        """
        S = straight.total_length
        for s in np.linspace(1.0, S - 1.0, 10):
            p  = straight.position(s)
            fr = straight.frame(s)
            # Move 3m in normal direction (well beyond Wn=1.5m)
            p_out = p + 3.0 * fr.normal
            tc    = straight.tunnel_constraints(p_out, s)
            assert not tc.is_feasible(), (
                f"Point 3m outside tunnel should be infeasible at s={s:.2f}: {tc}"
            )

    def test_width_bounded_between_wgate_and_wn(self, straight, tunnel_params):
        """
        w(s) must always lie in [Wgate, Wn].
        Mirrors PathWeaver 'width bounds' test.
        """
        S = straight.total_length
        for s in np.linspace(0.0, S, 200):
            w = straight.tunnel_width(s)
            assert tunnel_params.Wgate - 1e-9 <= w <= tunnel_params.Wn + 1e-9, (
                f"Width {w:.4f} outside [{tunnel_params.Wgate}, {tunnel_params.Wn}] at s={s:.2f}"
            )

    def test_width_narrows_at_gates(self, straight, tunnel_params):
        """
        Width at gate centres must be near Wgate.
        """
        gate_s = straight.gate_arc_lengths()
        for gs in gate_s:
            w = straight.tunnel_width(gs)
            assert w < tunnel_params.Wn * 0.8, (
                f"Width at gate (s={gs:.2f}) should be narrow, got w={w:.4f}"
            )

    def test_all_four_constraints_slots(self, straight):
        """
        Each of the four constraints must independently become negative
        when the drone exits from that wall.
        Mirrors PathWeaver 'isFeasible for all four constraint slots' test.
        """
        s  = straight.total_length / 2.0
        p0 = straight.position(s)
        fr = straight.frame(s)
        w  = straight.tunnel_width(s) * 1.5   # outside half-width

        # +normal → c1 should become negative
        tc = straight.tunnel_constraints(p0 + w * fr.normal, s)
        assert tc.c1 < 0, f"Expected c1 < 0 when outside +normal wall: {tc}"

        # -normal → c2 should become negative
        tc = straight.tunnel_constraints(p0 - w * fr.normal, s)
        assert tc.c2 < 0, f"Expected c2 < 0 when outside -normal wall: {tc}"

        # +binormal → c3 should become negative
        tc = straight.tunnel_constraints(p0 + w * fr.binormal, s)
        assert tc.c3 < 0, f"Expected c3 < 0 when outside +binormal wall: {tc}"

        # -binormal → c4 should become negative
        tc = straight.tunnel_constraints(p0 - w * fr.binormal, s)
        assert tc.c4 < 0, f"Expected c4 < 0 when outside -binormal wall: {tc}"

    def test_position_jacobian_shape(self, straight):
        """positionJacobian must return shape (4, 3)."""
        Jp = straight.tunnel_position_jacobian(5.0)
        assert Jp.shape == (4, 3), f"Expected (4, 3), got {Jp.shape}"

    def test_position_jacobian_row_norms(self, straight):
        """
        Each row of position Jacobian must be a unit vector (since each
        constraint is a signed distance along a unit Bishop vector).
        Mirrors PathWeaver 'Jacobian row-norm' test.
        """
        S = straight.total_length
        for s in np.linspace(1.0, S - 1.0, 10):
            Jp = straight.tunnel_position_jacobian(s)
            for i, row in enumerate(Jp):
                norm = np.linalg.norm(row)
                np.testing.assert_allclose(
                    norm, 1.0, atol=1e-8,
                    err_msg=f"Jacobian row {i} norm={norm:.8f} at s={s:.2f}"
                )

    def test_position_jacobian_sign_symmetry(self, straight):
        """
        Row 0 and row 1 must be negatives of each other (±n̂).
        Row 2 and row 3 must be negatives of each other (±b̂).
        Mirrors PathWeaver 'Jacobian sign symmetry' test.
        """
        S = straight.total_length
        for s in np.linspace(1.0, S - 1.0, 10):
            Jp = straight.tunnel_position_jacobian(s)
            np.testing.assert_allclose(Jp[0], -Jp[1], atol=1e-8,
                                       err_msg=f"Rows 0,1 not negatives at s={s:.2f}")
            np.testing.assert_allclose(Jp[2], -Jp[3], atol=1e-8,
                                       err_msg=f"Rows 2,3 not negatives at s={s:.2f}")

    def test_theta_jacobian_shape(self, straight):
        """thetaJacobian must return shape (4,)."""
        p  = straight.position(5.0)
        Jt = straight.tunnel_theta_jacobian(p, 5.0)
        assert Jt.shape == (4,), f"Expected (4,), got {Jt.shape}"

    def test_theta_jacobian_finite(self, straight):
        """No NaN or Inf in thetaJacobian."""
        S = straight.total_length
        p = straight.position(S / 2)
        for s in np.linspace(1.0, S - 1.0, 10):
            Jt = straight.tunnel_theta_jacobian(p, s)
            assert not np.any(np.isnan(Jt)), f"NaN in thetaJacobian at s={s:.2f}"
            assert not np.any(np.isinf(Jt)), f"Inf in thetaJacobian at s={s:.2f}"


# ─────────────────────────────────────────────────────────────────────────────
# 5. PathBase API tests
# ─────────────────────────────────────────────────────────────────────────────

class TestPathBase:

    @pytest.fixture(scope="class")
    def path(self):
        return make_straight_line_path()

    def test_total_length_positive(self, path):
        assert path.total_length > 0.0

    def test_num_gates(self, path):
        assert path.num_gates == 5

    def test_gate_arc_lengths_shape(self, path):
        gs = path.gate_arc_lengths()
        assert gs.shape == (5,)

    def test_gate_arc_lengths_monotone(self, path):
        gs = path.gate_arc_lengths()
        diffs = np.diff(gs)
        assert np.all(diffs > 0), f"Gate arc-lengths not monotone: {gs}"

    def test_gate_arc_lengths_first_is_zero(self, path):
        gs = path.gate_arc_lengths()
        assert gs[0] == pytest.approx(0.0, abs=1e-6)

    def test_gate_arc_lengths_last_near_total_length(self, path):
        gs = path.gate_arc_lengths()
        np.testing.assert_allclose(gs[-1], path.total_length, rtol=1e-3)

    def test_clamp_s_below_zero(self, path):
        assert path.clamp_s(-5.0) == pytest.approx(0.0)

    def test_clamp_s_above_total(self, path):
        assert path.clamp_s(path.total_length + 100.0) == pytest.approx(
            path.total_length
        )

    def test_is_inside_tunnel_centreline(self, path):
        s = path.total_length / 2
        p = path.position(s)
        assert path.is_inside_tunnel(p, s)

    def test_is_inside_tunnel_outside(self, path):
        s  = path.total_length / 2
        p  = path.position(s)
        fr = path.frame(s)
        p_out = p + 10.0 * fr.normal
        assert not path.is_inside_tunnel(p_out, s)

    def test_sample_centreline_shape(self, path):
        pts = path.sample_centreline(n=100)
        assert pts.shape == (100, 3)

    def test_sample_centreline_no_nan(self, path):
        pts = path.sample_centreline(n=100)
        assert not np.any(np.isnan(pts))

    def test_tunnel_width_profile_shape(self, path):
        s_arr, widths = path.sample_tunnel_widths(n=200)
        assert s_arr.shape == (200,)
        assert widths.shape == (200,)

    def test_from_waypoints_factory(self):
        positions = np.array([
            [0.0, 0.0, 1.0],
            [5.0, 3.0, 2.0],
            [10.0, 0.0, 1.5],
        ])
        path = SplinePath.from_waypoints(positions)
        assert path.num_gates == 3
        assert path.total_length > 0.0
        np.testing.assert_allclose(path.position(0.0), positions[0], atol=1e-5)


# ─────────────────────────────────────────────────────────────────────────────
# 6. YAML loading test
# ─────────────────────────────────────────────────────────────────────────────

class TestYAMLLoading:

    SAMPLE_YAML = """
gates:
  - id: 1
    position: {x: 0.0, y: 0.0, z: -1.0}
    yaw: 0.0
    width: 0.9
    height: 0.9
    tangent: {x: 1.0, y: 0.0, z: 0.0}

  - id: 2
    position: {x: 10.0, y: 0.0, z: -1.0}
    yaw: 0.0
    width: 0.9
    height: 0.9
    tangent: {x: 1.0, y: 0.0, z: 0.0}

  - id: 3
    position: {x: 20.0, y: 5.0, z: -2.0}
    yaw: 0.0
    width: 0.9
    height: 0.9
"""

    @pytest.fixture
    def yaml_file(self, tmp_path):
        f = tmp_path / "test_course.yaml"
        f.write_text(self.SAMPLE_YAML)
        return str(f)

    def test_load_yaml_succeeds(self, yaml_file):
        path = SplinePath.from_yaml(yaml_file)
        assert path.num_gates == 3

    def test_ned_to_enu_conversion_on_load(self, yaml_file):
        """
        Gate 1 in NED is (N=0, E=0, D=-1) → ENU should be (E=0, N=0, U=1).
        """
        path = SplinePath.from_yaml(yaml_file)
        p0 = path.position(0.0)
        # z should be positive (U = -D = -(-1) = 1)
        assert p0[2] > 0.0, f"Expected positive z (ENU up) after NED→ENU conversion, got {p0}"

    def test_total_length_positive_after_yaml_load(self, yaml_file):
        path = SplinePath.from_yaml(yaml_file)
        assert path.total_length > 0.0

    def test_load_without_explicit_tangents(self, tmp_path):
        """YAML without tangents should use Catmull-Rom fallback."""
        yaml_str = """
gates:
  - id: 1
    position: {x: 0.0, y: 0.0, z: -1.0}
    yaw: 0.0
    width: 0.9
    height: 0.9
  - id: 2
    position: {x: 10.0, y: 5.0, z: -1.5}
    yaw: 0.0
    width: 0.9
    height: 0.9
  - id: 3
    position: {x: 20.0, y: 0.0, z: -2.0}
    yaw: 0.0
    width: 0.9
    height: 0.9
"""
        f = tmp_path / "no_tangents.yaml"
        f.write_text(yaml_str)
        path = SplinePath.from_yaml(str(f))
        assert path.num_gates == 3
        # Tangent at s=0 must be a unit vector
        t = path.tangent(0.0)
        np.testing.assert_allclose(np.linalg.norm(t), 1.0, atol=1e-6)

    def test_load_error_missing_gates_key(self, tmp_path):
        bad_yaml = "trajectory: []\n"
        f = tmp_path / "bad.yaml"
        f.write_text(bad_yaml)
        with pytest.raises(ValueError, match="No 'gates' key"):
            SplinePath.from_yaml(str(f))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])