"""
test_ocp.py
===========
Unit and integration tests for the MPCC OCP.

Test structure
──────────────
  TestDefaultParams    — parameter vector construction (no acados needed)
  TestSolverUtils      — solver_utils pure-Python functions (no acados needed)
  TestOCPStructure     — symbolic model/cost structure (requires casadi+acados)
  TestCostExpressions  — evaluate cost at specific states (requires casadi+acados)
  TestOCPSolver        — full compile + solve (requires acados compiled C libs)
                         marked with @pytest.mark.slow

Run fast tests only (no acados):
    python -m pytest tests/test_ocp.py -m "not slow and not acados" -v

Run with casadi but without compiled acados:
    python -m pytest tests/test_ocp.py -m "not slow" -v

Run everything:
    python -m pytest tests/test_ocp.py -v
"""

from __future__ import annotations

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config.ocp_params import (
    NX_AUG, NU_AUG, NP, N_HORIZON,
    IDX_THETA, IDX_VTHETA, IDX_FPREV, IDX_Q,
    IDX_QW, T_HOVER, F_MIN, F_MAX,
    OMEGA_MAX, VTHETA_MAX, VTHETA_MIN,
    DELTA_F_MAX, QL, QC, MU,
    P_IDX_COEFFS, P_IDX_NORMAL, P_IDX_BINORMAL,
    P_IDX_PREF, P_IDX_WIDTH, P_IDX_QL, P_IDX_QC,
    TF,
)
from ocp.solver_utils import (
    build_node_params, check_solve_status,
    get_solve_stats, get_predicted_trajectory, get_theta_progress,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_hover_x0() -> np.ndarray:
    """Augmented hover state at z=1m, θ=0, v_θ=1, f_prev=hover."""
    x0 = np.zeros(NX_AUG)
    x0[IDX_QW]     = 1.0
    x0[2]          = 1.0
    x0[IDX_THETA]  = 0.0
    x0[IDX_VTHETA] = 1.0
    x0[IDX_FPREV]  = T_HOVER
    return x0


def _make_straight_path():
    from paths.spline_path import SplinePath
    positions = np.array([
        [0.0, 0.0, 1.0],
        [5.0, 0.0, 1.0],
        [10.0, 0.0, 1.0],
        [15.0, 0.0, 1.0],
        [20.0, 0.0, 1.0],
    ])
    return SplinePath.from_waypoints(positions)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Default parameter vector  (no acados, no casadi)
# ─────────────────────────────────────────────────────────────────────────────

class TestDefaultParams:

    @pytest.fixture(scope="class")
    def p(self):
        from ocp.param_utils import make_default_parameter_vector
        return make_default_parameter_vector()

    def test_shape(self, p):
        assert p.shape == (NP,)

    def test_no_nan(self, p):
        assert not np.any(np.isnan(p))

    def test_normal_is_unit(self, p):
        n = p[P_IDX_NORMAL]
        np.testing.assert_allclose(np.linalg.norm(n), 1.0, atol=1e-8)

    def test_binormal_is_unit(self, p):
        b = p[P_IDX_BINORMAL]
        np.testing.assert_allclose(np.linalg.norm(b), 1.0, atol=1e-8)

    def test_normal_binormal_orthogonal(self, p):
        n = p[P_IDX_NORMAL]
        b = p[P_IDX_BINORMAL]
        np.testing.assert_allclose(np.dot(n, b), 0.0, atol=1e-8)

    def test_tunnel_width_positive(self, p):
        assert p[P_IDX_WIDTH] > 0.0

    def test_cost_weights_positive(self, p):
        assert p[P_IDX_QL] > 0.0
        assert p[P_IDX_QC] > 0.0

    def test_custom_weights(self):
        from ocp.param_utils import make_default_parameter_vector
        p = make_default_parameter_vector(q_l=200.0, q_c=500.0)
        assert p[P_IDX_QL] == pytest.approx(200.0)
        assert p[P_IDX_QC] == pytest.approx(500.0)

    def test_centreline_z_is_one(self, p):
        """Default centreline at z=1m (hover altitude)."""
        P_ref = p[P_IDX_PREF]
        assert P_ref[2] == pytest.approx(1.0, abs=1e-6)


# ─────────────────────────────────────────────────────────────────────────────
# 2. solver_utils pure-Python functions  (no acados)
# ─────────────────────────────────────────────────────────────────────────────

class TestSolverUtils:

    def test_check_solve_status_success(self):
        assert check_solve_status(0) is True

    def test_check_solve_status_maxiter(self):
        """Status 2 = MAXITER — normal for SQP_RTI, must return True."""
        assert check_solve_status(2) is True

    def test_check_solve_status_failure(self):
        for bad in [1, 3, 4, 5]:
            assert check_solve_status(bad) is False, f"Status {bad} should be False"

    def test_check_solve_status_verbose(self, capsys):
        check_solve_status(4, verbose=True)
        out = capsys.readouterr().out
        assert "QP_FAILURE" in out

    def test_build_node_params_shape(self):
        path = _make_straight_path()
        p = build_node_params(path, theta=3.0)
        assert p.shape == (NP,)

    def test_build_node_params_no_nan(self):
        path = _make_straight_path()
        for theta in [0.0, 3.0, 7.0, 12.0]:
            p = build_node_params(path, theta=theta)
            assert not np.any(np.isnan(p)), f"NaN at theta={theta}"

    def test_build_node_params_normal_unit(self):
        path = _make_straight_path()
        for theta in [0.0, 3.0, 7.0, 12.0]:
            p = build_node_params(path, theta=theta)
            np.testing.assert_allclose(
                np.linalg.norm(p[P_IDX_NORMAL]), 1.0, atol=1e-6,
                err_msg=f"Normal not unit at theta={theta}"
            )

    def test_build_node_params_binormal_unit(self):
        path = _make_straight_path()
        for theta in [0.5, 5.0, 10.0]:
            p = build_node_params(path, theta=theta)
            np.testing.assert_allclose(
                np.linalg.norm(p[P_IDX_BINORMAL]), 1.0, atol=1e-6,
                err_msg=f"Binormal not unit at theta={theta}"
            )

    def test_build_node_params_coeffs_reconstruct_position(self):
        """
        Global polynomial with returned coefficients must reconstruct P(θ).
        """
        path = _make_straight_path()
        S    = path.total_length

        for theta in np.linspace(1.0, S - 1.0, 8):
            p      = build_node_params(path, theta=theta)
            coeffs = p[P_IDX_COEFFS]
            t      = theta

            px = coeffs[0] + coeffs[1]*t + coeffs[2]*t**2 + coeffs[3]*t**3
            py = coeffs[4] + coeffs[5]*t + coeffs[6]*t**2 + coeffs[7]*t**3
            pz = coeffs[8] + coeffs[9]*t + coeffs[10]*t**2 + coeffs[11]*t**3
            p_poly = np.array([px, py, pz])

            p_true = path.position(theta)
            np.testing.assert_allclose(
                p_poly, p_true, atol=0.05,
                err_msg=f"Coefficient reconstruction failed at theta={theta:.2f}"
            )

    def test_build_node_params_clamps_theta(self):
        path = _make_straight_path()
        p_neg = build_node_params(path, theta=-5.0)
        p_big = build_node_params(path, theta=9999.0)
        assert not np.any(np.isnan(p_neg))
        assert not np.any(np.isnan(p_big))

    def test_build_node_params_custom_weights(self):
        path = _make_straight_path()
        p = build_node_params(path, theta=3.0, q_l=300.0, q_c=800.0)
        assert p[P_IDX_QL] == pytest.approx(300.0)
        assert p[P_IDX_QC] == pytest.approx(800.0)

    def test_build_node_params_tunnel_width_positive(self):
        path = _make_straight_path()
        for theta in np.linspace(0.0, path.total_length, 20):
            p = build_node_params(path, theta=theta)
            assert p[P_IDX_WIDTH] > 0.0, f"Width ≤ 0 at theta={theta}"


# ─────────────────────────────────────────────────────────────────────────────
# 3. OCP structure tests  (require casadi + acados_template import)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.acados
class TestOCPStructure:
    """Validate symbolic structure WITHOUT compiling C code."""

    @pytest.fixture(scope="class")
    def ocp(self):
        from ocp.mpcc_ocp import build_mpcc_ocp
        return build_mpcc_ocp(build_dir="/tmp/test_mpcc_ocp_struct")

    @pytest.fixture(scope="class")
    def model(self):
        from ocp.mpcc_ocp import _build_augmented_model
        return _build_augmented_model()

    def test_state_dimension(self, model):
        assert model.x.shape == (NX_AUG, 1)

    def test_control_dimension(self, model):
        assert model.u.shape == (NU_AUG, 1)

    def test_parameter_dimension(self, model):
        assert model.p.shape == (NP, 1)

    def test_dynamics_dimension(self, model):
        assert model.f_expl_expr.shape == (NX_AUG, 1)

    def test_implicit_form_dimension(self, model):
        assert model.f_impl_expr.shape == (NX_AUG, 1)

    def test_cost_expr_scalar(self, ocp):
        expr = ocp.model.cost_expr_ext_cost
        assert expr.shape in [(1, 1), ()], f"Cost not scalar: {expr.shape}"

    def test_terminal_cost_scalar(self, ocp):
        expr = ocp.model.cost_expr_ext_cost_e
        assert expr.shape in [(1, 1), ()], f"Terminal cost not scalar: {expr.shape}"

    def test_cost_type_external(self, ocp):
        assert ocp.cost.cost_type   == 'EXTERNAL'
        assert ocp.cost.cost_type_e == 'EXTERNAL'

    def test_path_constraint_dimension(self, ocp):
        """h(x,u): [Δf(4), tunnel(4)] = 8 components."""
        assert ocp.model.con_h_expr.shape == (8, 1)

    def test_terminal_constraint_dimension(self, ocp):
        """h_e: tunnel(4) only = 4 components."""
        assert ocp.model.con_h_expr_e.shape == (4, 1)

    def test_state_box_count(self, ocp):
        assert len(ocp.constraints.idxbx) == 5

    def test_control_box_count(self, ocp):
        assert len(ocp.constraints.idxbu) == 5

    def test_soft_constraint_count(self, ocp):
        assert len(ocp.constraints.idxsh) == 8

    def test_soft_terminal_count(self, ocp):
        assert len(ocp.constraints.idxsh_e) == 4

    def test_horizon_length(self, ocp):
        assert ocp.solver_options.N_horizon == N_HORIZON

    def test_solver_type_rti(self, ocp):
        assert ocp.solver_options.nlp_solver_type == 'SQP_RTI'

    def test_hessian_exact(self, ocp):
        assert ocp.solver_options.hessian_approx == 'EXACT'

    def test_model_name(self, ocp):
        assert ocp.model.name == "quadrotor_mpcc"


# ─────────────────────────────────────────────────────────────────────────────
# 4. Cost expression evaluation  (requires casadi)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.acados
class TestCostExpressions:
    """Evaluate symbolic cost at known states to verify signs and monotonicity."""

    @pytest.fixture(scope="class")
    def cost_fn(self):
        import casadi as ca
        from ocp.mpcc_ocp import build_mpcc_ocp
        ocp   = build_mpcc_ocp(build_dir="/tmp/test_mpcc_ocp_cost")
        model = ocp.model
        return ca.Function(
            "cost_eval",
            [model.x, model.u, model.p],
            [model.cost_expr_ext_cost],
        )

    @pytest.fixture(scope="class")
    def p_default(self):
        from ocp.param_utils import make_default_parameter_vector
        return make_default_parameter_vector()

    def _u_hover(self):
        u = np.zeros(NU_AUG)
        u[0:4] = T_HOVER
        return u

    def test_cost_positive_off_centreline(self, cost_fn, p_default):
        x = _make_hover_x0(); x[0] = 2.0   # 2m off centreline
        cost = float(cost_fn(x, self._u_hover(), p_default))
        assert cost > 0.0, f"Expected positive cost off centreline, got {cost}"

    def test_higher_vtheta_reduces_cost(self, cost_fn, p_default):
        """−μ·v_θ: higher progress rate → lower cost."""
        x_slow = _make_hover_x0(); x_slow[IDX_VTHETA] = 0.5
        x_fast = _make_hover_x0(); x_fast[IDX_VTHETA] = 3.0
        u = self._u_hover()
        c_slow = float(cost_fn(x_slow, u, p_default))
        c_fast = float(cost_fn(x_fast, u, p_default))
        assert c_fast < c_slow, \
            f"Higher v_θ should reduce cost. c_slow={c_slow:.4f}, c_fast={c_fast:.4f}"

    def test_lag_error_increases_cost(self, cost_fn, p_default):
        """Drone behind its θ prediction → more lag error → higher cost."""
        x0  = _make_hover_x0()
        x_l = _make_hover_x0(); x_l[IDX_THETA] = 3.0  # θ ahead of position
        u   = self._u_hover()
        c0  = float(cost_fn(x0, u, p_default))
        cl  = float(cost_fn(x_l, u, p_default))
        assert cl > c0, f"Lag should increase cost. c0={c0:.4f}, cl={cl:.4f}"

    def test_body_rate_penalty(self, cost_fn, p_default):
        x_calm = _make_hover_x0()
        x_spin = _make_hover_x0(); x_spin[10:13] = [3.0, 3.0, 3.0]
        u = self._u_hover()
        c_calm = float(cost_fn(x_calm, u, p_default))
        c_spin = float(cost_fn(x_spin, u, p_default))
        assert c_spin > c_calm, \
            f"High ω should increase cost. c_calm={c_calm:.4f}, c_spin={c_spin:.4f}"

    def test_thrust_increment_penalty(self, cost_fn, p_default):
        """Large Δf = f_k − f_prev → higher cost."""
        x = _make_hover_x0()
        u_smooth = self._u_hover()
        u_jerk   = self._u_hover(); u_jerk[0:4] += 2.0
        c_smooth = float(cost_fn(x, u_smooth, p_default))
        c_jerk   = float(cost_fn(x, u_jerk,   p_default))
        assert c_jerk > c_smooth, \
            f"Thrust increment should cost more. smooth={c_smooth:.4f}, jerk={c_jerk:.4f}"

    def test_cost_finite_at_random_states(self, cost_fn, p_default):
        rng = np.random.default_rng(42)
        u   = self._u_hover()
        for _ in range(30):
            x = np.zeros(NX_AUG)
            x[IDX_QW]     = 1.0
            x[IDX_THETA]  = rng.uniform(0.0, 5.0)
            x[IDX_VTHETA] = rng.uniform(0.0, 3.0)
            x[IDX_FPREV]  = T_HOVER
            cost = float(cost_fn(x, u, p_default))
            assert not np.isnan(cost), "NaN in cost"
            assert not np.isinf(cost), "Inf in cost"


# ─────────────────────────────────────────────────────────────────────────────
# 5. Full solver tests  (require compiled acados C libraries)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.slow
class TestOCPSolver:
    """Require AcadosOcpSolver — skipped unless acados is compiled and installed."""

    @pytest.fixture(scope="class")
    def solver(self):
        import tempfile
        from acados_template import AcadosOcpSolver
        from ocp.mpcc_ocp import build_mpcc_ocp
        build_dir = tempfile.mkdtemp(prefix="test_mpcc_solver_")
        ocp = build_mpcc_ocp(build_dir=build_dir)
        return AcadosOcpSolver(ocp, json_file=os.path.join(build_dir, "mpcc.json"))

    @pytest.fixture(scope="class")
    def path(self):
        return _make_straight_path()

    def _init_solver(self, solver, path):
        from ocp.solver_utils import reset_solver, inject_state, update_all_node_params
        from ocp.param_utils import make_default_parameter_vector
        x0 = _make_hover_x0()
        p0 = make_default_parameter_vector()
        reset_solver(solver, x0, p_default=p0, path=path)
        update_all_node_params(solver, path)
        inject_state(solver, x0)
        return x0

    def test_solver_builds(self, solver):
        assert solver is not None

    def test_solve_acceptable_status(self, solver, path):
        self._init_solver(solver, path)
        status = solver.solve()
        assert check_solve_status(status), f"Status {status} not acceptable"

    def test_thrust_within_bounds(self, solver, path):
        self._init_solver(solver, path)
        solver.solve()
        u = solver.get(0, 'u')
        assert np.all(u[0:4] >= F_MIN - 1e-4)
        assert np.all(u[0:4] <= F_MAX + 1e-4)

    def test_theta_increases(self, solver, path):
        self._init_solver(solver, path)
        solver.solve()
        thetas = get_theta_progress(solver)
        assert thetas[-1] > thetas[0], \
            f"θ must increase. θ_0={thetas[0]:.3f}, θ_N={thetas[-1]:.3f}"

    def test_predicted_trajectory_shapes(self, solver, path):
        self._init_solver(solver, path)
        solver.solve()
        X, U = get_predicted_trajectory(solver)
        assert X.shape == (N_HORIZON + 1, NX_AUG)
        assert U.shape == (N_HORIZON, NU_AUG)

    def test_no_nan_in_solution(self, solver, path):
        self._init_solver(solver, path)
        solver.solve()
        X, U = get_predicted_trajectory(solver)
        assert not np.any(np.isnan(X)), "NaN in X"
        assert not np.any(np.isnan(U)), "NaN in U"

    def test_vtheta_within_bounds(self, solver, path):
        self._init_solver(solver, path)
        solver.solve()
        X, _ = get_predicted_trajectory(solver)
        vt = X[:, IDX_VTHETA]
        assert np.all(vt >= VTHETA_MIN - 1e-3)
        assert np.all(vt <= VTHETA_MAX + 1e-3)

    def test_solve_time_under_dt(self, solver, path):
        self._init_solver(solver, path)
        solver.solve()
        stats = get_solve_stats(solver)
        dt    = TF / N_HORIZON
        t_tot = stats.get('time_tot')
        if t_tot is not None:
            assert t_tot < dt, \
                f"Solve {t_tot*1000:.2f}ms exceeds dt={dt*1000:.1f}ms"

    def test_warm_start_no_exception(self, solver, path):
        from ocp.solver_utils import (
            shift_solution, inject_state, update_all_node_params,
            get_predicted_trajectory, get_theta_progress,
        )
        self._init_solver(solver, path)

        # ── Solve 1 ──────────────────────────────────────────────────────────
        def _fmt(v, fmt='.2e'):
            return format(v, fmt) if v is not None else 'N/A'

        s1 = solver.solve()
        stats1 = get_solve_stats(solver)
        print(f"\n[warm_start] Solve 1: status={s1}"
              f"  res_stat={_fmt(stats1['res_stat'])}"
              f"  res_eq={_fmt(stats1['res_eq'])}"
              f"  time={_fmt(stats1['time_tot']*1000 if stats1['time_tot'] else None, '.2f')}ms")

        u_applied = solver.get(0, 'u')[0:4]
        print(f"[warm_start] u_applied = {u_applied.round(4)}  (T_hover={T_HOVER:.4f})")

        x1 = solver.get(1, 'x').copy()
        x1[IDX_FPREV] = u_applied
        print(f"[warm_start] x1: theta={x1[IDX_THETA]:.6f}  v_theta={x1[IDX_VTHETA]:.6f}"
              f"  omega={x1[10:13].round(4)}  f_prev={x1[IDX_FPREV].round(4)}")
        print(f"[warm_start] x1: pos={x1[0:3].round(4)}  q={x1[3:7].round(4)}")

        # ── Inspect pre-shift trajectory ──────────────────────────────────────
        X_pre, U_pre = get_predicted_trajectory(solver)
        thetas_pre = get_theta_progress(solver)
        print(f"[warm_start] Pre-shift theta: [{thetas_pre.min():.4f}, {thetas_pre.max():.4f}]"
              f"  monotone={all(thetas_pre[i+1] >= thetas_pre[i]-1e-9 for i in range(len(thetas_pre)-1))}")

        # Shooting gaps: ||x[k+1] - propagated|| can't be computed without the
        # integrator, but we can check state-bound violations in the warm-start.
        omega_max_ws = np.abs(X_pre[:, 10:13]).max()
        vt_min_ws    = X_pre[:, IDX_VTHETA].min()
        vt_max_ws    = X_pre[:, IDX_VTHETA].max()
        print(f"[warm_start] Pre-shift bounds: |ω|_max={omega_max_ws:.4f} (lim {OMEGA_MAX})"
              f"  v_theta=[{vt_min_ws:.4f}, {vt_max_ws:.4f}] (lim [{VTHETA_MIN},{VTHETA_MAX}])")
        if np.any(np.isnan(X_pre)) or np.any(np.isnan(U_pre)):
            print("[warm_start] WARNING: NaN in pre-shift trajectory")

        # ── Shift + inject ────────────────────────────────────────────────────
        shift_solution(solver)
        inject_state(solver, x1)
        update_all_node_params(solver, path)

        # ── Inspect post-shift trajectory ─────────────────────────────────────
        X_post, U_post = get_predicted_trajectory(solver)
        thetas_post = get_theta_progress(solver)
        print(f"[warm_start] Post-shift theta: [{thetas_post.min():.4f}, {thetas_post.max():.4f}]"
              f"  monotone={all(thetas_post[i+1] >= thetas_post[i]-1e-9 for i in range(len(thetas_post)-1))}")
        print(f"[warm_start] Post-shift node-0: theta={X_post[0, IDX_THETA]:.6f}"
              f"  v_theta={X_post[0, IDX_VTHETA]:.6f}  f_prev={X_post[0, IDX_FPREV].round(4)}")

        omega_max_ps = np.abs(X_post[:, 10:13]).max()
        vt_min_ps    = X_post[:, IDX_VTHETA].min()
        vt_max_ps    = X_post[:, IDX_VTHETA].max()
        f_min_ps     = U_post[:, 0:4].min()
        f_max_ps     = U_post[:, 0:4].max()
        print(f"[warm_start] Post-shift bounds: |ω|_max={omega_max_ps:.4f}"
              f"  v_theta=[{vt_min_ps:.4f}, {vt_max_ps:.4f}]"
              f"  f=[{f_min_ps:.4f}, {f_max_ps:.4f}]")
        if np.any(np.isnan(X_post)) or np.any(np.isnan(U_post)):
            print("[warm_start] WARNING: NaN in post-shift trajectory")

        # ── Solve 2 (the warm-started solve being tested) ─────────────────────
        solver.options_set('print_level', 1)
        status = solver.solve()
        solver.options_set('print_level', 0)

        stats2 = get_solve_stats(solver)
        print(f"[warm_start] Solve 2: status={status}"
              f"  res_stat={_fmt(stats2['res_stat'])}"
              f"  res_eq={_fmt(stats2['res_eq'])}"
              f"  res_ineq={_fmt(stats2['res_ineq'])}"
              f"  res_comp={_fmt(stats2['res_comp'])}"
              f"  time={_fmt(stats2['time_tot']*1000 if stats2['time_tot'] else None, '.2f')}ms")

        assert check_solve_status(status)


# ─────────────────────────────────────────────────────────────────────────────
# 6. Sanity check  (standalone, also a pytest slow test)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.slow
def test_single_step_sanity_check():
    """
    Phase 3 sanity check: build → compile → one solve → print diagnostics.
    Run standalone: pytest tests/test_ocp.py::test_single_step_sanity_check -v -s
    """
    import tempfile
    from acados_template import AcadosOcpSolver
    from ocp.mpcc_ocp import build_mpcc_ocp, make_default_parameter_vector
    from ocp.solver_utils import (
        reset_solver, inject_state, update_all_node_params,
        get_predicted_trajectory, get_theta_progress, get_solve_stats,
    )

    print("\n" + "=" * 60)
    print("  MPCC OCP — Phase 3 Single-Step Sanity Check")
    print("=" * 60)

    path = _make_straight_path()
    print(f"  Path: straight, length={path.total_length:.1f}m, {path.num_gates} gates")

    build_dir = tempfile.mkdtemp(prefix="sanity_mpcc_")
    ocp = build_mpcc_ocp(build_dir=build_dir)
    dt_ms = TF / N_HORIZON * 1000
    print(f"  OCP: N={N_HORIZON}, tf={TF}s, dt={dt_ms:.1f}ms")
    print("  Compiling solver (~30s first run)...")

    solver = AcadosOcpSolver(
        ocp,
        json_file=os.path.join(build_dir, "mpcc.json"),
        verbose=False,
    )
    print("  Compiled OK.\n")

    x0  = _make_hover_x0()
    p0  = make_default_parameter_vector()
    reset_solver(solver, x0, p_default=p0, v_theta_init=1.0)
    update_all_node_params(solver, path)
    inject_state(solver, x0)

    status = solver.solve()
    stats  = get_solve_stats(solver)
    ok     = check_solve_status(status, verbose=True)

    u_opt  = solver.get(0, 'u')
    X, U   = get_predicted_trajectory(solver)
    thetas = get_theta_progress(solver)

    print(f"  Status:     {status}  ({'OK' if ok else 'FAIL'})")
    print(f"  Solve time: {(stats.get('time_tot') or 0)*1000:.2f}ms  "
          f"(budget: {dt_ms:.1f}ms)")
    print(f"\n  u*[0]:  f={u_opt[:4].round(4)}N  a_θ={u_opt[4]:.4f}m/s²")
    print(f"  Σf = {u_opt[:4].sum():.4f}N  (weight = {0.5*9.81:.4f}N)")
    print(f"\n  θ[0]={thetas[0]:.3f}m  →  θ[N]={thetas[-1]:.3f}m  "
          f"({'↑ increasing ✓' if thetas[-1] > thetas[0] else '✗ NOT increasing'})")

    f_ok  = np.all(U[:, 0:4] >= F_MIN - 1e-3) and np.all(U[:, 0:4] <= F_MAX + 1e-3)
    vt_ok = np.all(X[:, IDX_VTHETA] >= VTHETA_MIN - 1e-3)
    nan_ok = not np.any(np.isnan(X)) and not np.any(np.isnan(U))

    print(f"\n  Thrust bounds:  {'✓' if f_ok  else '✗'}")
    print(f"  v_θ bounds:     {'✓' if vt_ok else '✗'}")
    print(f"  NaN-free:       {'✓' if nan_ok else '✗'}")

    all_ok = ok and thetas[-1] > thetas[0] and f_ok and nan_ok
    print(f"\n  {'Phase 3 PASSED ✓' if all_ok else 'Phase 3 FAILED ✗'}")
    print("=" * 60)

    assert ok
    assert thetas[-1] > thetas[0], "θ must increase"
    assert f_ok,  "Thrust bounds violated"
    assert nan_ok, "NaN in solution"


if __name__ == "__main__":
    # Run fast tests only when executed directly
    pytest.main([__file__, "-v", "-m", "not slow and not acados"])