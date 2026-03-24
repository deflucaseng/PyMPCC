"""
test_model.py
=============
Unit tests for models/quadrotor_model.py.

Run with:
    python -m pytest tests/test_model.py -v

Every test has a single clear purpose and a tight tolerance so that subtle
dynamics bugs are caught early, before they corrupt the acados OCP.
"""

import numpy as np
import pytest
import sys
import os

# Allow running from repo root or tests/ directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.quadrotor_model import (
    export_quadrotor_model,
    make_dynamics_function,
    hover_state,
    hover_control,
    quaternion_to_rotation_matrix,
    quaternion_multiply,
    NX, NU,
    IDX_PX, IDX_PY, IDX_PZ,
    IDX_QW, IDX_QX, IDX_QY, IDX_QZ,
    IDX_VX, IDX_VY, IDX_VZ,
    IDX_WX, IDX_WY, IDX_WZ,
)

import casadi as ca

# ─────────────────────────────────────────────────────────────────────────────
# Shared fixtures
# ─────────────────────────────────────────────────────────────────────────────

MASS    = 0.5
GRAVITY = 9.81
T_HOVER = MASS * GRAVITY / 4.0   # ~1.226 N per rotor

@pytest.fixture(scope="module")
def model():
    """Build the model once for the whole test module."""
    return export_quadrotor_model(mass=MASS, gravity=GRAVITY)

@pytest.fixture(scope="module")
def f(model):
    """CasADi dynamics function f(x, u) → ẋ."""
    return make_dynamics_function(model)

def eval_f(f, x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Evaluate f and return a flat numpy array."""
    return np.array(f(x, u)).flatten()


# ─────────────────────────────────────────────────────────────────────────────
# 1. Model structure tests
# ─────────────────────────────────────────────────────────────────────────────

class TestModelStructure:

    def test_state_dimension(self, model):
        """State vector must have exactly 13 components."""
        assert model.x.shape == (NX, 1), (
            f"Expected state shape ({NX}, 1), got {model.x.shape}"
        )

    def test_control_dimension(self, model):
        """Control vector must have exactly 4 components."""
        assert model.u.shape == (NU, 1), (
            f"Expected control shape ({NU}, 1), got {model.u.shape}"
        )

    def test_dynamics_dimension(self, model):
        """f_expl_expr must produce a 13-vector."""
        assert model.f_expl_expr.shape == (NX, 1), (
            f"Expected f_expl shape ({NX}, 1), got {model.f_expl_expr.shape}"
        )

    def test_implicit_form_dimension(self, model):
        """f_impl_expr = ẋ - f_expl must also be (13,1)."""
        assert model.f_impl_expr.shape == (NX, 1)

    def test_model_name(self, model):
        assert model.name == "quadrotor"


# ─────────────────────────────────────────────────────────────────────────────
# 2. Hover equilibrium tests
# ─────────────────────────────────────────────────────────────────────────────

class TestHoverEquilibrium:
    """
    At hover:  x = [0,0,h, 1,0,0,0, 0,0,0, 0,0,0]
               u = [mg/4, mg/4, mg/4, mg/4]
    → ẋ should be the zero vector (all derivatives zero).
    """

    def test_position_derivative_is_zero(self, f):
        x = hover_state(height=1.0)
        u = hover_control(MASS, GRAVITY)
        xdot = eval_f(f, x, u)
        np.testing.assert_allclose(
            xdot[IDX_PX:IDX_PZ+1], 0.0, atol=1e-8,
            err_msg="dp/dt must be zero at hover (velocity is zero)"
        )

    def test_quaternion_derivative_is_zero(self, f):
        x = hover_state()
        u = hover_control(MASS, GRAVITY)
        xdot = eval_f(f, x, u)
        np.testing.assert_allclose(
            xdot[IDX_QW:IDX_QZ+1], 0.0, atol=1e-8,
            err_msg="dq/dt must be zero at hover (angular velocity is zero)"
        )

    def test_linear_acceleration_is_zero(self, f):
        x = hover_state()
        u = hover_control(MASS, GRAVITY)
        xdot = eval_f(f, x, u)
        np.testing.assert_allclose(
            xdot[IDX_VX:IDX_VZ+1], 0.0, atol=1e-8,
            err_msg="dv/dt must be zero at hover (thrust exactly cancels gravity)"
        )

    def test_angular_acceleration_is_zero(self, f):
        x = hover_state()
        u = hover_control(MASS, GRAVITY)
        xdot = eval_f(f, x, u)
        np.testing.assert_allclose(
            xdot[IDX_WX:IDX_WZ+1], 0.0, atol=1e-8,
            err_msg="dω/dt must be zero at hover (balanced rotor torques)"
        )

    def test_full_hover_derivative_is_zero(self, f):
        """Omnibus check: the entire ẋ must be zero."""
        x = hover_state()
        u = hover_control(MASS, GRAVITY)
        xdot = eval_f(f, x, u)
        np.testing.assert_allclose(
            xdot, 0.0, atol=1e-7,
            err_msg="Full state derivative must be zero vector at hover"
        )


# ─────────────────────────────────────────────────────────────────────────────
# 3. Physical correctness tests
# ─────────────────────────────────────────────────────────────────────────────

class TestPhysicalCorrectness:

    def test_full_throttle_produces_upward_acceleration(self, f):
        """
        All rotors at maximum thrust → net vertical acceleration must be
        upward (positive z in ENU). This checks the gravity sign convention.
        """
        T_max = 5.0   # N per rotor
        x = hover_state()
        u = np.array([T_max, T_max, T_max, T_max])
        xdot = eval_f(f, x, u)
        az = xdot[IDX_VZ]
        assert az > 0, (
            f"Expected positive z-acceleration at full throttle, got az={az:.4f}. "
            "Check gravity sign convention (+z is up in ENU)."
        )

    def test_zero_thrust_produces_free_fall(self, f):
        """
        All rotors off → vertical acceleration must equal -g.
        """
        x = hover_state()
        u = np.zeros(NU)
        xdot = eval_f(f, x, u)
        az = xdot[IDX_VZ]
        np.testing.assert_allclose(
            az, -GRAVITY, atol=1e-8,
            err_msg=f"Free-fall acceleration should be -g={-GRAVITY}, got {az}"
        )

    def test_roll_torque_direction(self, f):
        """
        Positive roll torque (τx > 0) → positive angular acceleration about x.
        Achieved by: T1, T4 > T2, T3  (left rotors faster than right).
        """
        x = hover_state()
        delta = 0.5   # N
        u = np.array([T_HOVER + delta,  # T1 front-left
                      T_HOVER - delta,  # T2 front-right
                      T_HOVER - delta,  # T3 rear-right
                      T_HOVER + delta]) # T4 rear-left
        xdot = eval_f(f, x, u)
        dwx = xdot[IDX_WX]
        assert dwx > 0, (
            f"Expected positive roll rate derivative from left-heavy thrust, got {dwx:.4f}"
        )

    def test_pitch_torque_direction(self, f):
        """
        Positive pitch torque (τy > 0) → positive angular acceleration about y.
        Achieved by: T1, T2 > T3, T4  (front rotors faster than rear).
        """
        x = hover_state()
        delta = 0.5
        u = np.array([T_HOVER + delta,  # T1 front-left
                      T_HOVER + delta,  # T2 front-right
                      T_HOVER - delta,  # T3 rear-right
                      T_HOVER - delta]) # T4 rear-left
        xdot = eval_f(f, x, u)
        dwy = xdot[IDX_WY]
        assert dwy > 0, (
            f"Expected positive pitch rate derivative from front-heavy thrust, got {dwy:.4f}"
        )

    def test_yaw_torque_direction(self, f):
        """
        Positive yaw torque (τz > 0) → positive yaw rate derivative.
        X-config: T2, T4 CW rotors dominate → τz > 0 when T2+T4 > T1+T3.
        """
        x = hover_state()
        delta = 0.5
        u = np.array([T_HOVER - delta,  # T1 CCW
                      T_HOVER + delta,  # T2 CW
                      T_HOVER - delta,  # T3 CCW
                      T_HOVER + delta]) # T4 CW
        xdot = eval_f(f, x, u)
        dwz = xdot[IDX_WZ]
        assert dwz > 0, (
            f"Expected positive yaw rate derivative from CW-dominant rotors, got {dwz:.4f}"
        )

    def test_horizontal_thrust_from_tilt(self, f):
        """
        A tilted drone (pitched 30° nose-down in body frame) with hover thrust
        should produce a net forward (positive x) acceleration in world frame.
        """
        # 30° pitch rotation: q = [cos(15°), 0, sin(15°), 0]
        angle = np.deg2rad(15.0)
        x = hover_state()
        x[IDX_QW] =  np.cos(angle)
        x[IDX_QX] =  0.0
        x[IDX_QY] =  np.sin(angle)
        x[IDX_QZ] =  0.0
        u = hover_control(MASS, GRAVITY)
        xdot = eval_f(f, x, u)
        # With a nose-down (positive pitch around y) tilt in ENU,
        # thrust component in world-x should be positive
        ax = xdot[IDX_VX]
        assert ax > 0, (
            f"Expected positive x-acceleration from forward tilt, got {ax:.4f}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# 4. Quaternion kinematics tests
# ─────────────────────────────────────────────────────────────────────────────

class TestQuaternionKinematics:

    def test_dq_zero_at_zero_angular_velocity(self, f):
        """With ω = 0, quaternion must not change regardless of attitude."""
        for qw, qx, qy, qz in [
            (1.0, 0.0, 0.0, 0.0),                             # identity
            (0.707, 0.707, 0.0, 0.0),                         # 90° roll
            (0.5, 0.5, 0.5, 0.5),                             # 120° rotation
        ]:
            q = np.array([qw, qx, qy, qz])
            q /= np.linalg.norm(q)   # normalise
            x = hover_state()
            x[IDX_QW:IDX_QZ+1] = q
            u = hover_control(MASS, GRAVITY)
            xdot = eval_f(f, x, u)
            np.testing.assert_allclose(
                xdot[IDX_QW:IDX_QZ+1], 0.0, atol=1e-8,
                err_msg=f"dq/dt must be 0 when ω=0, for q={q}"
            )

    def test_quaternion_norm_conserved_by_kinematics(self, f):
        """
        The derivative of ‖q‖² is 2 q·q̇.
        For the quaternion kinematics formula this must equal zero:
            d/dt ‖q‖² = 2 q · (0.5 q ⊗ [0,ω]) = 0
        i.e. q̇ is always orthogonal to q.
        """
        rng = np.random.default_rng(42)
        for _ in range(20):
            x = hover_state()
            q = rng.standard_normal(4)
            q /= np.linalg.norm(q)
            x[IDX_QW:IDX_QZ+1] = q
            x[IDX_WX:IDX_WZ+1] = rng.standard_normal(3) * 2.0  # random ω

            xdot = eval_f(f, x, hover_control(MASS, GRAVITY))
            q_dot = xdot[IDX_QW:IDX_QZ+1]
            d_norm_sq = 2.0 * np.dot(q, q_dot)
            np.testing.assert_allclose(
                d_norm_sq, 0.0, atol=1e-8,
                err_msg="q̇ must be orthogonal to q (norm conservation)"
            )

    def test_quaternion_norm_stable_under_rk4(self):
        """
        Forward-simulate 200 steps of RK4 at 50 Hz with random angular velocity.
        Quaternion norm must stay within 0.001 of 1.0 throughout.
        Validated WITHOUT acados — pure Python RK4 so we isolate the formula.
        """
        model  = export_quadrotor_model()
        f_func = make_dynamics_function(model)

        x = hover_state()
        # Spin at 1 rad/s about each axis
        x[IDX_WX:IDX_WZ+1] = np.array([0.5, 0.3, 0.8])
        u = hover_control(MASS, GRAVITY)
        dt = 0.02   # 50 Hz

        def rk4_step(x_k, u_k, h):
            k1 = eval_f(f_func, x_k, u_k)
            k2 = eval_f(f_func, x_k + h/2 * k1, u_k)
            k3 = eval_f(f_func, x_k + h/2 * k2, u_k)
            k4 = eval_f(f_func, x_k + h * k3, u_k)
            return x_k + h/6 * (k1 + 2*k2 + 2*k3 + k4)

        for step in range(200):
            x = rk4_step(x, u, dt)
            q_norm = np.linalg.norm(x[IDX_QW:IDX_QZ+1])
            assert abs(q_norm - 1.0) < 1e-3, (
                f"Quaternion norm drifted to {q_norm:.6f} at step {step}. "
                "Check quaternion kinematics formula."
            )


# ─────────────────────────────────────────────────────────────────────────────
# 5. Rotation matrix tests
# ─────────────────────────────────────────────────────────────────────────────

class TestRotationMatrix:

    def _eval_R(self, q_np: np.ndarray) -> np.ndarray:
        """Evaluate rotation matrix for a numpy quaternion [w,x,y,z]."""
        q_sym = ca.SX.sym("q", 4)
        R_expr = quaternion_to_rotation_matrix(q_sym)
        R_func = ca.Function("R", [q_sym], [R_expr])
        return np.array(R_func(q_np)).reshape(3, 3)

    def test_identity_quaternion_gives_identity_matrix(self):
        R = self._eval_R(np.array([1.0, 0.0, 0.0, 0.0]))
        np.testing.assert_allclose(R, np.eye(3), atol=1e-10)

    def test_R_is_orthogonal(self):
        """R @ Rᵀ = I  for any unit quaternion."""
        rng = np.random.default_rng(7)
        for _ in range(10):
            q = rng.standard_normal(4)
            q /= np.linalg.norm(q)
            R = self._eval_R(q)
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-10,
                                       err_msg=f"R not orthogonal for q={q}")

    def test_R_has_determinant_plus_one(self):
        """det(R) = +1  (proper rotation, not reflection)."""
        rng = np.random.default_rng(13)
        for _ in range(10):
            q = rng.standard_normal(4)
            q /= np.linalg.norm(q)
            R = self._eval_R(q)
            det = np.linalg.det(R)
            np.testing.assert_allclose(det, 1.0, atol=1e-10,
                                       err_msg=f"det(R)={det:.8f}, expected 1")

    def test_90deg_roll_rotates_y_to_z(self):
        """
        90° roll about body-x:  q = [cos45°, sin45°, 0, 0]
        Body y-axis → world z-axis.
        """
        angle = np.deg2rad(90.0)
        q = np.array([np.cos(angle/2), np.sin(angle/2), 0.0, 0.0])
        R = self._eval_R(q)
        y_body   = np.array([0.0, 1.0, 0.0])
        y_world  = R @ y_body
        np.testing.assert_allclose(y_world, [0.0, 0.0, 1.0], atol=1e-10,
                                   err_msg="90° roll should map body-y to world-z")

    def test_90deg_pitch_rotates_x_to_negative_z(self):
        """
        90° pitch about body-y:  q = [cos45°, 0, sin45°, 0]
        Body x-axis → -world z-axis  (nose pitches down).
        """
        angle = np.deg2rad(90.0)
        q = np.array([np.cos(angle/2), 0.0, np.sin(angle/2), 0.0])
        R = self._eval_R(q)
        x_body  = np.array([1.0, 0.0, 0.0])
        x_world = R @ x_body
        np.testing.assert_allclose(x_world, [0.0, 0.0, -1.0], atol=1e-10,
                                   err_msg="90° pitch should map body-x to -world-z")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Helper function tests
# ─────────────────────────────────────────────────────────────────────────────

class TestHelpers:

    def test_hover_state_shape(self):
        x = hover_state()
        assert x.shape == (NX,)

    def test_hover_state_quaternion_is_identity(self):
        x = hover_state()
        np.testing.assert_array_equal(x[IDX_QW:IDX_QZ+1], [1.0, 0.0, 0.0, 0.0])

    def test_hover_state_height(self):
        x = hover_state(height=3.5)
        assert x[IDX_PZ] == 3.5

    def test_hover_state_zero_velocity(self):
        x = hover_state()
        np.testing.assert_array_equal(x[IDX_VX:IDX_VZ+1], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(x[IDX_WX:IDX_WZ+1], [0.0, 0.0, 0.0])

    def test_hover_control_shape(self):
        u = hover_control(MASS, GRAVITY)
        assert u.shape == (NU,)

    def test_hover_control_value(self):
        u = hover_control(MASS, GRAVITY)
        expected = MASS * GRAVITY / 4.0
        np.testing.assert_allclose(u, expected, atol=1e-10)

    def test_hover_control_sum_equals_weight(self):
        u = hover_control(MASS, GRAVITY)
        np.testing.assert_allclose(np.sum(u), MASS * GRAVITY, atol=1e-10,
                                   err_msg="Sum of rotor thrusts must equal vehicle weight")

    def test_make_dynamics_function_callable(self, model):
        f = make_dynamics_function(model)
        x = hover_state()
        u = hover_control(MASS, GRAVITY)
        result = eval_f(f, x, u)
        assert result.shape == (NX,)

    def test_quaternion_multiply_identity(self):
        """q ⊗ identity = q"""
        q_sym = ca.SX.sym("q", 4)
        identity = ca.DM([1.0, 0.0, 0.0, 0.0])
        prod_expr = quaternion_multiply(q_sym, identity)
        prod_func = ca.Function("qmul", [q_sym], [prod_expr])

        rng = np.random.default_rng(0)
        for _ in range(5):
            q = rng.standard_normal(4)
            q /= np.linalg.norm(q)
            result = np.array(prod_func(q)).flatten()
            np.testing.assert_allclose(result, q, atol=1e-10)


# ─────────────────────────────────────────────────────────────────────────────
# 7. Numerical sanity checks (catch NaN / Inf)
# ─────────────────────────────────────────────────────────────────────────────

class TestNumericalSanity:

    def test_no_nan_at_hover(self, f):
        x = hover_state()
        u = hover_control(MASS, GRAVITY)
        xdot = eval_f(f, x, u)
        assert not np.any(np.isnan(xdot)), "NaN in ẋ at hover"
        assert not np.any(np.isinf(xdot)), "Inf in ẋ at hover"

    def test_no_nan_at_zero_thrust(self, f):
        x = hover_state()
        u = np.zeros(NU)
        xdot = eval_f(f, x, u)
        assert not np.any(np.isnan(xdot))
        assert not np.any(np.isinf(xdot))

    def test_no_nan_at_random_states(self, f):
        rng = np.random.default_rng(99)
        for _ in range(30):
            x = rng.standard_normal(NX)
            q = x[IDX_QW:IDX_QZ+1]
            q /= (np.linalg.norm(q) + 1e-12)
            x[IDX_QW:IDX_QZ+1] = q
            u = np.clip(rng.standard_normal(NU) * 2.0 + T_HOVER, 0.0, 5.0)
            xdot = eval_f(f, x, u)
            assert not np.any(np.isnan(xdot)), f"NaN at random state {x}"
            assert not np.any(np.isinf(xdot)), f"Inf at random state {x}"


if __name__ == "__main__":
    # Run directly: python tests/test_model.py
    import pytest
    pytest.main([__file__, "-v"])