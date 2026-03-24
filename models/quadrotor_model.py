"""
quadrotor_model.py
==================
CasADi / acados AcadosModel for a quadrotor in ENU frame.

State vector  x  ∈ ℝ¹³
    x[0:3]   p   = [px, py, pz]        world-frame position      (m)
    x[3:7]   q   = [qw, qx, qy, qz]   unit quaternion (body→world)
    x[7:10]  v   = [vx, vy, vz]        world-frame velocity       (m/s)
    x[10:13] ω   = [ωx, ωy, ωz]        body-frame angular velocity (rad/s)

Control vector  u  ∈ ℝ⁴
    u[0..3]  T   = [T1, T2, T3, T4]    individual rotor thrusts   (N)
                   Layout (top view, X-config):
                       T1 (front-left)   T2 (front-right)
                       T3 (rear-right)   T4 (rear-left)

    Rotation direction (standard X-config):
        T1: CCW,  T2: CW,  T3: CCW,  T4: CW

Coordinate frame: ENU (x=East, y=North, z=Up).
Gravity acts in the -z direction.

Dependencies
------------
    pip install casadi acados-template
    (acados must be built and LD_LIBRARY_PATH set)
"""

import casadi as ca
import numpy as np
from acados_template import AcadosModel

# ─────────────────────────────────────────────────────────────────────────────
# State / control index constants (import these elsewhere to avoid magic numbers)
# ─────────────────────────────────────────────────────────────────────────────
IDX_PX,  IDX_PY,  IDX_PZ  = 0, 1, 2
IDX_QW,  IDX_QX,  IDX_QY,  IDX_QZ = 3, 4, 5, 6
IDX_VX,  IDX_VY,  IDX_VZ  = 7, 8, 9
IDX_WX,  IDX_WY,  IDX_WZ  = 10, 11, 12

IDX_T1, IDX_T2, IDX_T3, IDX_T4 = 0, 1, 2, 3

NX = 13   # number of states
NU = 4    # number of controls


def quaternion_multiply(q1: ca.SX, q2: ca.SX) -> ca.SX:
    """
    Hamilton product q1 ⊗ q2.
    Both quaternions in [w, x, y, z] convention.
    Returns [w, x, y, z].
    """
    w1, x1, y1, z1 = q1[0], q1[1], q1[2], q1[3]
    w2, x2, y2, z2 = q2[0], q2[1], q2[2], q2[3]
    return ca.vertcat(
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    )


def quaternion_to_rotation_matrix(q: ca.SX) -> ca.SX:
    """
    Rotation matrix R from body frame to world frame (ENU).
    q = [qw, qx, qy, qz]  (unit quaternion).

    v_world = R @ v_body

    Uses the standard formula avoiding repeated terms via intermediate variables.
    """
    qw, qx, qy, qz = q[0], q[1], q[2], q[3]

    # Squared terms
    qx2 = qx * qx
    qy2 = qy * qy
    qz2 = qz * qz

    # Cross terms
    qwqx = qw * qx
    qwqy = qw * qy
    qwqz = qw * qz
    qxqy = qx * qy
    qxqz = qx * qz
    qyqz = qy * qz

    R = ca.vertcat(
        ca.horzcat(1 - 2*(qy2 + qz2),   2*(qxqy - qwqz),   2*(qxqz + qwqy)),
        ca.horzcat(2*(qxqy + qwqz),   1 - 2*(qx2 + qz2),   2*(qyqz - qwqx)),
        ca.horzcat(2*(qxqz - qwqy),     2*(qyqz + qwqx), 1 - 2*(qx2 + qy2)),
    )
    return R   # shape (3, 3)


def export_quadrotor_model(
    mass: float        = 0.5,       # kg
    gravity: float     = 9.81,      # m/s²
    arm_length: float  = 0.17,      # m  (centre to rotor)
    c_tau: float       = 0.0133,    # Nm/N  (torque / thrust ratio)
    Jx: float          = 2.3e-3,    # kg·m²
    Jy: float          = 2.3e-3,    # kg·m²
    Jz: float          = 4.0e-3,    # kg·m²
    name: str          = "quadrotor",
) -> AcadosModel:
    """
    Build and return an AcadosModel for the quadrotor.

    Parameters
    ----------
    mass        : vehicle mass [kg]
    gravity     : gravitational acceleration [m/s²]
    arm_length  : distance from centre to each rotor [m]
    c_tau       : ratio of rotor drag torque to thrust (dimensionless-ish)
    Jx, Jy, Jz : principal moments of inertia [kg·m²]
    name        : name string used by acados for code generation

    Returns
    -------
    model : AcadosModel
        Populated with x, u, xdot, f_expl_expr, f_impl_expr, name.
    """

    # ── Symbolic state ────────────────────────────────────────────────────
    px  = ca.SX.sym("px");  py  = ca.SX.sym("py");  pz  = ca.SX.sym("pz")
    qw  = ca.SX.sym("qw");  qx  = ca.SX.sym("qx")
    qy  = ca.SX.sym("qy");  qz  = ca.SX.sym("qz")
    vx  = ca.SX.sym("vx");  vy  = ca.SX.sym("vy");  vz  = ca.SX.sym("vz")
    wx  = ca.SX.sym("wx");  wy  = ca.SX.sym("wy");  wz  = ca.SX.sym("wz")

    p = ca.vertcat(px, py, pz)
    q = ca.vertcat(qw, qx, qy, qz)
    v = ca.vertcat(vx, vy, vz)
    w = ca.vertcat(wx, wy, wz)
    x = ca.vertcat(p, q, v, w)   # 13-vector

    # ── Symbolic controls ─────────────────────────────────────────────────
    T1 = ca.SX.sym("T1")
    T2 = ca.SX.sym("T2")
    T3 = ca.SX.sym("T3")
    T4 = ca.SX.sym("T4")
    u  = ca.vertcat(T1, T2, T3, T4)

    # ── Symbolic state derivative (for implicit form) ─────────────────────
    xdot = ca.SX.sym("xdot", NX)

    # ── Physical parameters ───────────────────────────────────────────────
    m   = mass
    g   = gravity
    l   = arm_length
    c   = c_tau
    J   = ca.diag(ca.vertcat(Jx, Jy, Jz))   # inertia tensor (body frame)

    # ── Rotation matrix  R : body → world ────────────────────────────────
    R = quaternion_to_rotation_matrix(q)

    # ── 1. Position kinematics ────────────────────────────────────────────
    #   dp/dt = v  (world frame)
    p_dot = v

    # ── 2. Quaternion kinematics ──────────────────────────────────────────
    #   dq/dt = 0.5 * q ⊗ [0, ω]   where ω is in body frame
    #   Expand the product analytically for efficiency:
    #       [dqw/dt]   [-qx  -qy  -qz] [ωx]
    #       [dqx/dt] = [ qw  -qz   qy] [ωy]  × 0.5
    #       [dqy/dt]   [ qz   qw  -qx] [ωz]
    #       [dqz/dt]   [-qy   qx   qw]
    q_dot = 0.5 * ca.vertcat(
        -qx*wx - qy*wy - qz*wz,
         qw*wx + qy*wz - qz*wy,
         qw*wy - qx*wz + qz*wx,
         qw*wz + qx*wy - qy*wx,
    )

    # ── 3. Translational dynamics (Newton's 2nd law, world frame) ─────────
    #   m * dv/dt = -m*g*ẑ + R * [0, 0, T_total]ᵀ
    T_total  = T1 + T2 + T3 + T4
    T_body   = ca.vertcat(0.0, 0.0, T_total)
    gravity_world = ca.vertcat(0.0, 0.0, -g)

    v_dot = gravity_world + (1.0 / m) * (R @ T_body)

    # ── 4. Rotational dynamics (Euler's equation, body frame) ────────────
    #   J * dω/dt = τ - ω × (J * ω)
    #
    #   X-config torque allocation (ENU body axes: x→forward, y→left, z→up):
    #     Rotor positions (body frame):
    #       T1: (+ l/√2, + l/√2, 0)   front-left  CCW → positive torque z
    #       T2: (+ l/√2, - l/√2, 0)   front-right CW  → negative torque z
    #       T3: (- l/√2, - l/√2, 0)   rear-right  CCW → positive torque z
    #       T4: (- l/√2, + l/√2, 0)   rear-left   CW  → negative torque z
    #
    #     Roll  (τx):  (+T1 - T2 - T3 + T4) * l/√2
    #     Pitch (τy):  (+T1 + T2 - T3 - T4) * l/√2
    #     Yaw   (τz):  (-T1 + T2 - T3 + T4) * c_tau
    sqrt2_inv = 1.0 / ca.sqrt(2.0)
    tau = ca.vertcat(
         (T1 - T2 - T3 + T4) * l * sqrt2_inv,   # roll
         (T1 + T2 - T3 - T4) * l * sqrt2_inv,   # pitch
        (-T1 + T2 - T3 + T4) * c,               # yaw
    )

    Jw        = J @ w                              # J·ω
    gyroscopic = ca.cross(w, Jw)                   # ω × (J·ω)
    w_dot     = ca.solve(J, tau - gyroscopic)

    # ── Full explicit ODE ─────────────────────────────────────────────────
    f_expl = ca.vertcat(p_dot, q_dot, v_dot, w_dot)   # shape (13,)

    # ── Assemble AcadosModel ──────────────────────────────────────────────
    model            = AcadosModel()
    model.name       = name
    model.x          = x
    model.u          = u
    model.xdot       = xdot
    model.f_expl_expr = f_expl
    model.f_impl_expr = xdot - f_expl   # F(ẋ, x, u) = 0  (for IRK)

    return model


# ─────────────────────────────────────────────────────────────────────────────
# Convenience helpers (used by tests and plant)
# ─────────────────────────────────────────────────────────────────────────────

def hover_state(height: float = 1.0) -> np.ndarray:
    """
    Return a hover equilibrium state at the given altitude.
    Quaternion = identity [1,0,0,0], all velocities zero.
    """
    x0 = np.zeros(NX)
    x0[IDX_PZ] = height
    x0[IDX_QW] = 1.0    # identity quaternion
    return x0


def hover_control(mass: float = 0.5, gravity: float = 9.81) -> np.ndarray:
    """
    Return the thrust vector that exactly counteracts gravity at hover.
    Each rotor carries an equal share: T_i = m*g / 4.
    """
    T_hover = mass * gravity / 4.0
    return np.array([T_hover, T_hover, T_hover, T_hover])


def make_dynamics_function(model: AcadosModel) -> ca.Function:
    """
    Wrap f_expl_expr in a callable CasADi Function for offline evaluation.

    Usage:
        f = make_dynamics_function(model)
        xdot = f(x, u)   →  numpy array of shape (13,)
    """
    return ca.Function(
        "f_quad",
        [model.x, model.u],
        [model.f_expl_expr],
        ["x", "u"],
        ["xdot"],
    )