"""
mpcc_ocp.py
===========
Builds the full MPCC Optimal Control Problem for the quadrotor,
exactly as formulated in equations (1)–(6) of the paper.

Augmented state  x_aug ∈ ℝ¹⁹
──────────────────────────────
 [0:3]   p       position              (m)
 [3:7]   q       unit quaternion       (—)
 [7:10]  v       world-frame velocity  (m/s)
 [10:13] ω       body rates            (rad/s)
 [13]    θ       path progress         (m arc-length)
 [14]    v_θ     progress rate         (m/s)
 [15:19] f_prev  previous rotor thrust (N)  ← for Δf cost term

Augmented control  u_aug ∈ ℝ⁵
───────────────────────────────
 [0:4]  f      rotor thrusts     (N)
 [4]    a_θ    progress accel    (m/s²)

Runtime parameters  p ∈ ℝ²⁴  (set per shooting node)
──────────────────────────────────────────────────────
 [0:12]  cubic polynomial coefficients for P(θ)  [a0x..a3z]
 [12:15] Bishop normal  n̂(θ)
 [15:18] Bishop binormal  b̂(θ)
 [18:21] Centreline position  P_ref(θ)
 [21]    Tunnel half-width  w(θ)
 [22]    Lag weight  q_l  (tunable by TuRBO)
 [23]    Contour weight  q_c  (tunable by TuRBO)

Dependencies
────────────
    pip install casadi acados-template numpy
    acados built with Python bindings
"""

from __future__ import annotations

import os
import numpy as np
import casadi as ca
try:
    from acados_template import AcadosOcp, AcadosModel
except ImportError:
    AcadosOcp = None; AcadosModel = None  # type: ignore

# Local imports
from models.quadrotor_model import (
    quaternion_to_rotation_matrix,
    IDX_QW, IDX_QX, IDX_QY, IDX_QZ,
)
from config.ocp_params import (
    # Physical
    MASS, GRAVITY, ARM_LENGTH, C_TAU, JX, JY, JZ,
    # Dimensions
    NX_AUG, NU_AUG, NP,
    IDX_P, IDX_Q, IDX_V, IDX_W,
    IDX_THETA, IDX_VTHETA, IDX_FPREV,
    IDX_F, IDX_ATHETA,
    P_IDX_COEFFS, P_IDX_NORMAL, P_IDX_BINORMAL,
    P_IDX_PREF, P_IDX_WIDTH, P_IDX_QL, P_IDX_QC,
    # Horizon
    N_HORIZON, TF,
    # Default weights
    QL, QC, QW, R_VTHETA, R_DELTAF, MU,
    QL_E_SCALE, QC_E_SCALE,
    LEVENBERG_MARQUARDT,
    # Bounds
    OMEGA_MAX, THETA_MAX, VTHETA_MIN, VTHETA_MAX,
    F_MIN, F_MAX, A_THETA_MIN, A_THETA_MAX, DELTA_F_MAX,
    T_HOVER,
    # Soft constraint weights
    TUNNEL_ZL, TUNNEL_ZU, TUNNEL_ZL2, TUNNEL_ZU2,
    # Solver
    INTEGRATOR_TYPE, NUM_STAGES, NUM_STEPS,
    QP_SOLVER, QP_ITER_MAX, QP_WARM_START,
    NLP_SOLVER_TYPE, HESSIAN_APPROX, PRINT_LEVEL,
)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Augmented dynamics model  (equations 1 + 2 + θ kinematics)
# ─────────────────────────────────────────────────────────────────────────────

def _build_augmented_model() -> AcadosModel:
    """
    Build AcadosModel for the augmented state x_aug ∈ ℝ¹⁹.

    Extends the 13-state quadrotor dynamics (eq. 1–2) with:
        dθ/dt   = v_θ          (progress kinematics)
        dv_θ/dt = a_θ          (progress dynamics)
        df_prev/dt = 0         (f_prev is updated discretely via warm-start)

    The residual term g(x,u) from the paper is zero here (Phase 3).
    It is added later via L4CasADi once real-world data is available.

    Runtime parameters (model.p) hold the path geometry — they are NOT
    optimised; they are set per shooting node before each solve.
    """

    # ── Symbolic base drone state ─────────────────────────────────────────
    px  = ca.SX.sym("px");  py  = ca.SX.sym("py");  pz  = ca.SX.sym("pz")
    qw  = ca.SX.sym("qw");  qx  = ca.SX.sym("qx")
    qy  = ca.SX.sym("qy");  qz  = ca.SX.sym("qz")
    vx  = ca.SX.sym("vx");  vy  = ca.SX.sym("vy");  vz  = ca.SX.sym("vz")
    wx  = ca.SX.sym("wx");  wy  = ca.SX.sym("wy");  wz  = ca.SX.sym("wz")

    p_pos = ca.vertcat(px, py, pz)
    q     = ca.vertcat(qw, qx, qy, qz)
    v     = ca.vertcat(vx, vy, vz)
    w     = ca.vertcat(wx, wy, wz)

    # ── MPCC augmentation ─────────────────────────────────────────────────
    theta   = ca.SX.sym("theta")        # path progress  [m]
    v_theta = ca.SX.sym("v_theta")      # progress rate  [m/s]
    fp1     = ca.SX.sym("fp1");  fp2 = ca.SX.sym("fp2")
    fp3     = ca.SX.sym("fp3");  fp4 = ca.SX.sym("fp4")
    f_prev  = ca.vertcat(fp1, fp2, fp3, fp4)   # previous rotor thrusts [N]

    # Full augmented state  ℝ¹⁹
    x_aug = ca.vertcat(p_pos, q, v, w, theta, v_theta, f_prev)

    # ── Augmented controls  ℝ⁵ ───────────────────────────────────────────
    f1 = ca.SX.sym("f1");  f2 = ca.SX.sym("f2")
    f3 = ca.SX.sym("f3");  f4 = ca.SX.sym("f4")
    a_theta = ca.SX.sym("a_theta")
    u_aug = ca.vertcat(f1, f2, f3, f4, a_theta)

    # ── Runtime parameters  ℝ²⁴ ──────────────────────────────────────────
    # [0:12]  path polynomial coefficients
    # [12:15] Bishop normal n̂
    # [15:18] Bishop binormal b̂
    # [18:21] centreline position P_ref
    # [21]    tunnel half-width w_s
    # [22]    q_l  (lag weight — tunable)
    # [23]    q_c  (contour weight scalar — tunable)
    p_sym = ca.SX.sym("p", NP)

    # ── Physical constants ────────────────────────────────────────────────
    m   = MASS
    g   = GRAVITY
    l   = ARM_LENGTH
    c   = C_TAU
    J   = ca.diag(ca.vertcat(JX, JY, JZ))

    # ── Equation (2): torque allocation ──────────────────────────────────
    sqrt2_inv = 1.0 / ca.sqrt(2.0)
    fT  = f1 + f2 + f3 + f4
    tau = ca.vertcat(
         l * sqrt2_inv * ( f1 - f2 - f3 + f4),   # roll   τx
         l * sqrt2_inv * (-f1 + f2 + f3 - f4),   # pitch  τy  ← paper eq.(2)
         c             * ( f1 - f2 + f3 - f4),   # yaw    τz
    )

    # ── Equation (1): nominal dynamics f(x,u) ────────────────────────────
    R = quaternion_to_rotation_matrix(q)

    # p˙ = v
    p_dot = v

    # q˙ = q/2 ⊙ [0, ω]ᵀ  (Hamilton product, expanded analytically)
    q_dot = 0.5 * ca.vertcat(
        -qx*wx - qy*wy - qz*wz,
         qw*wx + qy*wz - qz*wy,
         qw*wy - qx*wz + qz*wx,
         qw*wz + qx*wy - qy*wx,
    )

    # v˙ = g_vec + R·[0,0,fT]ᵀ / m
    v_dot = ca.vertcat(0.0, 0.0, -g) + (1.0 / m) * (R @ ca.vertcat(0.0, 0.0, fT))

    # ω˙ = J⁻¹(τ − ω × Jω)
    Jw    = J @ w
    w_dot = ca.solve(J, tau - ca.cross(w, Jw))

    # ── Progress dynamics ─────────────────────────────────────────────────
    theta_dot   = v_theta          # dθ/dt = v_θ
    v_theta_dot = a_theta          # dv_θ/dt = a_θ  (control input)

    # f_prev dynamics: df_prev/dt = 0 (it is a carried state, updated
    # discretely via warm-start shift in solver_utils.inject_fprev)
    f_prev_dot = ca.vertcat(0.0, 0.0, 0.0, 0.0)

    # ── Augmented ODE  f̂(x_aug, u_aug) ───────────────────────────────────
    f_expl = ca.vertcat(
        p_dot,        # [0:3]
        q_dot,        # [3:7]
        v_dot,        # [7:10]
        w_dot,        # [10:13]
        theta_dot,    # [13]
        v_theta_dot,  # [14]
        f_prev_dot,   # [15:19]
    )

    xdot = ca.SX.sym("xdot", NX_AUG)

    # ── Assemble AcadosModel ──────────────────────────────────────────────
    model              = AcadosModel()
    model.name         = "quadrotor_mpcc"
    model.x            = x_aug
    model.u            = u_aug
    model.p            = p_sym
    model.xdot         = xdot
    model.f_expl_expr  = f_expl
    model.f_impl_expr  = xdot - f_expl

    # ── Cost expressions will be attached by _build_cost() ───────────────
    # Store symbolic references for use in cost/constraint builders
    model._theta    = theta       # type: ignore[attr-defined]
    model._v_theta  = v_theta     # type: ignore[attr-defined]
    model._w        = w           # type: ignore[attr-defined]
    model._p_pos    = p_pos       # type: ignore[attr-defined]
    model._f_rotor  = ca.vertcat(f1, f2, f3, f4)  # type: ignore[attr-defined]
    model._f_prev   = f_prev      # type: ignore[attr-defined]
    model._p_sym    = p_sym       # type: ignore[attr-defined]

    return model


# ─────────────────────────────────────────────────────────────────────────────
# 2. Cost  (equation 6)
# ─────────────────────────────────────────────────────────────────────────────

def _build_cost(model: AcadosModel, ocp: AcadosOcp) -> None:
    """
    Attach EXTERNAL cost expressions to model and configure ocp.cost.

    Path cost (stages 0..N-1):
        J = ‖e_l‖²_Ql + ‖e_c‖²_Qc + ‖ω‖²_Qω
          + Rvθ·v_θ² + ‖Δf‖²_RΔf − μ·v_θ

    Terminal cost (stage N):
        J_e = QL_E·‖e_l‖² + QC_E·‖e_c‖²
    """

    # Recover symbolic variables from model (set by _build_augmented_model)
    theta   = model._theta     # type: ignore[attr-defined]
    v_theta = model._v_theta   # type: ignore[attr-defined]
    w_body  = model._w         # type: ignore[attr-defined]
    p_pos   = model._p_pos     # type: ignore[attr-defined]
    f_rotor = model._f_rotor   # type: ignore[attr-defined]
    f_prev  = model._f_prev    # type: ignore[attr-defined]
    p_sym   = model._p_sym     # type: ignore[attr-defined]

    # ── Extract path geometry from runtime parameters ─────────────────────
    # Path polynomial coefficients  [a0x, a1x, a2x, a3x,  a0y..., a0z...]
    coeffs = p_sym[P_IDX_COEFFS]   # shape (12,)

    # Bishop frame vectors
    n_hat = p_sym[P_IDX_NORMAL]    # unit normal    shape (3,)
    b_hat = p_sym[P_IDX_BINORMAL]  # unit binormal  shape (3,)
    P_ref = p_sym[P_IDX_PREF]      # centreline position P(θ)
    w_s   = p_sym[P_IDX_WIDTH]     # tunnel half-width

    # Runtime-tunable cost weights (for TuRBO)
    q_l_param = p_sym[P_IDX_QL]    # scalar lag weight
    q_c_param = p_sym[P_IDX_QC]    # scalar contour weight (isotropic)

    # ── Reference path evaluation at current θ ────────────────────────────
    # Cubic polynomial: P_x(u) = a0x + a1x·u + a2x·u² + a3x·u³
    # where u = θ - θ_segment_start (absorbed into coefficients at runtime)
    P_poly = ca.vertcat(
        coeffs[0] + coeffs[1]*theta + coeffs[2]*theta**2 + coeffs[3]*theta**3,
        coeffs[4] + coeffs[5]*theta + coeffs[6]*theta**2 + coeffs[7]*theta**3,
        coeffs[8] + coeffs[9]*theta + coeffs[10]*theta**2 + coeffs[11]*theta**3,
    )

    # Tangent vector dP/dθ from polynomial derivative
    T_vec = ca.vertcat(
        coeffs[1] + 2*coeffs[2]*theta + 3*coeffs[3]*theta**2,
        coeffs[5] + 2*coeffs[6]*theta + 3*coeffs[7]*theta**2,
        coeffs[9] + 2*coeffs[10]*theta + 3*coeffs[11]*theta**2,
    )
    T_hat = T_vec / (ca.norm_2(T_vec) + 1e-8)   # unit tangent  t̂

    # ── Error decomposition (equation 5) ─────────────────────────────────
    # Use P_poly (evaluated at symbolic θ) so the error has a gradient w.r.t.
    # theta — essential for MPCC to correctly penalise lag as θ changes.
    e_vec = p_pos - P_poly                         # 3D world-frame error

    # Lag error: e_l = t̂ · e   (signed scalar along path)
    e_l = ca.dot(T_hat, e_vec)

    # Contour error: e_c = e − e_l·t̂  (3D vector perpendicular to path)
    e_c = e_vec - e_l * T_hat

    # ── Cost terms ────────────────────────────────────────────────────────
    # 1. Lag error:        ‖e_l‖²_Ql
    cost_lag     = q_l_param * e_l**2

    # 2. Contour error:    ‖e_c‖²_Qc  (isotropic — q_c_param scales I)
    cost_contour = q_c_param * ca.dot(e_c, e_c)

    # 3. Body rate penalty: ‖ω‖²_Qω  (fixed weight — not tuned by TuRBO)
    cost_omega   = ca.mtimes(w_body.T, ca.mtimes(QW, w_body))

    # 4. Progress rate regularisation: ‖v_θ‖²_Rvθ
    cost_vtheta  = R_VTHETA * v_theta**2

    # 5. Thrust increment penalty: ‖Δf‖²_RΔf
    delta_f      = f_rotor - f_prev
    cost_delta_f = ca.mtimes(delta_f.T, ca.mtimes(R_DELTAF, delta_f))

    # 6. Progress reward: −μ·v_θ  (negative → maximise progress)
    cost_progress = -MU * v_theta

    # ── Path cost (stages 0..N-1) ─────────────────────────────────────────
    cost_path = (
        cost_lag
        + cost_contour
        + cost_omega
        + cost_vtheta
        + cost_delta_f
        + cost_progress
    )

    # ── Terminal cost (stage N) ───────────────────────────────────────────
    # No progress reward at terminal stage — allow deceleration planning.
    cost_terminal = (
        (QL_E_SCALE * q_l_param) * e_l**2
        + (QC_E_SCALE * q_c_param) * ca.dot(e_c, e_c)
    )

    # ── Attach to model ───────────────────────────────────────────────────
    model.cost_expr_ext_cost   = cost_path
    model.cost_expr_ext_cost_e = cost_terminal

    # ── Configure OCP cost type ───────────────────────────────────────────
    ocp.cost.cost_type   = 'EXTERNAL'
    ocp.cost.cost_type_e = 'EXTERNAL'

    # Store symbolic references for test access
    model._e_l  = e_l   # type: ignore[attr-defined]
    model._e_c  = e_c   # type: ignore[attr-defined]


# ─────────────────────────────────────────────────────────────────────────────
# 3. Constraints  (equation 6 bounds)
# ─────────────────────────────────────────────────────────────────────────────

def _build_constraints(model: AcadosModel, ocp: AcadosOcp) -> None:
    """
    Attach all constraints from equation (6) to the OCP.

    Box constraints (cheap):
        ω box:    ω_min ≤ ω_k ≤ ω_max
        θ box:    0     ≤ θ_k ≤ θ_max
        v_θ box:  0     ≤ v_θk ≤ v_θmax
        f box:    f_min ≤ f_k  ≤ f_max
        a_θ box:  aθmin ≤ a_θk ≤ aθmax

    Nonlinear constraints (soft):
        Δf bounds:     Δf_min ≤ f_k − f_prev_k ≤ Δf_max
        Tunnel walls:  c1..c4 ≥ 0  (four halfspace distances)
    """

    # ── State box constraints ─────────────────────────────────────────────
    # Indices into x_aug [19-vector]:
    #   ω:     [10, 11, 12]
    #   θ:     [13]
    #   v_θ:   [14]
    #   f_prev: [15,16,17,18]  — unconstrained (carried state, not bounded)
    ocp.constraints.idxbx = np.array([10, 11, 12,     # ω
                                       13,              # θ
                                       14])             # v_θ

    ocp.constraints.lbx = np.array([
        -OMEGA_MAX, -OMEGA_MAX, -OMEGA_MAX,
         0.0,                              # θ ≥ 0
         VTHETA_MIN,                       # v_θ ≥ 0 (forward only)
    ])
    ocp.constraints.ubx = np.array([
        OMEGA_MAX,  OMEGA_MAX,  OMEGA_MAX,
        THETA_MAX,
        VTHETA_MAX,
    ])

    # Terminal stage: same state bounds (no v_θ lower bound relaxation)
    ocp.constraints.idxbx_e = ocp.constraints.idxbx.copy()
    ocp.constraints.lbx_e   = ocp.constraints.lbx.copy()
    ocp.constraints.ubx_e   = ocp.constraints.ubx.copy()

    # ── Control box constraints ───────────────────────────────────────────
    # u_aug = [f1, f2, f3, f4, a_θ]
    ocp.constraints.idxbu = np.array([0, 1, 2, 3, 4])
    ocp.constraints.lbu   = np.array([F_MIN, F_MIN, F_MIN, F_MIN, A_THETA_MIN])
    ocp.constraints.ubu   = np.array([F_MAX, F_MAX, F_MAX, F_MAX, A_THETA_MAX])

    # ── Nonlinear path constraints  h(x, u) ──────────────────────────────
    # Combines thrust increment bounds AND tunnel halfspace constraints.
    # All are soft-constrained to prevent infeasible QPs mid-flight.

    f_rotor = model._f_rotor   # type: ignore[attr-defined]
    f_prev  = model._f_prev    # type: ignore[attr-defined]
    p_pos   = model._p_pos     # type: ignore[attr-defined]
    p_sym   = model._p_sym     # type: ignore[attr-defined]

    theta   = model._theta     # type: ignore[attr-defined]

    coeffs = p_sym[P_IDX_COEFFS]
    n_hat  = p_sym[P_IDX_NORMAL]
    b_hat  = p_sym[P_IDX_BINORMAL]
    w_s    = p_sym[P_IDX_WIDTH]

    # Path centreline at current θ (same polynomial as in cost)
    P_poly = ca.vertcat(
        coeffs[0] + coeffs[1]*theta + coeffs[2]*theta**2 + coeffs[3]*theta**3,
        coeffs[4] + coeffs[5]*theta + coeffs[6]*theta**2 + coeffs[7]*theta**3,
        coeffs[8] + coeffs[9]*theta + coeffs[10]*theta**2 + coeffs[11]*theta**3,
    )

    # Δf = f_k − f_prev  [shape (4,)]
    delta_f = f_rotor - f_prev

    # Tunnel halfspace distances  (all ≥ 0 ↔ inside tunnel)
    e_pos   = p_pos - P_poly
    dn      = ca.dot(e_pos, n_hat)     # signed distance in normal direction
    db      = ca.dot(e_pos, b_hat)     # signed distance in binormal direction

    c1 = w_s - dn   # right wall
    c2 = w_s + dn   # left  wall
    c3 = w_s - db   # top   wall
    c4 = w_s + db   # bottom wall

    # Stack all nonlinear constraints: [Δf(4), tunnel(4)] → shape (8,)
    h_expr = ca.vertcat(delta_f, c1, c2, c3, c4)
    model.con_h_expr   = h_expr
    model.con_h_expr_e = ca.vertcat(c1, c2, c3, c4)   # terminal: Δf not needed

    # Bounds on h:  lh ≤ h ≤ uh
    ocp.constraints.lh = np.array([
        -DELTA_F_MAX, -DELTA_F_MAX, -DELTA_F_MAX, -DELTA_F_MAX,  # Δf lower
         0.0, 0.0, 0.0, 0.0,                                      # tunnel ≥ 0
    ])
    ocp.constraints.uh = np.array([
        DELTA_F_MAX, DELTA_F_MAX, DELTA_F_MAX, DELTA_F_MAX,       # Δf upper
        1e9, 1e9, 1e9, 1e9,                                        # tunnel unbounded above
    ])

    # Terminal constraints: only tunnel
    ocp.constraints.lh_e = np.zeros(4)
    ocp.constraints.uh_e = np.full(4, 1e9)

    # ── Soft constraints on all nonlinear constraints ─────────────────────
    # idxsh selects which h entries to soften (all 8)
    n_h   = 8   # total nonlinear constraints per stage
    n_h_e = 4   # terminal (tunnel only)

    ocp.constraints.idxsh   = np.arange(n_h)
    ocp.constraints.idxsh_e = np.arange(n_h_e)

    # Slack penalty structure: L1 + L2 combined penalty
    ocp.cost.zl   = TUNNEL_ZL  * np.ones(n_h)
    ocp.cost.zu   = TUNNEL_ZU  * np.ones(n_h)
    ocp.cost.Zl   = TUNNEL_ZL2 * np.ones(n_h)
    ocp.cost.Zu   = TUNNEL_ZU2 * np.ones(n_h)

    ocp.cost.zl_e  = TUNNEL_ZL  * np.ones(n_h_e)
    ocp.cost.zu_e  = TUNNEL_ZU  * np.ones(n_h_e)
    ocp.cost.Zl_e  = TUNNEL_ZL2 * np.ones(n_h_e)
    ocp.cost.Zu_e  = TUNNEL_ZU2 * np.ones(n_h_e)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Initial state constraint
# ─────────────────────────────────────────────────────────────────────────────

def _build_initial_state(ocp: AcadosOcp) -> None:
    """
    Set x0 to a nominal hover state.
    This is overwritten at every MPC step via solver.set(0,'lbx',x_measured).
    """
    x0 = np.zeros(NX_AUG)
    x0[IDX_QW]    = 1.0          # identity quaternion
    x0[IDX_FPREV] = T_HOVER      # previous thrusts = hover value
    ocp.constraints.x0 = x0


# ─────────────────────────────────────────────────────────────────────────────
# 5. Solver options
# ─────────────────────────────────────────────────────────────────────────────

def _build_solver_options(ocp: AcadosOcp) -> None:
    opts = ocp.solver_options

    opts.N_horizon              = N_HORIZON
    opts.tf                     = TF
    opts.nlp_solver_type        = NLP_SOLVER_TYPE
    opts.integrator_type        = INTEGRATOR_TYPE
    opts.sim_method_num_stages  = NUM_STAGES
    opts.sim_method_num_steps   = NUM_STEPS
    opts.qp_solver              = QP_SOLVER
    opts.qp_solver_iter_max     = QP_ITER_MAX
    opts.qp_solver_warm_start   = QP_WARM_START
    opts.hessian_approx         = HESSIAN_APPROX
    opts.levenberg_marquardt    = LEVENBERG_MARQUARDT
    opts.print_level            = PRINT_LEVEL


# ─────────────────────────────────────────────────────────────────────────────
# 6. Default parameter vector  (all zeros except weights)
# ─────────────────────────────────────────────────────────────────────────────

def make_default_parameter_vector(
    q_l: float = QL,
    q_c: float = float(np.mean(np.diag(QC))),
    mu:  float = MU,
) -> np.ndarray:
    """
    Build a default parameter vector p ∈ ℝ²⁴ for a straight path
    pointing in the +x direction at the origin.

    Used for solver initialisation and testing.
    """
    p = np.zeros(NP)

    # Straight-line polynomial in +x direction (coefficients for u=0):
    # P_x(u) = 0 + 1·u + 0 + 0   → moves in x
    # P_y(u) = 0                   → stays at y=0
    # P_z(u) = 1.0                 → stays at z=1.0
    p[P_IDX_COEFFS] = np.array([
        0.0, 1.0, 0.0, 0.0,   # x: a0=0, a1=1 (unit speed in x)
        0.0, 0.0, 0.0, 0.0,   # y: stationary
        1.0, 0.0, 0.0, 0.0,   # z: a0=1 (height 1m)
    ])

    # Bishop frame for +x direction: n̂=+y, b̂=+z (standard right-hand)
    p[P_IDX_NORMAL]   = np.array([0.0, 1.0, 0.0])   # n̂
    p[P_IDX_BINORMAL] = np.array([0.0, 0.0, 1.0])   # b̂

    # Centreline position at θ=0
    p[P_IDX_PREF]   = np.array([0.0, 0.0, 1.0])

    # Tunnel half-width
    p[P_IDX_WIDTH]  = 1.5

    # Cost weights (tunable by TuRBO)
    p[P_IDX_QL]     = q_l
    p[P_IDX_QC]     = q_c

    return p


# ─────────────────────────────────────────────────────────────────────────────
# 7. Public entry point
# ─────────────────────────────────────────────────────────────────────────────

def build_mpcc_ocp(
    build_dir: str = "c_generated_code_mpcc",
) -> AcadosOcp:
    """
    Assemble and return the complete MPCC AcadosOcp.

    Does NOT compile or link — call AcadosOcpSolver(ocp) for that.

    Parameters
    ----------
    build_dir : str
        Directory for acados C code generation.
        Add to .gitignore — it is auto-generated and platform-specific.

    Returns
    -------
    ocp : AcadosOcp
        Fully configured OCP ready to pass to AcadosOcpSolver().
    """
    ocp = AcadosOcp()

    # Set code generation directory
    ocp.code_export_directory = build_dir

    # 1. Model
    model = _build_augmented_model()
    ocp.model = model

    # 2. Cost
    _build_cost(model, ocp)

    # Set default parameter values (required by acados before make_consistent)
    ocp.parameter_values = make_default_parameter_vector()

    # 3. Constraints
    _build_constraints(model, ocp)

    # 4. Initial state
    _build_initial_state(ocp)

    # 5. Solver options
    _build_solver_options(ocp)

    return ocp