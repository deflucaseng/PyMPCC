"""
ocp/solver_utils.py
===================
Runtime utilities for the MPCC AcadosOcpSolver.

These functions handle the mechanics that happen AROUND each solve call:
    - Resetting the solver to a fresh initial guess (start of episode)
    - Shifting the warm-start solution forward by one timestep
    - Injecting the measured state as an equality constraint
    - Building the per-node parameter vector from path geometry
    - Injecting the previous thrust (f_prev) into the carried state
    - Extracting solve diagnostics

None of these functions call solver.solve() — that is the controller's job.

Design principle: every function takes the solver as its first argument
and is stateless (no class, no global state). This makes unit testing
straightforward and the runtime loop easy to read.
"""

from __future__ import annotations

import numpy as np
try:
    from acados_template import AcadosOcpSolver
except ImportError:
    AcadosOcpSolver = None  # type: ignore

from config.ocp_params import (
    NX_AUG, NU_AUG, NP, N_HORIZON,
    IDX_P, IDX_Q, IDX_THETA, IDX_VTHETA, IDX_FPREV, IDX_F,
    IDX_QW,
    P_IDX_COEFFS, P_IDX_NORMAL, P_IDX_BINORMAL,
    P_IDX_PREF, P_IDX_WIDTH, P_IDX_QL, P_IDX_QC,
    T_HOVER, TF, QL, QC, MU,
)


# ─────────────────────────────────────────────────────────────────────────────
# Index helpers (scalar idx from slice)
# ─────────────────────────────────────────────────────────────────────────────

_IDX_QW_AUG = IDX_QW   # same position in augmented state (3–7 untouched)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Reset
# ─────────────────────────────────────────────────────────────────────────────

def reset_solver(
    solver:       AcadosOcpSolver,
    x0:           np.ndarray,
    p_default:    np.ndarray | None = None,
    v_theta_init: float = 0.5,
    path=None,
) -> None:
    """
    Reset the solver warm-start to a sensible initial guess.

    Called at the start of every episode (not every step).

    When ``path`` is provided a path-consistent warm-start is used:
    theta is spread as  θ_k = θ_0 + k·dt·v_theta_init  and the drone
    position is placed on the path centreline at θ_k.  This gives near-zero
    shooting gaps in θ AND near-zero lag errors, so the first SQP_RTI step
    does not drive v_θ to the lower bound.

    Without a path, all nodes are set to x0 with no theta spread (safe
    fallback, but the first solve may drive v_θ toward VTHETA_MIN).

    Parameters
    ----------
    solver        : AcadosOcpSolver instance
    x0            : augmented initial state x_aug ∈ ℝ¹⁹
    p_default     : parameter vector to set at all nodes (ℝ²⁴).
                    If None, solver parameters are left unchanged.
    v_theta_init  : initial guess for progress rate [m/s].
    path          : SplinePath instance (optional).  When given, enables
                    the path-consistent warm-start.
    """
    assert x0.shape == (NX_AUG,), \
        f"x0 must have shape ({NX_AUG},), got {x0.shape}"

    dt = TF / N_HORIZON

    # Hover thrust per rotor
    u_init = np.zeros(NU_AUG)
    u_init[IDX_F] = T_HOVER             # [T1,T2,T3,T4] at hover

    # Reset internal QP solver state (dual variables, slacks) so stale HPIPM
    # memory from previous episodes does not corrupt the new warm-start.
    solver.reset(reset_qp_solver_mem=1)

    N = N_HORIZON
    theta_0 = float(x0[IDX_THETA])

    # When using path-consistent init, use x0's own v_theta so that node 0
    # (pinned by inject_state) and all other nodes share the same velocity.
    # This gives zero shooting gaps throughout the horizon.
    v_spread = float(x0[IDX_VTHETA]) if path is not None else v_theta_init

    for k in range(N + 1):
        x_k = x0.copy()
        x_k[IDX_VTHETA] = v_spread
        x_k[IDX_FPREV]  = T_HOVER

        if path is not None:
            # Path-consistent warm-start: spread theta and place drone on path.
            # v_spread = x0[IDX_VTHETA] so that node 0 (pinned at x0) is fully
            # consistent: shooting gap = theta_0 + dt*v_spread - theta_1 = 0.
            theta_k = theta_0 + k * dt * v_spread
            theta_k = float(np.clip(theta_k, 0.0, path.total_length))
            x_k[IDX_THETA] = theta_k
            frame = path.frame(theta_k)
            x_k[IDX_P] = frame.position     # drone on centreline

        solver.set(k, 'x', x_k)

        if p_default is not None:
            solver.set(k, 'p', p_default)

    for k in range(N):
        solver.set(k, 'u', u_init)

    # Initial state equality constraint
    inject_state(solver, x0)


def inject_state(solver: AcadosOcpSolver, x_measured: np.ndarray) -> None:
    """
    Inject the current state measurement as an equality constraint at stage 0.

    This is called at EVERY MPC step (not just reset).
    acados enforces x_0 = x_measured by setting lbx_0 = ubx_0 = x_measured.

    Parameters
    ----------
    x_measured : augmented state x_aug ∈ ℝ¹⁹ from the plant or estimator
    """
    assert x_measured.shape == (NX_AUG,), \
        f"x_measured must have shape ({NX_AUG},), got {x_measured.shape}"

    # Normalise quaternion before injecting (prevents numerical drift)
    x_in = x_measured.copy()
    q    = x_in[IDX_Q]
    qnorm = np.linalg.norm(q)
    if qnorm > 1e-9:
        x_in[IDX_Q] = q / qnorm

    solver.set(0, 'x', x_in)
    solver.constraints_set(0, 'lbx', x_in)
    solver.constraints_set(0, 'ubx', x_in)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Warm-start shift
# ─────────────────────────────────────────────────────────────────────────────

def shift_solution(solver: AcadosOcpSolver) -> None:
    """
    Shift the warm-start solution forward by one timestep.

    Called AFTER extracting u_opt and BEFORE the next solve.
    This is what makes SQP_RTI converge quickly: the initial guess
    for solve k+1 is already close to the true optimum because it
    comes from solve k (shifted by one step).

    Strategy:
        x_k    ← x_{k+1}   for k = 0..N-1
        u_k    ← u_{k+1}   for k = 0..N-2
        u_{N-1} ← u_{N-1}  (duplicate last control)
        x_N    ← x_N       (hold terminal state)

    f_prev is updated separately via inject_fprev().
    """
    N = N_HORIZON

    for k in range(N - 1):
        solver.set(k, 'x', solver.get(k + 1, 'x'))
        solver.set(k, 'u', solver.get(k + 1, 'u'))

    # Duplicate last control and state at the horizon end
    solver.set(N - 1, 'u', solver.get(N - 1, 'u'))
    solver.set(N,     'x', solver.get(N,     'x'))


def inject_fprev(
    solver:   AcadosOcpSolver,
    f_applied: np.ndarray,
) -> None:
    """
    Update the f_prev carried state at all nodes with the thrust just applied.

    f_prev at node k represents the rotor thrusts applied at timestep k-1.
    After applying u_opt[0:4] to the plant, those thrusts become f_prev
    for the next solve's stage 0 (and are carried forward in the warm-start).

    Parameters
    ----------
    f_applied : np.ndarray, shape (4,)
        Rotor thrusts that were just sent to the plant [N].
    """
    assert f_applied.shape == (4,), \
        f"f_applied must have shape (4,), got {f_applied.shape}"

    N = N_HORIZON

    # Stage 0: f_prev = f_applied (the thrust we just executed)
    x0 = solver.get(0, 'x').copy()
    x0[IDX_FPREV] = f_applied
    solver.set(0, 'x', x0)

    # Stages 1..N: propagate the warm-started f_prev from the shifted solution
    # (shift_solution already moved x_{k+1} → x_k, so f_prev is carried)
    # We only need to correct stage 0 explicitly.


# ─────────────────────────────────────────────────────────────────────────────
# 3. Parameter vector construction
# ─────────────────────────────────────────────────────────────────────────────

def build_node_params(
    path,
    theta:   float,
    q_l:     float = QL,
    q_c:     float = float(np.mean(np.diag(QC))),
    mu:      float = MU,
) -> np.ndarray:
    """
    Build the parameter vector p ∈ ℝ²⁴ for a single shooting node.

    Queries the SplinePath at the node's predicted arc-length θ and packs
    all path geometry + cost weights into the acados parameter vector.

    Parameters
    ----------
    path  : SplinePath instance
    theta : predicted arc-length at this node [m]
    q_l   : lag weight (default from config, overridden by TuRBO)
    q_c   : contour weight scalar (default from config)
    mu    : progress reward weight

    Returns
    -------
    p : np.ndarray, shape (24,)
    """
    theta = float(np.clip(theta, 0.0, path.total_length))

    p = np.zeros(NP)

    # Path polynomial coefficients  [a0x..a3x, a0y..a3y, a0z..a3z]
    coeffs = path.get_local_coefficients(theta)         # shape (12,)
    s_left = path.segment_start(theta)

    # Shift coefficients so local variable u = θ - s_left is absorbed:
    # The acados cost uses θ directly (not u), so we must re-express the
    # polynomial in terms of global θ rather than local u.
    # P_x(θ) = a0 + a1*(θ-s) + a2*(θ-s)² + a3*(θ-s)³
    # Expand and collect by powers of θ to get global coefficients.
    u0 = -s_left    # constant offset
    cx, cy, cz = coeffs[0:4], coeffs[4:8], coeffs[8:12]

    def _globalise(a):
        """Convert local polynomial a(u) = a(θ + u0) to global polynomial in θ."""
        # a0 + a1*(θ+u0) + a2*(θ+u0)² + a3*(θ+u0)³  →  b0 + b1*θ + b2*θ² + b3*θ³
        b0 = a[0] + a[1]*u0 + a[2]*u0**2 + a[3]*u0**3
        b1 = a[1] + 2*a[2]*u0 + 3*a[3]*u0**2
        b2 = a[2] + 3*a[3]*u0
        b3 = a[3]
        return np.array([b0, b1, b2, b3])

    global_cx = _globalise(cx)
    global_cy = _globalise(cy)
    global_cz = _globalise(cz)

    p[P_IDX_COEFFS] = np.concatenate([global_cx, global_cy, global_cz])

    # Bishop frame at θ
    frame = path.frame(theta)
    p[P_IDX_NORMAL]   = frame.normal
    p[P_IDX_BINORMAL] = frame.binormal
    p[P_IDX_PREF]     = frame.position

    # Tunnel half-width
    p[P_IDX_WIDTH] = path.tunnel_width(theta)

    # Cost weights (tunable by TuRBO)
    p[P_IDX_QL] = q_l
    p[P_IDX_QC] = q_c

    return p


def update_all_node_params(
    solver: AcadosOcpSolver,
    path,
    weights: dict | None = None,
) -> None:
    """
    Update path parameters at every shooting node from current θ predictions.

    Called at every MPC step before solver.solve().
    Each node has a different predicted θ, so each gets different path
    coefficients, frame vectors, and tunnel width.

    Parameters
    ----------
    solver  : AcadosOcpSolver
    path    : SplinePath instance
    weights : dict with optional keys 'q_l', 'q_c', 'mu'
              If None, defaults from config/ocp_params.py are used.
    """
    w = weights or {}
    q_l = w.get('q_l', QL)
    q_c = w.get('q_c', float(np.mean(np.diag(QC))))
    mu  = w.get('mu',  MU)

    N = N_HORIZON

    for k in range(N + 1):
        x_k   = solver.get(k, 'x')
        theta_k = float(x_k[IDX_THETA])
        p_k   = build_node_params(path, theta_k, q_l=q_l, q_c=q_c, mu=mu)
        solver.set(k, 'p', p_k)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Diagnostics
# ─────────────────────────────────────────────────────────────────────────────

def get_solve_stats(solver: AcadosOcpSolver) -> dict:
    """
    Return a dict of solver statistics for logging and monitoring.

    Keys:
        time_tot    : total solve time [s]
        time_qp     : QP solve time [s]
        time_lin    : linearisation time [s]
        sqp_iter    : number of SQP iterations completed
        qp_iter     : number of QP iterations in last SQP step
        cost        : current NLP objective value
        res_stat    : stationarity residual
        res_eq      : equality constraint residual
        res_ineq    : inequality constraint residual
        res_comp    : complementarity residual
    """
    stats = {}
    for key in ['time_tot', 'time_qp', 'time_lin',
                'sqp_iter', 'qp_iter',
                'cost', 'res_stat', 'res_eq', 'res_ineq', 'res_comp']:
        try:
            stats[key] = solver.get_stats(key)
        except Exception:
            stats[key] = None
    return stats


def check_solve_status(status: int, verbose: bool = False) -> bool:
    """
    Interpret the acados solver status code.

    Returns True if the solve is usable (status 0 or 2).
    Status 2 (MAXITER) is expected and normal for SQP_RTI.

    Parameters
    ----------
    status  : return value of solver.solve()
    verbose : if True, print a message for non-zero status
    """
    STATUS_MESSAGES = {
        0: "SUCCESS",
        1: "FAILURE",
        2: "MAXITER (expected for SQP_RTI)",
        3: "MINSTEP",
        4: "QP_FAILURE (try switching to FULL_CONDENSING_QPOASES)",
        5: "INFEASIBLE (tighten soft constraint penalties)",
    }
    msg = STATUS_MESSAGES.get(status, f"UNKNOWN ({status})")
    if verbose and status not in (0, 2):
        print(f"[solver_utils] Solver status: {msg}")
    return status in (0, 2)


def get_predicted_trajectory(solver: AcadosOcpSolver) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract the full predicted state and control trajectories from the solver.

    Returns
    -------
    X : np.ndarray, shape (N+1, NX_AUG)  — predicted states
    U : np.ndarray, shape (N,   NU_AUG)  — predicted controls
    """
    N = N_HORIZON
    X = np.array([solver.get(k, 'x') for k in range(N + 1)])
    U = np.array([solver.get(k, 'u') for k in range(N)])
    return X, U


def get_theta_progress(solver: AcadosOcpSolver) -> np.ndarray:
    """
    Extract θ (path progress) at every shooting node.
    Returns shape (N+1,).
    """
    N = N_HORIZON
    return np.array([float(solver.get(k, 'x')[IDX_THETA]) for k in range(N + 1)])