"""
config/ocp_params.py
====================
Central configuration for the MPCC OCP.

Every numerical constant that goes into the OCP lives here.
Change values here — never scatter magic numbers across ocp/ files.

Augmented state layout  x_aug ∈ ℝ¹⁹
───────────────────────────────────────
 0:3   p       position         [m]
 3:7   q       quaternion       [—]
 7:10  v       linear velocity  [m/s]
10:13  ω       body rates       [rad/s]
13     θ       path progress    [m]
14     v_θ     progress rate    [m/s]
15:19  f_prev  previous thrusts [N]   (for Δf cost term)

Augmented control layout  u_aug ∈ ℝ⁵
───────────────────────────────────────
 0:4   f       rotor thrusts    [N]
 4     a_θ     progress accel   [m/s²]
"""

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Drone physical parameters  (must match quadrotor_model.py)
# ─────────────────────────────────────────────────────────────────────────────
MASS        = 0.5       # kg
GRAVITY     = 9.81      # m/s²
ARM_LENGTH  = 0.17      # m
C_TAU       = 0.0133    # Nm/N
JX          = 2.3e-3    # kg·m²
JY          = 2.3e-3    # kg·m²
JZ          = 4.0e-3    # kg·m²

# ─────────────────────────────────────────────────────────────────────────────
# Augmented state dimensions
# ─────────────────────────────────────────────────────────────────────────────
NX_DRONE    = 13    # base quadrotor state
NX_AUG      = 19   # + θ(1) + v_θ(1) + f_prev(4)
NU_AUG      = 5    # [f1,f2,f3,f4, a_θ]

# Augmented state index constants
IDX_P       = slice(0,  3)
IDX_Q       = slice(3,  7)
IDX_V       = slice(7,  10)
IDX_W       = slice(10, 13)
IDX_THETA   = 13
IDX_VTHETA  = 14
IDX_FPREV   = slice(15, 19)

# Control indices
IDX_F       = slice(0, 4)   # rotor thrusts in u_aug
IDX_ATHETA  = 4              # progress acceleration in u_aug

# Scalar index aliases (for single-element access)
IDX_QW      = 3              # quaternion w — same position in augmented state

# ─────────────────────────────────────────────────────────────────────────────
# Horizon and timing
# ─────────────────────────────────────────────────────────────────────────────
N_HORIZON   = 40        # number of shooting intervals
TF          = 2.0       # prediction horizon [s]  → dt = TF/N = 50 ms

# ─────────────────────────────────────────────────────────────────────────────
# Default MPCC cost weights  (equation 6)
# These are starting values — TuRBO will tune them.
# ─────────────────────────────────────────────────────────────────────────────

# Lag error weight  ‖e_l‖²_Ql  — penalise being behind/ahead on path
QL          = 50.0

# Contour error weights  ‖e_c‖²_Qc  — penalise lateral deviation (3×3 diag)
QC          = np.diag([100.0, 100.0, 100.0])

# Body rate regularisation  ‖ω‖²_Qω  — suppress aggressive spinning
QW          = np.diag([0.5, 0.5, 0.5])

# Progress rate regularisation  ‖v_θ‖²_Rvθ  — smooth progress profile
R_VTHETA    = 0.1

# Thrust increment penalty  ‖Δf‖²_RΔf  — actuator smoothness
R_DELTAF    = np.diag([0.01, 0.01, 0.01, 0.01])

# Progress reward  −μ·v_θ  — drives forward motion
MU          = 10.0

# Terminal cost scale factors (applied to path errors at stage N)
QL_E_SCALE  = 5.0    # QL_e = QL_E_SCALE * QL
QC_E_SCALE  = 5.0    # QC_e = QC_E_SCALE * QC

# Levenberg-Marquardt regularisation (improves NMPC conditioning)
LEVENBERG_MARQUARDT = 1e-2

# ─────────────────────────────────────────────────────────────────────────────
# State box constraints  (equation 6 bounds)
# ─────────────────────────────────────────────────────────────────────────────

# Body rates  ω ≤ ω_k ≤ ω̄  [rad/s]
OMEGA_MAX   = 6.0       # ~344 deg/s — aggressive but stable

# Path progress bounds
THETA_MAX   = 500.0     # [m] — longer than any expected lap
VTHETA_MAX  = 12.0      # [m/s] — max progress speed
VTHETA_MIN  = 0.05      # small positive floor keeps HPIPM strictly interior

# ─────────────────────────────────────────────────────────────────────────────
# Control box constraints  (equation 6 bounds)
# ─────────────────────────────────────────────────────────────────────────────

T_HOVER     = MASS * GRAVITY / 4.0   # ~1.226 N — nominal per-rotor thrust

# Rotor thrust  f ≤ f_k ≤ f̄  [N]
F_MIN       = 0.0       # rotors cannot push (no reverse thrust)
F_MAX       = 5.0       # max rotor thrust

# Progress acceleration  [m/s²]
A_THETA_MIN = -5.0
A_THETA_MAX =  5.0

# Thrust increment  Δf ≤ Δf_k ≤ Δf̄  [N] — slew rate limit
DELTA_F_MAX = 2.0       # max thrust change per timestep

# ─────────────────────────────────────────────────────────────────────────────
# Soft constraint penalty weights  (tunnel halfspace constraints)
# ─────────────────────────────────────────────────────────────────────────────
TUNNEL_ZL   = 1000.0    # L1 penalty on tunnel slack
TUNNEL_ZU   = 1000.0
TUNNEL_ZL2  =  500.0    # L2 penalty on tunnel slack
TUNNEL_ZU2  =  500.0

# ─────────────────────────────────────────────────────────────────────────────
# Parameter vector layout  (model.p — set per shooting node at runtime)
#
# p = [path_coeffs(12), frame_n(3), frame_b(3), p_ref(3), w_s(1),
#      q_l(1), q_c(1), mu(1)]
#
# Total: 24 parameters per node
# ─────────────────────────────────────────────────────────────────────────────
NP              = 24
P_IDX_COEFFS    = slice(0,  12)   # cubic path polynomial coefficients
P_IDX_NORMAL    = slice(12, 15)   # Bishop normal  n̂
P_IDX_BINORMAL  = slice(15, 18)   # Bishop binormal b̂
P_IDX_PREF      = slice(18, 21)   # centreline position P(θ)
P_IDX_WIDTH     = 21              # tunnel half-width w(s)
P_IDX_QL        = 22              # lag weight (tunable)
P_IDX_QC        = 23              # contour weight (tunable, scalar)
P_IDX_MU        = None            # mu fused into QC slot for now

# ─────────────────────────────────────────────────────────────────────────────
# Solver options
# ─────────────────────────────────────────────────────────────────────────────
INTEGRATOR_TYPE     = 'ERK'
NUM_STAGES          = 4          # RK4
NUM_STEPS           = 1
QP_SOLVER           = 'PARTIAL_CONDENSING_HPIPM'
QP_ITER_MAX         = 100
QP_WARM_START       = 1  # primal warm-start
NLP_SOLVER_TYPE     = 'SQP_RTI'
HESSIAN_APPROX      = 'EXACT'   # required for EXTERNAL cost
PRINT_LEVEL         = 0