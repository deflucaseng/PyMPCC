"""
ocp/param_utils.py
==================
Pure-numpy parameter vector utilities — no acados, no casadi dependency.
Safe to import in any test environment.
"""
import numpy as np
from config.ocp_params import (
    NP, QL, QC, MU,
    P_IDX_COEFFS, P_IDX_NORMAL, P_IDX_BINORMAL,
    P_IDX_PREF, P_IDX_WIDTH, P_IDX_QL, P_IDX_QC,
)

def make_default_parameter_vector(
    q_l: float = QL,
    q_c: float = float(np.mean(np.diag(QC))),
    mu:  float = MU,
) -> np.ndarray:
    """
    Build a default parameter vector p ∈ ℝ²⁴ for a straight path
    pointing in the +x direction at z=1m.
    """
    p = np.zeros(NP)
    p[P_IDX_COEFFS] = np.array([
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        1.0, 0.0, 0.0, 0.0,
    ])
    p[P_IDX_NORMAL]   = np.array([0.0, 1.0, 0.0])
    p[P_IDX_BINORMAL] = np.array([0.0, 0.0, 1.0])
    p[P_IDX_PREF]     = np.array([0.0, 0.0, 1.0])
    p[P_IDX_WIDTH]    = 1.5
    p[P_IDX_QL]       = q_l
    p[P_IDX_QC]       = q_c
    return p