"""
scripts/debug_warmstart.py
==========================
Diagnose why the second warm-started solve fails with HPIPM MINSTEP.

Checks:
  1. v_theta at every node after Solve 1
  3. Theta shooting gaps in the warm-start before Solve 1

Run from the project root:
    python scripts/debug_warmstart.py
"""

import sys
import os
import tempfile
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from acados_template import AcadosOcpSolver
from ocp.mpcc_ocp import build_mpcc_ocp
from ocp.solver_utils import reset_solver, inject_state, update_all_node_params
from ocp.param_utils import make_default_parameter_vector
from config.ocp_params import (
    NX_AUG, N_HORIZON, TF,
    IDX_QW, IDX_THETA, IDX_VTHETA, IDX_FPREV,
    T_HOVER, VTHETA_MIN,
)
from paths.spline_path import SplinePath


def make_hover_x0():
    x0 = np.zeros(NX_AUG)
    x0[IDX_QW]     = 1.0
    x0[2]          = 1.0   # z = 1 m
    x0[IDX_VTHETA] = 1.0
    x0[IDX_FPREV]  = T_HOVER
    return x0


def main():
    print("Building solver (this takes ~10-30 s)...")
    build_dir = tempfile.mkdtemp(prefix="debug_warmstart_")
    ocp = build_mpcc_ocp(build_dir=build_dir)
    solver = AcadosOcpSolver(ocp, json_file=os.path.join(build_dir, "mpcc.json"))
    print(f"Solver built in {build_dir}\n")

    positions = np.array([
        [0.0,  0.0, 1.0],
        [5.0,  0.0, 1.0],
        [10.0, 0.0, 1.0],
        [15.0, 0.0, 1.0],
        [20.0, 0.0, 1.0],
    ])
    path = SplinePath.from_waypoints(positions)

    x0 = make_hover_x0()
    p0 = make_default_parameter_vector()

    reset_solver(solver, x0, p_default=p0, path=path)
    update_all_node_params(solver, path)
    inject_state(solver, x0)

    print("Verifying path-consistent warm-start (before Solve 1):")
    for k in range(5):
        x = solver.get(k, 'x')
        print(f"  node {k}: theta={x[IDX_THETA]:.5f}  v_theta={x[IDX_VTHETA]:.5f}  pos={x[0:3].round(4)}")

    dt = TF / N_HORIZON

    # ── Check 3: shooting gaps BEFORE Solve 1 ────────────────────────────────
    print("=" * 60)
    print("CHECK 3 — theta shooting gaps BEFORE Solve 1")
    print("  (gap_k = theta_k + dt*v_theta_k - theta_{k+1})")
    print("  Large gap means the QP must resolve it via hard equality constraint")
    print("=" * 60)

    total_gap = 0.0
    large_gaps = 0
    for k in range(N_HORIZON):
        x_k   = solver.get(k,     'x')
        x_kp1 = solver.get(k + 1, 'x')
        gap = x_k[IDX_THETA] + dt * x_k[IDX_VTHETA] - x_kp1[IDX_THETA]
        total_gap += abs(gap)
        if abs(gap) > 1e-4:
            large_gaps += 1
            print(f"  node {k:2d}: gap={gap:+.5f}  "
                  f"theta_k={x_k[IDX_THETA]:.4f}  "
                  f"v_theta_k={x_k[IDX_VTHETA]:.4f}  "
                  f"theta_k+1={x_kp1[IDX_THETA]:.4f}")

    if large_gaps == 0:
        print("  No significant shooting gaps — warm-start is consistent.")
    print(f"\n  Total |gap| across {N_HORIZON} nodes: {total_gap:.4f} m")
    print(f"  Nodes with |gap| > 1e-4: {large_gaps}/{N_HORIZON}\n")

    # ── Solve 1 ───────────────────────────────────────────────────────────────
    print("=" * 60)
    print("Running Solve 1...")
    print("=" * 60)
    status1 = solver.solve()
    print(f"  Status: {status1}  ({'OK' if status1 in (0,2) else 'FAILED'})\n")

    # ── Check 1: v_theta at every node AFTER Solve 1 ─────────────────────────
    print("=" * 60)
    print("CHECK 1 — v_theta (and theta) at every node AFTER Solve 1")
    print(f"  VTHETA_MIN = {VTHETA_MIN}")
    print("=" * 60)

    at_lower_bound = 0
    for k in range(N_HORIZON + 1):
        x = solver.get(k, 'x')
        flag = " ← AT LOWER BOUND" if x[IDX_VTHETA] <= VTHETA_MIN + 1e-4 else ""
        print(f"  node {k:2d}: theta={x[IDX_THETA]:.5f}  v_theta={x[IDX_VTHETA]:.5f}{flag}")
        if x[IDX_VTHETA] <= VTHETA_MIN + 1e-4:
            at_lower_bound += 1

    print(f"\n  Nodes at/near VTHETA_MIN after Solve 1: {at_lower_bound}/{N_HORIZON + 1}")
    if at_lower_bound > 0:
        print("  *** These active constraints are the likely cause of HPIPM MINSTEP")
        print("      on the second (warm-started) solve. ***")
    print()


if __name__ == "__main__":
    main()
