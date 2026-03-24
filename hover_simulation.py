"""
hover_simulation.py
===================
Phase 1 verification script: forward-simulate a hover for 5 seconds
and produce diagnostic plots.

What a passing result looks like
---------------------------------
  Position : flat lines near the initial altitude (drift < 0.01 m)
  Quaternion: all components constant; norm stays at 1.000 ± 0.001
  Velocity  : stays near zero throughout
  Angular ω : stays near zero throughout
  Thrust    : flat at mg/4 ≈ 1.226 N per rotor

If any of these deviate significantly, there is a bug in the dynamics.
Consult the inline diagnostic messages printed to stdout.

Run from the repo root:
    python hover_simulation.py

Dependencies
------------
    pip install matplotlib numpy
    acados built with Python bindings
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── Path setup ────────────────────────────────────────────────────────────────
# Allow running from repo root OR from the script's own directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT   = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, REPO_ROOT)

from models.quadrotor_model import (
    hover_state, hover_control,
    NX, NU,
    IDX_PX, IDX_PY, IDX_PZ,
    IDX_QW, IDX_QX, IDX_QY, IDX_QZ,
    IDX_VX, IDX_VY, IDX_VZ,
    IDX_WX, IDX_WY, IDX_WZ,
)
from simulation.plant_acados import AcadosSimPlant

# ─────────────────────────────────────────────────────────────────────────────
# Simulation parameters
# ─────────────────────────────────────────────────────────────────────────────

SIM_TIME   = 5.0     # seconds
DT         = 0.02    # 50 Hz
MASS       = 0.5     # kg  — must match plant
GRAVITY    = 9.81    # m/s²
INIT_ALT   = 1.0     # m

# Tolerances for pass/fail diagnostic
TOL_POSITION  = 0.01   # m    — max drift from initial position
TOL_Q_NORM    = 1e-3   # —    — max quaternion norm deviation from 1.0
TOL_VELOCITY  = 0.05   # m/s  — max velocity magnitude
TOL_RATE      = 0.05   # rad/s — max angular rate magnitude


# ─────────────────────────────────────────────────────────────────────────────
# Run simulation
# ─────────────────────────────────────────────────────────────────────────────

def run_hover_simulation():
    print("=" * 60)
    print("  Drone MPCC — Phase 1 Hover Simulation")
    print("=" * 60)

    n_steps = int(SIM_TIME / DT)
    t_arr   = np.linspace(0.0, SIM_TIME, n_steps + 1)

    # Storage arrays
    states   = np.zeros((n_steps + 1, NX))
    controls = np.zeros((n_steps, NU))
    q_norms  = np.zeros(n_steps + 1)

    # ── Initialise plant ─────────────────────────────────────────────────
    print(f"\nBuilding AcadosSimPlant (dt={DT}s, RK4)...")
    plant = AcadosSimPlant(dt=DT, mass=MASS, gravity=GRAVITY, verbose=False)

    x0 = hover_state(height=INIT_ALT)
    u_hover = hover_control(mass=MASS, gravity=GRAVITY)

    x = plant.reset(x0)
    states[0]  = x
    q_norms[0] = np.linalg.norm(x[IDX_QW:IDX_QZ + 1])

    print(f"Initial state:  pos={x[:3]}, q_norm={q_norms[0]:.8f}")
    print(f"Hover thrust:   {u_hover[0]:.4f} N × 4 = {4*u_hover[0]:.4f} N "
          f"(weight = {MASS*GRAVITY:.4f} N)")
    print(f"\nSimulating {SIM_TIME}s at {1/DT:.0f} Hz ({n_steps} steps)...")

    # ── Step loop ────────────────────────────────────────────────────────
    for k in range(n_steps):
        controls[k] = u_hover
        x = plant.send_control(u_hover, DT)
        states[k + 1]  = x
        q_norms[k + 1] = np.linalg.norm(x[IDX_QW:IDX_QZ + 1])

        if plant.has_crashed():
            print(f"\n⚠  CRASH detected at step {k} (t={k*DT:.2f}s)!")
            print(f"   State: pos={x[:3]}, vel={x[7:10]}, ω={x[10:13]}")
            break

    print("Simulation complete.\n")

    # ─────────────────────────────────────────────────────────────────────
    # Diagnostic checks
    # ─────────────────────────────────────────────────────────────────────

    p_final = states[-1, IDX_PX:IDX_PZ + 1]
    p_init  = states[0,  IDX_PX:IDX_PZ + 1]
    pos_drift      = np.max(np.abs(p_final - p_init))
    q_norm_min     = np.min(q_norms)
    q_norm_max     = np.max(q_norms)
    q_norm_drift   = max(abs(q_norm_max - 1.0), abs(q_norm_min - 1.0))
    max_vel        = np.max(np.linalg.norm(states[:, IDX_VX:IDX_VZ + 1], axis=1))
    max_rate       = np.max(np.linalg.norm(states[:, IDX_WX:IDX_WZ + 1], axis=1))

    print("── Diagnostic Results ──────────────────────────────────────")
    _check("Position drift",   pos_drift,    TOL_POSITION, "m")
    _check("Quaternion norm drift", q_norm_drift, TOL_Q_NORM, "")
    _check("Max velocity",     max_vel,      TOL_VELOCITY, "m/s")
    _check("Max angular rate", max_rate,     TOL_RATE,     "rad/s")

    if not plant.has_crashed():
        print("  Crash flag : PASS (no crash detected)")
    else:
        print("  Crash flag : FAIL ✗  (crash detected)")

    print()

    # ─────────────────────────────────────────────────────────────────────
    # Plots
    # ─────────────────────────────────────────────────────────────────────
    plot_results(t_arr, states, controls, q_norms)

    return states, controls, q_norms


def _check(label: str, value: float, tolerance: float, unit: str):
    status = "PASS ✓" if value <= tolerance else "FAIL ✗"
    print(f"  {label:<30} {value:>10.6f} {unit:<5}  (tol={tolerance})  [{status}]")


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_results(t, states, controls, q_norms):
    """Produce a 3×2 grid of diagnostic plots."""

    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(
        f"Hover Simulation — {SIM_TIME}s at 50 Hz\n"
        f"Drone: mass={MASS}kg, T_hover={MASS*GRAVITY/4:.3f}N/rotor",
        fontsize=14, fontweight="bold"
    )

    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

    t_steps = t[:len(states)]  # same length as states

    # ── 1. Position ───────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(t_steps, states[:, IDX_PX], label="px (East)",  color="#E63946")
    ax1.plot(t_steps, states[:, IDX_PY], label="py (North)", color="#457B9D")
    ax1.plot(t_steps, states[:, IDX_PZ], label="pz (Up)",    color="#2D6A4F", linewidth=2)
    ax1.axhline(INIT_ALT, color="#2D6A4F", linestyle="--", alpha=0.4, label=f"init alt={INIT_ALT}m")
    ax1.set_xlabel("Time (s)");  ax1.set_ylabel("Position (m)")
    ax1.set_title("Position");   ax1.legend(fontsize=8);  ax1.grid(True, alpha=0.3)

    # ── 2. Quaternion components ──────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(t_steps, states[:, IDX_QW], label="qw", color="#1D3557", linewidth=2)
    ax2.plot(t_steps, states[:, IDX_QX], label="qx", color="#E63946")
    ax2.plot(t_steps, states[:, IDX_QY], label="qy", color="#457B9D")
    ax2.plot(t_steps, states[:, IDX_QZ], label="qz", color="#F4A261")
    ax2.axhline(1.0, color="#1D3557", linestyle="--", alpha=0.3)
    ax2.axhline(0.0, color="gray",    linestyle="--", alpha=0.3)
    ax2.set_xlabel("Time (s)");  ax2.set_ylabel("Component value")
    ax2.set_title("Quaternion Components\n(identity hover: qw=1, qx=qy=qz=0)")
    ax2.legend(fontsize=8);  ax2.grid(True, alpha=0.3)

    # ── 3. Quaternion norm ────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(t_steps, q_norms, color="#2D6A4F", linewidth=2)
    ax3.axhline(1.0, color="black", linestyle="--", alpha=0.5, label="ideal = 1.0")
    ax3.fill_between(t_steps, 1.0 - TOL_Q_NORM, 1.0 + TOL_Q_NORM,
                     alpha=0.15, color="green", label=f"±{TOL_Q_NORM} tolerance")
    norm_min = q_norms.min();  norm_max = q_norms.max()
    ax3.set_ylim([min(norm_min * 0.9999, 1.0 - 2*TOL_Q_NORM),
                  max(norm_max * 1.0001, 1.0 + 2*TOL_Q_NORM)])
    ax3.set_xlabel("Time (s)");  ax3.set_ylabel("‖q‖")
    ax3.set_title(f"Quaternion Norm\n(min={norm_min:.8f}, max={norm_max:.8f})")
    ax3.legend(fontsize=8);  ax3.grid(True, alpha=0.3)

    # ── 4. Linear velocity ────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(t_steps, states[:, IDX_VX], label="vx", color="#E63946")
    ax4.plot(t_steps, states[:, IDX_VY], label="vy", color="#457B9D")
    ax4.plot(t_steps, states[:, IDX_VZ], label="vz", color="#2D6A4F")
    ax4.fill_between(t_steps, -TOL_VELOCITY, TOL_VELOCITY,
                     alpha=0.1, color="green", label=f"±{TOL_VELOCITY} m/s tol")
    ax4.set_xlabel("Time (s)");  ax4.set_ylabel("Velocity (m/s)")
    ax4.set_title("Linear Velocity\n(should remain near zero at hover)")
    ax4.legend(fontsize=8);  ax4.grid(True, alpha=0.3)

    # ── 5. Angular velocity ───────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.plot(t_steps, states[:, IDX_WX], label="ωx (roll rate)",  color="#E63946")
    ax5.plot(t_steps, states[:, IDX_WY], label="ωy (pitch rate)", color="#457B9D")
    ax5.plot(t_steps, states[:, IDX_WZ], label="ωz (yaw rate)",   color="#2D6A4F")
    ax5.fill_between(t_steps, -TOL_RATE, TOL_RATE,
                     alpha=0.1, color="green", label=f"±{TOL_RATE} rad/s tol")
    ax5.set_xlabel("Time (s)");  ax5.set_ylabel("Angular rate (rad/s)")
    ax5.set_title("Angular Velocity\n(should remain near zero at hover)")
    ax5.legend(fontsize=8);  ax5.grid(True, alpha=0.3)

    # ── 6. Rotor thrusts ──────────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[2, 1])
    t_ctrl = t[:len(controls)]
    for i, (label, color) in enumerate(zip(
        ["T1 (front-left)", "T2 (front-right)", "T3 (rear-right)", "T4 (rear-left)"],
        ["#E63946", "#457B9D", "#2D6A4F", "#F4A261"]
    )):
        ax6.plot(t_ctrl, controls[:, i], label=label, color=color,
                 linewidth=1.5, alpha=0.85)

    T_hover_val = MASS * GRAVITY / 4.0
    ax6.axhline(T_hover_val, color="black", linestyle="--", alpha=0.5,
                label=f"mg/4 = {T_hover_val:.3f} N")
    ax6.set_xlabel("Time (s)");  ax6.set_ylabel("Thrust (N)")
    ax6.set_title(f"Rotor Thrusts\n(constant hover = {T_hover_val:.3f} N each)")
    ax6.legend(fontsize=7);  ax6.grid(True, alpha=0.3)

    plt.savefig("hover_simulation_results.png", dpi=150, bbox_inches="tight")
    print("Plot saved to: hover_simulation_results.png")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Perturbation test: brief impulse then settle
# ─────────────────────────────────────────────────────────────────────────────

def run_perturbation_test():
    """
    Secondary test: apply a brief roll impulse at t=1s, then restore hover.
    Verifies that the dynamics respond physically to asymmetric thrust.
    Expected: drone rolls then (without a controller) slowly drifts.
    This is NOT a stability test — just a physical plausibility check.
    """
    print("\n" + "=" * 60)
    print("  Perturbation Test (roll impulse at t=1s)")
    print("=" * 60)

    plant = AcadosSimPlant(dt=DT, mass=MASS, gravity=GRAVITY, verbose=False)
    x = plant.reset(hover_state(INIT_ALT))
    u_hover   = hover_control(MASS, GRAVITY)
    u_impulse = u_hover.copy()
    u_impulse[0] += 0.5   # T1 extra thrust → positive roll

    n_steps = int(3.0 / DT)
    t_arr   = np.zeros(n_steps + 1)
    roll_arr = np.zeros(n_steps + 1)  # qx as proxy for roll

    for k in range(n_steps):
        t_arr[k + 1] = (k + 1) * DT
        # Apply impulse between 1.0–1.2 s
        u = u_impulse if (1.0 <= k * DT < 1.2) else u_hover
        x = plant.send_control(u, DT)
        roll_arr[k + 1] = x[IDX_QX]

    # Check: qx should deviate from zero after impulse
    max_roll = np.max(np.abs(roll_arr))
    print(f"  Max |qx| after roll impulse: {max_roll:.5f}")
    if max_roll > 0.01:
        print("  PASS ✓  — roll impulse produced measurable roll.")
    else:
        print("  FAIL ✗  — roll impulse had no effect. Check torque allocation.")

    plt.figure(figsize=(8, 4))
    plt.plot(t_arr, roll_arr, color="#E63946", linewidth=2, label="qx (roll proxy)")
    plt.axvspan(1.0, 1.2, alpha=0.2, color="orange", label="impulse window")
    plt.axhline(0, color="gray", linestyle="--", alpha=0.5)
    plt.xlabel("Time (s)");  plt.ylabel("qx")
    plt.title("Perturbation Test — Roll Impulse Response\n"
              "(qx should deviate from 0 after impulse)")
    plt.legend();  plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("hover_perturbation_test.png", dpi=150, bbox_inches="tight")
    print("  Plot saved to: hover_perturbation_test.png")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    states, controls, q_norms = run_hover_simulation()
    run_perturbation_test()

    print("\n" + "=" * 60)
    print("  Phase 1 complete.")
    print("  If all diagnostics show PASS, proceed to Phase 2 (path geometry).")
    print("  If any show FAIL, fix the dynamics before continuing.")
    print("=" * 60)