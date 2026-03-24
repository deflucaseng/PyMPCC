"""
visualize_path.py
=================
3D visualization of a SplinePath: centreline, Bishop frames,
prismatic tunnel cross-sections, gate markers, and tunnel width profile.

Run from repo root:
    python paths/visualize_path.py                        # built-in demo
    python paths/visualize_path.py course.yaml            # from YAML file

Produces three figures:
    1. 3D path + tunnel cross-sections + Bishop frames
    2. Tunnel width profile w(s)
    3. Curvature κ(s) along the path
"""

from __future__ import annotations

import sys
import os
import math
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from paths.path_base import TunnelParams
from paths.spline_path import SplinePath


# ─────────────────────────────────────────────────────────────────────────────
# Colour palette
# ─────────────────────────────────────────────────────────────────────────────

C_CENTRELINE = "#1F4788"
C_GATE       = "#E63946"
C_TANGENT    = "#2D6A4F"
C_NORMAL     = "#F4A261"
C_BINORMAL   = "#A8DADC"
C_TUNNEL     = "#457B9D"
C_TUNNEL_ALT = "#A8DADC"
C_GATE_FACE  = "#E63946"
C_BG         = "#F8F9FA"


# ─────────────────────────────────────────────────────────────────────────────
# Demo paths (when no YAML is provided)
# ─────────────────────────────────────────────────────────────────────────────

def make_demo_racing_path() -> SplinePath:
    """
    13-gate figure-eight-style racing course in ENU.
    Mirrors the spirit of PathWeaver's sample_gate_course.yaml.
    """
    # Gate positions in ENU (x=East, y=North, z=Up)
    gate_positions = np.array([
        [ 0.0,   0.0,  2.0],
        [10.0,   5.0,  2.5],
        [20.0,   0.0,  3.0],
        [25.0,  -8.0,  2.0],
        [20.0, -15.0,  1.5],
        [10.0, -18.0,  2.0],
        [ 0.0, -15.0,  2.5],
        [-8.0,  -8.0,  3.0],
        [-5.0,   0.0,  2.5],
        [ 0.0,   8.0,  3.0],
        [ 8.0,  12.0,  2.0],
        [15.0,   8.0,  1.5],
        [10.0,   0.0,  2.0],
    ])

    params = TunnelParams(Wn=1.5, Wgate=0.45, sigmoidK=5.0, sigmoidD=0.5)
    return SplinePath.from_waypoints(
        gate_positions,
        tunnel_params=params,
        bishop_ds=0.05,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Tunnel cross-section geometry
# ─────────────────────────────────────────────────────────────────────────────

def _tunnel_cross_section_vertices(
    frame_result,
    half_width: float,
) -> np.ndarray:
    """
    Return the 4 corners of a square tunnel cross-section at the given frame.

    Corners:
        v0 = P + w·n̂ + w·b̂    (top-right in frame)
        v1 = P - w·n̂ + w·b̂    (top-left)
        v2 = P - w·n̂ - w·b̂    (bottom-left)
        v3 = P + w·n̂ - w·b̂    (bottom-right)

    Returns shape (4, 3).
    """
    p = frame_result.position
    n = frame_result.normal   * half_width
    b = frame_result.binormal * half_width

    return np.array([
        p + n + b,
        p - n + b,
        p - n - b,
        p + n - b,
    ])


def _tunnel_surface_between_frames(
    verts0: np.ndarray,
    verts1: np.ndarray,
) -> list:
    """
    Return the 4 rectangular faces connecting two consecutive cross-sections.
    Each face is a list of 4 vertices for Poly3DCollection.
    """
    faces = []
    n = len(verts0)
    for i in range(n):
        j = (i + 1) % n
        face = [verts0[i], verts0[j], verts1[j], verts1[i]]
        faces.append(face)
    return faces


# ─────────────────────────────────────────────────────────────────────────────
# Main visualisation
# ─────────────────────────────────────────────────────────────────────────────

def visualize_path(
    path: SplinePath,
    n_centreline: int   = 500,
    n_sections:   int   = 60,
    n_frames:     int   = 15,
    frame_scale:  float = 0.4,
    show_tunnel:  bool  = True,
    show_frames:  bool  = True,
    title: str          = "PathWeaver SplinePath",
):
    """
    Produce three-figure visualisation of the SplinePath.

    Parameters
    ----------
    path          : SplinePath to visualise
    n_centreline  : number of points on the centreline polyline
    n_sections    : number of tunnel cross-sections to draw
    n_frames      : number of Bishop frames to draw
    frame_scale   : arrow length for frame vectors [m]
    show_tunnel   : whether to draw tunnel geometry
    show_frames   : whether to draw Bishop frame arrows
    title         : figure title
    """

    S      = path.total_length
    s_arr  = np.linspace(0.0, S, n_centreline)
    s_sect = np.linspace(0.0, S, n_sections)
    s_frm  = np.linspace(0.0, S, n_frames)

    centreline = path.sample_centreline(n_centreline)
    gate_pos   = np.array([path.position(gs) for gs in path.gate_arc_lengths()])

    # ── Figure 1: 3D geometry ─────────────────────────────────────────────
    fig1 = plt.figure(figsize=(16, 10))
    fig1.patch.set_facecolor(C_BG)
    ax   = fig1.add_subplot(111, projection='3d')
    ax.set_facecolor(C_BG)

    # Centreline
    ax.plot(
        centreline[:, 0], centreline[:, 1], centreline[:, 2],
        color=C_CENTRELINE, linewidth=2.5, label="Centreline", zorder=5
    )

    # Gate markers
    ax.scatter(
        gate_pos[:, 0], gate_pos[:, 1], gate_pos[:, 2],
        color=C_GATE, s=80, zorder=10, label=f"Gates (n={path.num_gates})"
    )
    for i, gp in enumerate(gate_pos):
        ax.text(gp[0], gp[1], gp[2] + 0.15, str(i + 1),
                fontsize=7, color=C_GATE, ha='center')

    # Tunnel cross-sections
    if show_tunnel:
        frames_sect = [path.frame(s) for s in s_sect]
        widths_sect = [path.tunnel_width(s) for s in s_sect]

        verts_list = [
            _tunnel_cross_section_vertices(fr, w)
            for fr, w in zip(frames_sect, widths_sect)
        ]

        # Draw translucent tunnel surfaces
        all_faces = []
        for k in range(len(verts_list) - 1):
            faces = _tunnel_surface_between_frames(verts_list[k], verts_list[k + 1])
            all_faces.extend(faces)

        tunnel_poly = Poly3DCollection(
            all_faces,
            alpha=0.06,
            facecolor=C_TUNNEL,
            edgecolor=C_TUNNEL_ALT,
            linewidth=0.2,
        )
        ax.add_collection3d(tunnel_poly)

        # Draw gate cross-sections as solid rectangles
        gate_s = path.gate_arc_lengths()
        for gs in gate_s:
            fr = path.frame(gs)
            w  = path.tunnel_width(gs)
            verts = _tunnel_cross_section_vertices(fr, w)
            gate_face = Poly3DCollection(
                [verts],
                alpha=0.25,
                facecolor=C_GATE_FACE,
                edgecolor=C_GATE,
                linewidth=1.5,
            )
            ax.add_collection3d(gate_face)

    # Bishop frames
    if show_frames:
        for s in s_frm:
            fr = path.frame(s)
            p  = fr.position
            sc = frame_scale
            # Tangent (green)
            ax.quiver(*p, *(fr.tangent  * sc), color=C_TANGENT,  linewidth=1.2, arrow_length_ratio=0.25)
            # Normal (orange)
            ax.quiver(*p, *(fr.normal   * sc), color=C_NORMAL,   linewidth=1.2, arrow_length_ratio=0.25)
            # Binormal (teal)
            ax.quiver(*p, *(fr.binormal * sc), color=C_BINORMAL, linewidth=1.2, arrow_length_ratio=0.25)

        # Legend proxies for frame vectors
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], color=C_CENTRELINE, lw=2.5, label="Centreline"),
            Line2D([0], [0], color=C_GATE,       lw=0, marker='o', markersize=6,
                   label=f"Gates (n={path.num_gates})"),
            Line2D([0], [0], color=C_TANGENT,  lw=2, label="Tangent t̂"),
            Line2D([0], [0], color=C_NORMAL,   lw=2, label="Normal n̂"),
            Line2D([0], [0], color=C_BINORMAL, lw=2, label="Binormal b̂"),
        ]
        if show_tunnel:
            from matplotlib.patches import Patch
            legend_elements += [
                Patch(facecolor=C_TUNNEL,   alpha=0.3, label="Tunnel walls"),
                Patch(facecolor=C_GATE_FACE, alpha=0.5, label="Gate cross-sections"),
            ]
        ax.legend(handles=legend_elements, loc="upper left", fontsize=8)

    # Axis labels
    ax.set_xlabel("East (m)",  fontsize=10)
    ax.set_ylabel("North (m)", fontsize=10)
    ax.set_zlabel("Up (m)",    fontsize=10)
    ax.set_title(
        f"{title}\n"
        f"Total length: {S:.1f} m  |  Gates: {path.num_gates}  |  "
        f"Frame: ENU",
        fontsize=12, fontweight="bold",
    )

    # Equal aspect ratio
    all_pts = centreline
    ranges  = all_pts.max(axis=0) - all_pts.min(axis=0)
    max_r   = ranges.max() / 2.0
    mid     = (all_pts.max(axis=0) + all_pts.min(axis=0)) / 2.0
    ax.set_xlim(mid[0] - max_r, mid[0] + max_r)
    ax.set_ylim(mid[1] - max_r, mid[1] + max_r)
    ax.set_zlim(mid[2] - max_r * 0.5, mid[2] + max_r * 0.5)
    ax.view_init(elev=25, azim=-60)

    plt.tight_layout()
    fig1.savefig("path_viz_3d.png", dpi=150, bbox_inches="tight")

    # ── Figure 2: Tunnel width profile ───────────────────────────────────
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))
    fig2.patch.set_facecolor(C_BG)
    fig2.suptitle(f"{title} — Scalar profiles", fontsize=13, fontweight="bold")

    s_dense, widths = path.sample_tunnel_widths(n=600)
    curvatures      = np.array([path.curvature(s) for s in s_dense])
    gate_s          = path.gate_arc_lengths()

    ax2a = axes2[0]
    ax2a.set_facecolor(C_BG)
    ax2a.plot(s_dense, widths, color=C_TUNNEL, linewidth=2, label="Half-width w(s)")
    ax2a.fill_between(s_dense, 0, widths, alpha=0.15, color=C_TUNNEL)
    for gs in gate_s:
        ax2a.axvline(gs, color=C_GATE, linewidth=0.8, linestyle="--", alpha=0.6)
    ax2a.set_xlabel("Arc-length s (m)");  ax2a.set_ylabel("Half-width (m)")
    ax2a.set_title("Tunnel half-width w(s)\n(vertical dashes = gate centres)")
    ax2a.legend(fontsize=9);  ax2a.grid(True, alpha=0.3)
    ax2a.set_ylim(bottom=0)

    ax2b = axes2[1]
    ax2b.set_facecolor(C_BG)
    ax2b.plot(s_dense, curvatures, color=C_CENTRELINE, linewidth=2, label="Curvature κ(s)")
    ax2b.fill_between(s_dense, 0, curvatures, alpha=0.12, color=C_CENTRELINE)
    for gs in gate_s:
        ax2b.axvline(gs, color=C_GATE, linewidth=0.8, linestyle="--", alpha=0.6)
    ax2b.set_xlabel("Arc-length s (m)");  ax2b.set_ylabel("Curvature κ (1/m)")
    ax2b.set_title("Path curvature κ(s)\n(vertical dashes = gate centres)")
    ax2b.legend(fontsize=9);  ax2b.grid(True, alpha=0.3)

    plt.tight_layout()
    fig2.savefig("path_viz_profiles.png", dpi=150, bbox_inches="tight")

    # ── Figure 3: Feasibility check ───────────────────────────────────────
    fig3, ax3 = plt.subplots(figsize=(14, 4))
    fig3.patch.set_facecolor(C_BG)
    ax3.set_facecolor(C_BG)

    # Sample centreline points and compute min tunnel margin
    margins = []
    for s in s_dense:
        p  = path.position(s)
        tc = path.tunnel_constraints(p, s)
        margins.append(tc.min_margin())
    margins = np.array(margins)

    ax3.plot(s_dense, margins, color="#2D6A4F", linewidth=2,
             label="Min constraint margin (centreline)")
    ax3.axhline(0, color="black", linestyle="--", linewidth=1, alpha=0.6,
                label="Tunnel boundary (c=0)")
    ax3.fill_between(s_dense, margins, 0,
                     where=(margins >= 0), alpha=0.2, color="#2D6A4F", label="Inside tunnel")
    for gs in gate_s:
        ax3.axvline(gs, color=C_GATE, linewidth=0.8, linestyle="--", alpha=0.6)

    ax3.set_xlabel("Arc-length s (m)")
    ax3.set_ylabel("Min halfspace margin (m)")
    ax3.set_title(
        "Tunnel feasibility along centreline\n"
        "(all margins > 0 → centreline is inside tunnel everywhere)",
        fontsize=11
    )
    ax3.legend(fontsize=9);  ax3.grid(True, alpha=0.3)
    fig3.suptitle(f"{title}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig3.savefig("path_viz_feasibility.png", dpi=150, bbox_inches="tight")

    # ── Print summary ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)
    print(f"  Total arc-length : {S:.2f} m")
    print(f"  Number of gates  : {path.num_gates}")
    print(f"  Min width        : {widths.min():.3f} m  (at gate centres)")
    print(f"  Max width        : {widths.max():.3f} m  (between gates)")
    print(f"  Max curvature    : {curvatures.max():.3f} 1/m")
    print(f"  Centreline feasibility: "
          f"{'✓ ALL INSIDE' if np.all(margins > 0) else '✗ SOME OUTSIDE'}")
    print(f"  Min margin along centreline: {margins.min():.4f} m")
    gate_s_arr = path.gate_arc_lengths()
    print(f"\n  Gate arc-lengths [m]:")
    for i, gs in enumerate(gate_s_arr):
        print(f"    Gate {i+1}: s = {gs:.2f} m")
    print()
    print("Saved: path_viz_3d.png, path_viz_profiles.png, path_viz_feasibility.png")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) > 1:
        yaml_path = sys.argv[1]
        print(f"Loading path from: {yaml_path}")
        path  = SplinePath.from_yaml(yaml_path)
        title = f"PathWeaver — {Path(yaml_path).stem}"
    else:
        print("No YAML file specified — using built-in 13-gate racing demo.")
        path  = make_demo_racing_path()
        title = "PathWeaver — 13-gate racing demo (ENU)"

    visualize_path(
        path,
        n_centreline = 600,
        n_sections   = 80,
        n_frames     = 20,
        frame_scale  = 0.6,
        show_tunnel  = True,
        show_frames  = True,
        title        = title,
    )