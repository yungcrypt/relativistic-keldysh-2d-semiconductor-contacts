#!/usr/bin/env python3
"""Generate 4 publication-grade vector PDF 1.4 figures for Paper XII (Unified Zero-Switch v4)."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from so_kna_2d_contacts import (
    CONTACT_CATALOG,
    TMD_CHANNELS,
    INTERCONNECT_METALS,
    ContactMaterial,
    solve_so_kna_interface,
    compute_contact_resistance_ohm_um,
    interconnect_resistivity_uOhm_cm,
    run_full_audit,
)
from finite_lc_bilayer_tlm import run_full_v2_fab_audit

OUT_DIR = ROOT / "paper"
OUT_DIR.mkdir(parents=True, exist_ok=True)


class PDFCanvas:
    """Zero-dependency vector PDF 1.4 canvas (Helvetica / Helvetica-Bold)."""

    def __init__(self, width: float, height: float) -> None:
        self.w = width
        self.h = height
        self.cmds: list[str] = []

    @staticmethod
    def _esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    def set_stroke(self, r: float, g: float, b: float, lw: float = 1.0) -> None:
        self.cmds.append(f"{r:.3f} {g:.3f} {b:.3f} RG {lw:.2f} w")

    def set_fill(self, r: float, g: float, b: float) -> None:
        self.cmds.append(f"{r:.3f} {g:.3f} {b:.3f} rg")

    def set_dash(self, pattern: str = "") -> None:
        self.cmds.append(f"[{pattern}] 0 d")

    def line(self, x1: float, y1: float, x2: float, y2: float) -> None:
        self.cmds.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")

    def rect(self, x: float, y: float, w: float, h: float, fill: bool = False, stroke: bool = True) -> None:
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.cmds.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re {op}")

    def polyline(self, pts: list[tuple[float, float]]) -> None:
        if len(pts) < 2:
            return
        buf = [f"{pts[0][0]:.2f} {pts[0][1]:.2f} m"]
        for x, y in pts[1:]:
            buf.append(f"{x:.2f} {y:.2f} l")
        buf.append("S")
        self.cmds.append(" ".join(buf))

    def circle(self, cx: float, cy: float, r: float, fill: bool = True, stroke: bool = True) -> None:
        k = 0.55228475 * r
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.cmds.append(
            f"{cx + r:.2f} {cy:.2f} m "
            f"{cx + r:.2f} {cy + k:.2f} {cx + k:.2f} {cy + r:.2f} {cx:.2f} {cy + r:.2f} c "
            f"{cx - k:.2f} {cy + r:.2f} {cx - r:.2f} {cy + k:.2f} {cx - r:.2f} {cy:.2f} c "
            f"{cx - r:.2f} {cy - k:.2f} {cx - k:.2f} {cy - r:.2f} {cx:.2f} {cy - r:.2f} c "
            f"{cx + k:.2f} {cy - r:.2f} {cx + r:.2f} {cy - k:.2f} {cx + r:.2f} {cy:.2f} c {op}"
        )

    def triangle(self, cx: float, cy: float, r: float, fill: bool = True, stroke: bool = True) -> None:
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.cmds.append(
            f"{cx:.2f} {cy + r:.2f} m {cx - 0.92*r:.2f} {cy - 0.78*r:.2f} l "
            f"{cx + 0.92*r:.2f} {cy - 0.78*r:.2f} l h {op}"
        )

    def diamond(self, cx: float, cy: float, r: float, fill: bool = True, stroke: bool = True) -> None:
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.cmds.append(
            f"{cx:.2f} {cy + r:.2f} m {cx - r:.2f} {cy:.2f} l "
            f"{cx:.2f} {cy - r:.2f} l {cx + r:.2f} {cy:.2f} l h {op}"
        )

    def text(self, x: float, y: float, s: str, size: float = 8.5, bold: bool = False,
             align: str = "left", rotate: float = 0.0) -> None:
        font = "/F2" if bold else "/F1"
        est_w = len(s) * size * 0.50
        if align == "center":
            x -= est_w * 0.5
        elif align == "right":
            x -= est_w
        if abs(rotate) < 1e-3:
            self.cmds.append(f"BT {font} {size:.1f} Tf 1 0 0 1 {x:.2f} {y:.2f} Tm ({self._esc(s)}) Tj ET")
        else:
            rad = math.radians(rotate)
            ca, sa = math.cos(rad), math.sin(rad)
            self.cmds.append(
                f"BT {font} {size:.1f} Tf {ca:.4f} {sa:.4f} {-sa:.4f} {ca:.4f} {x:.2f} {y:.2f} Tm ({self._esc(s)}) Tj ET"
            )

    def save(self, path: Path) -> None:
        stream = "\n".join(self.cmds).encode("latin-1", errors="replace")
        objs: list[bytes] = []
        objs.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
        objs.append(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n")
        objs.append(
            f"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w:.1f} {self.h:.1f}] "
            f"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>\nendobj\n".encode()
        )
        objs.append(b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")
        objs.append(b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n")
        objs.append(
            f"6 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream\nendobj\n"
        )
        header = b"%PDF-1.4\n"
        out = bytearray(header)
        offsets = [0]
        for o in objs:
            offsets.append(len(out))
            out.extend(o)
        xref_pos = len(out)
        out.extend(f"xref\n0 {len(objs) + 1}\n".encode())
        out.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode())
        out.extend(
            f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
        )
        path.write_bytes(bytes(out))


def make_fig1(audit):
    W, H = 680.0, 275.0
    c = PDFCanvas(W, H)
    mos2 = TMD_CHANNELS["MoS2"]
    cat_map = {m.name: m for m in CONTACT_CATALOG}

    # --- Panel (a): Co-Arising Pinning Law S(x_pin) = [1 + x_pin^2]^(-1) ---
    ax1 = (52.0, 44.0, 270.0, 198.0)  # x0, y0, w, h
    x0, y0, pw, ph = ax1
    lx_min, lx_max = -2.1, 1.35
    y_min, y_max = -0.04, 1.06

    def mx1(x):
        return x0 + pw * (math.log10(x) - lx_min) / (lx_max - lx_min)

    def my1(y):
        return y0 + ph * (y - y_min) / (y_max - y_min)

    # Background + grid
    c.set_fill(0.99, 0.995, 1.0)
    c.set_stroke(0.2, 0.2, 0.2, 0.9)
    c.rect(x0, y0, pw, ph, fill=True, stroke=True)

    c.set_stroke(0.84, 0.86, 0.89, 0.5)
    c.set_dash("2 2")
    for p in (-2, -1, 0, 1):
        gx = mx1(10**p)
        c.line(gx, y0, gx, y0 + ph)
        c.set_fill(0.15, 0.15, 0.15)
        c.text(gx, y0 - 12, f"10^{p}", size=7.5, align="center")
    for gv in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        gy = my1(gv)
        c.line(x0, gy, x0 + pw, gy)
        c.set_fill(0.15, 0.15, 0.15)
        c.text(x0 - 5, gy - 2.5, f"{gv:.1f}", size=7.5, align="right")

    # Reference bands: Liu+18 (0.96) and Evap (0.10)
    c.set_stroke(0.17, 0.42, 0.69, 0.9)
    c.set_dash("4 2")
    c.line(x0, my1(0.96), x0 + pw, my1(0.96))
    c.set_fill(0.17, 0.42, 0.69)
    c.text(x0 + 6, my1(0.96) - 10, "Liu+18 vdW (S=0.96)", size=7.0)

    c.set_stroke(0.77, 0.19, 0.19, 0.9)
    c.line(x0, my1(0.10), x0 + pw, my1(0.10))
    c.set_fill(0.77, 0.19, 0.19)
    c.text(x0 + 6, my1(0.10) + 4, "Das+13 / Kim+17 Evap (S=0.09-0.11)", size=7.0)

    # Exact curve S = [1 + x^2]^-1
    c.set_dash("")
    c.set_stroke(0.10, 0.21, 0.36, 2.0)
    xs = np.logspace(lx_min, lx_max, 240)
    c.polyline([(mx1(float(x)), my1(float(1.0 / (1.0 + x**2)))) for x in xs])

    # Scatter points
    for name in ("Sc", "Ti", "Cu", "Ag", "Au", "Ni", "Ru", "Pt"):
        r = solve_so_kna_interface(cat_map[name], mos2, mode="evap")
        px, py = mx1(r["x_pin"]), my1(r["S_pin"])
        c.set_fill(0.80, 0.19, 0.19)
        c.set_stroke(0.2, 0.05, 0.05, 0.6)
        c.rect(px - 3.0, py - 3.0, 6.0, 6.0, fill=True, stroke=True)

    for name in ("Ag", "Cu", "Co", "Au", "Pd", "Pt"):
        r = solve_so_kna_interface(cat_map[name], mos2, mode="vdw")
        px, py = mx1(r["x_pin"]), my1(r["S_pin"])
        c.set_fill(0.17, 0.42, 0.69)
        c.set_stroke(0.05, 0.15, 0.35, 0.6)
        c.triangle(px, py, 3.8, fill=True, stroke=True)

    for name in ("Bi", "Sb", "t-PtBi2", "WTe2", "TaAs", "1T-PtTe2", "Sb2Te3"):
        r = solve_so_kna_interface(cat_map[name], mos2, mode="evap")
        px, py = mx1(r["x_pin"]), my1(r["S_pin"])
        c.set_fill(0.18, 0.52, 0.35)
        c.set_stroke(0.05, 0.2, 0.1, 0.7)
        c.circle(px, py, 3.2, fill=True, stroke=True)
        if name == "Bi":
            c.set_fill(0.10, 0.35, 0.20)
            c.text(px + 6, py - 8, "Bi", size=7.2, bold=True)
        elif name == "Sb":
            c.set_fill(0.10, 0.35, 0.20)
            c.text(px + 6, py - 5, "Sb, PtBi2, PtTe2", size=7.0, bold=True)

    # Legend box inside Panel (a)
    lx, ly = x0 + 8, y0 + 52
    c.set_fill(1.0, 1.0, 1.0)
    c.set_stroke(0.7, 0.7, 0.7, 0.7)
    c.rect(lx, ly, 146, 56, fill=True, stroke=True)
    c.set_stroke(0.10, 0.21, 0.36, 1.8)
    c.line(lx + 6, ly + 46, lx + 20, ly + 46)
    c.set_fill(0.1, 0.1, 0.1)
    c.text(lx + 24, ly + 43.5, "SO-KNA: S = [1 + x_pin^2]^-1", size=6.8)
    c.set_fill(0.80, 0.19, 0.19); c.set_stroke(0.2, 0.05, 0.05, 0.5)
    c.rect(lx + 10, ly + 31, 5.5, 5.5, fill=True, stroke=True)
    c.set_fill(0.1, 0.1, 0.1); c.text(lx + 24, ly + 31.5, f"Evap 3D metals (S={audit['evap_slope_S']:.3f})", size=6.8)
    c.set_fill(0.17, 0.42, 0.69); c.set_stroke(0.05, 0.15, 0.35, 0.5)
    c.triangle(lx + 13, ly + 21, 3.2, fill=True, stroke=True)
    c.set_fill(0.1, 0.1, 0.1); c.text(lx + 24, ly + 19.0, f"Transferred vdW (S={audit['vdw_slope_S']:.3f})", size=6.8)
    c.set_fill(0.18, 0.52, 0.35); c.set_stroke(0.05, 0.2, 0.1, 0.6)
    c.circle(lx + 13, ly + 9, 2.8, fill=True, stroke=True)
    c.set_fill(0.1, 0.1, 0.1); c.text(lx + 24, ly + 6.5, "Relativistic semimetals", size=6.8)

    c.set_fill(0.05, 0.05, 0.05)
    c.text(x0 + pw / 2, y0 + ph + 10, "(a) Universal Co-Arising Keldysh Pinning Law", size=9.2, bold=True, align="center")
    c.text(x0 + pw / 2, y0 - 27, "Dimensionless Pinning Parameter x_pin", size=8.3, align="center")
    c.text(x0 - 34, y0 + ph / 2 - 22, "Pinning Factor S", size=8.3, rotate=90)

    # --- Panel (b): Keldysh MIGS Broadening Gamma(omega) ---
    ax2 = (392.0, 44.0, 270.0, 198.0)
    x2, y2, pw2, ph2 = ax2
    w_min, w_max = -2.4, 2.4
    ly_min, ly_max = -3.7, 1.65

    def mx2(w):
        return x2 + pw2 * (w - w_min) / (w_max - w_min)

    def my2(g):
        lg = max(ly_min, min(ly_max, math.log10(max(g, 1e-5))))
        return y2 + ph2 * (lg - ly_min) / (ly_max - ly_min)

    c.set_fill(0.99, 0.995, 1.0)
    c.set_stroke(0.2, 0.2, 0.2, 0.9)
    c.rect(x2, y2, pw2, ph2, fill=True, stroke=True)

    # MoS2 bandgap shading (SOC gap = 1.81 eV -> +/- 0.903 eV)
    c.set_fill(0.92, 0.94, 0.97)
    c.rect(mx2(-0.903), y2 + 0.5, mx2(0.903) - mx2(-0.903), ph2 - 1.0, fill=True, stroke=False)
    c.set_fill(0.32, 0.38, 0.48)
    c.text(mx2(0.0), y2 + ph2 - 12, "MoS2 SOC Bandgap (1.81 eV)", size=7.0, align="center")

    c.set_stroke(0.84, 0.86, 0.89, 0.5)
    c.set_dash("2 2")
    for wv in (-2, -1, 0, 1, 2):
        gx = mx2(wv)
        c.line(gx, y2, gx, y2 + ph2)
        c.set_fill(0.15, 0.15, 0.15)
        c.text(gx, y2 - 12, f"{wv:+d}" if wv != 0 else "0", size=7.5, align="center")
    for p in (-3, -2, -1, 0, 1):
        gy = my2(10**p)
        c.line(x2, gy, x2 + pw2, gy)
        c.set_fill(0.15, 0.15, 0.15)
        c.text(x2 - 5, gy - 2.5, f"10^{p}", size=7.5, align="right")

    styles = [
        ("Pt",       (0.77, 0.19, 0.19), "",    1.8),
        ("Ru",       (0.86, 0.42, 0.13), "4 2", 1.5),
        ("1T-PtTe2", (0.50, 0.35, 0.84), "6 2 2 2", 1.7),
        ("Sb",       (0.17, 0.42, 0.69), "",    1.8),
        ("Bi",       (0.18, 0.52, 0.35), "",    1.9),
    ]
    for name, col, dash, lw in styles:
        r = solve_so_kna_interface(cat_map[name], mos2, mode="evap")
        w = r["omega"]
        g = r["gamma_migs"]
        mask = (w >= w_min) & (w <= w_max)
        pts = [(mx2(float(wi)), my2(float(gi))) for wi, gi in zip(w[mask][::4], g[mask][::4])]
        c.set_stroke(*col, lw)
        c.set_dash(dash)
        c.polyline(pts)

    # Legend in bottom right of Panel (b)
    c.set_dash("")
    lx2, ly2 = x2 + 165, y2 + 8
    c.set_fill(1.0, 1.0, 1.0)
    c.set_stroke(0.7, 0.7, 0.7, 0.7)
    c.rect(lx2, ly2, 98, 66, fill=True, stroke=True)
    for idx, (name, col, dash, lw) in enumerate(styles):
        yy = ly2 + 56 - idx * 12
        c.set_stroke(*col, lw)
        c.set_dash(dash)
        c.line(lx2 + 6, yy, lx2 + 24, yy)
        c.set_fill(0.1, 0.1, 0.1)
        c.text(lx2 + 28, yy - 2.5, name, size=7.2, bold=(name in ("Bi", "Sb", "1T-PtTe2")))

    c.set_dash("")
    c.set_stroke(0.2, 0.2, 0.2, 0.9)
    c.rect(x2, y2, pw2, ph2, fill=False, stroke=True)
    c.set_fill(0.05, 0.05, 0.05)
    c.text(x2 + pw2 / 2, y2 + ph2 + 10, "(b) Spin-Orbit Pseudogap Quenching of Gamma_MIGS", size=9.2, bold=True, align="center")
    c.text(x2 + pw2 / 2, y2 - 27, "Energy w - E_F (eV)", size=8.3, align="center")
    c.text(x2 - 36, y2 + ph2 / 2 - 42, "Keldysh MIGS Width (eV)", size=8.3, rotate=90)

    out = OUT_DIR / "fig1_pinning_unification_and_keldysh_migs.pdf"
    c.save(out)
    print("Wrote", out)


def make_fig2(audit):
    W, H = 680.0, 278.0
    c = PDFCanvas(W, H)
    mos2 = TMD_CHANNELS["MoS2"]
    row_map = {r["name"]: r for r in audit["screen_table"]}

    # --- Panel (a): Goldilocks Window Rc vs DOS ---
    x0, y0, pw, ph = 52.0, 44.0, 270.0, 198.0
    lx_min, lx_max = -3.3, 0.45
    ly_min, ly_max = 1.35, 3.65  # 22 to 4500 Ohm*um

    def mx1(d):
        return x0 + pw * (math.log10(max(d, 1e-4)) - lx_min) / (lx_max - lx_min)

    def my1(rc):
        lrc = max(ly_min, min(ly_max, math.log10(max(rc, 10.0))))
        return y0 + ph * (lrc - ly_min) / (ly_max - ly_min)

    c.set_fill(0.99, 0.995, 1.0)
    c.set_stroke(0.2, 0.2, 0.2, 0.9)
    c.rect(x0, y0, pw, ph, fill=True, stroke=True)

    # Goldilocks green band [0.02, 0.10]
    c.set_fill(0.86, 0.96, 0.89)
    c.rect(mx1(0.02), y0 + 0.5, mx1(0.10) - mx1(0.02), ph - 1.0, fill=True, stroke=False)
    c.set_fill(0.12, 0.42, 0.22)
    c.text(mx1(0.045), y0 + ph - 12, "Goldilocks", size=7.2, bold=True, align="center")
    c.text(mx1(0.045), y0 + ph - 21, "Window", size=7.2, bold=True, align="center")

    c.set_stroke(0.84, 0.86, 0.89, 0.5)
    c.set_dash("2 2")
    for p in (-3, -2, -1, 0):
        gx = mx1(10**p)
        c.line(gx, y0, gx, y0 + ph)
        c.set_fill(0.15, 0.15, 0.15)
        c.text(gx, y0 - 12, f"10^{p}", size=7.5, align="center")
    for p in (2, 3):
        gy = my1(10**p)
        c.line(x0, gy, x0 + pw, gy)
        c.set_fill(0.15, 0.15, 0.15)
        c.text(x0 - 5, gy - 2.5, f"10^{p}", size=7.5, align="right")
    c.set_fill(0.15, 0.15, 0.15)
    c.text(x0 - 5, my1(33.0) - 2.5, "33", size=7.2, align="right")

    # Quantum limit line R_Q = 33.02
    c.set_stroke(0.18, 0.52, 0.35, 1.2)
    c.set_dash("3 2")
    c.line(x0, my1(33.02), x0 + pw, my1(33.02))
    c.set_fill(0.12, 0.45, 0.25)
    c.text(x0 + 6, my1(33.02) - 9, "2D Quantum Limit R_Q = 33.0 Ohm*um", size=6.8)

    # Sweep curve
    dos_grid = np.logspace(-3.2, 0.35, 180)
    pts_tot, pts_vdw = [], []
    for dv in dos_grid:
        probe = ContactMaterial("p", "intermetallic_sm", 78, 4.30, 800.0, 2.8, float(dv),
                                6.0, 1.0, 0.05, 3.05, 3.05, True, 0.8e6)
        rp = solve_so_kna_interface(probe, mos2, mode="vdw")
        rcp = compute_contact_resistance_ohm_um(rp, probe, mos2, carrier="n")
        pts_tot.append((mx1(float(dv)), my1(rcp["r_c_ohm_um"])))
        pts_vdw.append((mx1(float(dv)), my1(rcp["r_vdw_ohm_um"])))

    c.set_stroke(0.48, 0.52, 0.58, 1.2)
    c.set_dash("4 2")
    c.polyline(pts_vdw)
    c.set_stroke(0.10, 0.21, 0.36, 2.1)
    c.set_dash("")
    c.polyline(pts_tot)

    # Real materials overlay (auto-labeled from unified zero-switch audit!)
    marks = [
        ("Bi",   (0.18, 0.52, 0.35), (6, 8)),
        ("Sb",   (0.17, 0.42, 0.69), (6, -12)),
        ("TaAs", (0.50, 0.35, 0.84), (-40, -11)),
        ("WTe2", (0.84, 0.62, 0.18), (7, 5)),
        ("In",   (0.86, 0.42, 0.13), (6, -6)),
        ("Ag",   (0.77, 0.19, 0.19), (-42, 6)),
    ]
    for name, col, (dx, dy) in marks:
        rr = row_map[name]
        lbl = f"{name} ({rr['mos2_rc']:.0f})"
        px, py = mx1(rr["dos_ef"]), my1(rr["mos2_rc"])
        c.set_fill(*col)
        c.set_stroke(0.1, 0.1, 0.1, 0.7)
        c.circle(px, py, 3.4, fill=True, stroke=True)
        c.set_fill(*col)
        c.text(px + dx, py + dy, lbl, size=7.0, bold=True)

    c.set_stroke(0.2, 0.2, 0.2, 0.9)
    c.rect(x0, y0, pw, ph, fill=False, stroke=True)
    c.set_fill(0.05, 0.05, 0.05)
    c.text(x0 + pw / 2, y0 + ph + 10, "(a) Relativistic Semimetal Goldilocks Window", size=9.2, bold=True, align="center")
    c.text(x0 + pw / 2, y0 - 27, "Frontier Metal DOS rho_M(E_F) [states/(eV*atom)]", size=8.2, align="center")
    c.text(x0 - 34, y0 + ph / 2 - 42, "Contact Resistance R_c (Ohm*um)", size=8.2, rotate=90)

    # --- Panel (b): BEOL Thermal-Budget vs R_c Pareto Map ---
    x2, y2, pw2, ph2 = 392.0, 44.0, 270.0, 198.0
    t_min, t_max = 80.0, 2500.0
    ly2_min, ly2_max = 1.30, 5.15  # 20 to 1.4e5

    def mx2(tm):
        return x2 + pw2 * (tm - t_min) / (t_max - t_min)

    def my2(rc):
        lrc = max(ly2_min, min(ly2_max, math.log10(max(rc, 20.0))))
        return y2 + ph2 * (lrc - ly2_min) / (ly2_max - ly2_min)

    c.set_fill(0.99, 0.995, 1.0)
    c.set_stroke(0.2, 0.2, 0.2, 0.9)
    c.rect(x2, y2, pw2, ph2, fill=True, stroke=True)

    # BEOL target zone (T_m >= 450 C, R_c <= 200 Ohm*um)
    bx1, bx2 = mx2(450.0), x2 + pw2 - 0.5
    by1, by2 = y2 + 0.5, my2(200.0)
    c.set_fill(0.86, 0.96, 0.89)
    c.rect(bx1, by1, bx2 - bx1, by2 - by1, fill=True, stroke=False)
    c.set_fill(0.10, 0.38, 0.20)
    c.text(mx2(1850.0), my2(48.0), "BEOL-Stable", size=7.6, bold=True, align="center")
    c.text(mx2(1850.0), my2(30.0), "CMOS Zone", size=7.6, bold=True, align="center")

    # Grid
    c.set_stroke(0.84, 0.86, 0.89, 0.5)
    c.set_dash("2 2")
    for tv in (500, 1000, 1500, 2000):
        gx = mx2(tv)
        c.line(gx, y2, gx, y2 + ph2)
        c.set_fill(0.15, 0.15, 0.15)
        c.text(gx, y2 - 12, f"{tv}", size=7.5, align="center")
    for p in (2, 3, 4, 5):
        gy = my2(10**p)
        c.line(x2, gy, x2 + pw2, gy)
        c.set_fill(0.15, 0.15, 0.15)
        c.text(x2 - 5, gy - 2.5, f"10^{p}", size=7.5, align="right")

    # Threshold lines
    c.set_stroke(0.77, 0.19, 0.19, 1.3)
    c.set_dash("4 2")
    c.line(mx2(450.0), y2, mx2(450.0), y2 + ph2)
    c.set_fill(0.77, 0.19, 0.19)
    c.text(mx2(450.0) + 4, y2 + ph2 - 11, "BEOL 450 C", size=7.0, bold=True)

    c.set_stroke(0.18, 0.52, 0.35, 1.1)
    c.line(x2, my2(200.0), x2 + pw2, my2(200.0))

    c.set_dash("")
    n_pts = [
        ("In", (5, -2)), ("Bi", (5, 4)), ("Sb", (-16, -12)), ("t-PtBi2", (5, 4)),
        ("WTe2", (-30, 7)), ("TaAs", (-10, -12)), ("NbP", (6, 4)),
        ("Ag", (6, -3)), ("Ti", (-18, -11)), ("Ru", (-18, -11)),
    ]
    p_pts = [
        ("Sb2Te3", (5, 5)), ("1T-PtTe2", (-38, 7)), ("PtSb2", (6, -4)),
        ("IrTe2", (6, 6)), ("1T-PdTe2", (6, -2)), ("Pt", (-14, -11)),
    ]
    for name, (dx, dy) in n_pts:
        rr = row_map[name]
        rc_v = min(rr["mos2_rc"], 9.5e4)
        px, py = mx2(rr["t_melt_C"]), my2(rc_v)
        c.set_fill(0.17, 0.42, 0.69)
        c.set_stroke(0.05, 0.15, 0.35, 0.6)
        c.circle(px, py, 3.2, fill=True, stroke=True)
        c.set_fill(0.10, 0.25, 0.48)
        c.text(px + dx, py + dy, name, size=6.7)

    for name, (dx, dy) in p_pts:
        rr = row_map[name]
        rc_v = min(rr["wse2_rc"], 9.5e4)
        px, py = mx2(rr["t_melt_C"]), my2(rc_v)
        c.set_fill(0.72, 0.20, 0.50)
        c.set_stroke(0.35, 0.05, 0.25, 0.6)
        c.rect(px - 2.9, py - 2.9, 5.8, 5.8, fill=True, stroke=True)
        c.set_fill(0.58, 0.12, 0.38)
        c.text(px + dx, py + dy, name, size=6.7)

    # Legend in middle right
    lx2, ly2 = x2 + 168, y2 + 95
    c.set_fill(1.0, 1.0, 1.0)
    c.set_stroke(0.7, 0.7, 0.7, 0.7)
    c.rect(lx2, ly2, 94, 34, fill=True, stroke=True)
    c.set_fill(0.17, 0.42, 0.69); c.set_stroke(0.05, 0.15, 0.35, 0.6)
    c.circle(lx2 + 10, ly2 + 24, 3.0, fill=True, stroke=True)
    c.set_fill(0.1, 0.1, 0.1); c.text(lx2 + 18, ly2 + 21.5, "n-FET (MoS2)", size=7.0)
    c.set_fill(0.72, 0.20, 0.50); c.set_stroke(0.35, 0.05, 0.25, 0.6)
    c.rect(lx2 + 7.2, ly2 + 6.5, 5.6, 5.6, fill=True, stroke=True)
    c.set_fill(0.1, 0.1, 0.1); c.text(lx2 + 18, ly2 + 7.0, "p-FET (WSe2)", size=7.0)

    c.set_stroke(0.2, 0.2, 0.2, 0.9)
    c.rect(x2, y2, pw2, ph2, fill=False, stroke=True)
    c.set_fill(0.05, 0.05, 0.05)
    c.text(x2 + pw2 / 2, y2 + ph2 + 10, "(b) BEOL Thermal-Budget vs. Contact Resistance", size=9.2, bold=True, align="center")
    c.text(x2 + pw2 / 2, y2 - 27, "Melting / Decomposition Temperature T_m (C)", size=8.2, align="center")
    c.text(x2 - 36, y2 + ph2 / 2 - 42, "Contact Resistance R_c (Ohm*um)", size=8.2, rotate=90)

    out = OUT_DIR / "fig2_landauer_goldilocks_and_beol_pareto.pdf"
    c.save(out)
    print("Wrote", out)


def make_fig3(audit):
    W, H = 680.0, 278.0
    c = PDFCanvas(W, H)
    row_map = {r["name"]: r for r in audit["screen_table"]}

    # --- Panel (a): Horizontal Bar Chart of n-MoS2 vs p-WSe2 Schottky Barriers ---
    x0, y0, pw, ph = 66.0, 44.0, 256.0, 198.0
    sel = ["Bi", "Sb", "t-PtBi2", "WTe2", "TaAs", "NbP", "Sb2Te3", "1T-PtTe2", "PtSb2", "IrTe2", "Ti", "Pt"]
    b_max = 1220.0

    def mx1(b):
        return x0 + pw * min(b, b_max) / b_max

    c.set_fill(0.99, 0.995, 1.0)
    c.set_stroke(0.2, 0.2, 0.2, 0.9)
    c.rect(x0, y0, pw, ph, fill=True, stroke=True)

    c.set_stroke(0.84, 0.86, 0.89, 0.5)
    c.set_dash("2 2")
    for bv in (0, 200, 400, 600, 800, 1000, 1200):
        gx = mx1(bv)
        c.line(gx, y0, gx, y0 + ph)
        c.set_fill(0.15, 0.15, 0.15)
        c.text(gx, y0 - 12, f"{bv}", size=7.2, align="center")

    c.set_stroke(0.18, 0.52, 0.35, 1.2)
    c.set_dash("3 2")
    c.line(mx1(100.0), y0, mx1(100.0), y0 + ph)

    c.set_dash("")
    step = ph / (len(sel) + 0.6)
    bar_h = step * 0.34
    for idx, name in enumerate(sel):
        cy = y0 + ph - (idx + 0.8) * step
        bn = row_map[name]["mos2_phi_bn_meV"]
        bp = row_map[name]["wse2_phi_bp_meV"]
        c.set_fill(0.17, 0.42, 0.69)
        c.rect(x0 + 0.5, cy + 0.5, max(1.0, mx1(bn) - x0 - 0.5), bar_h, fill=True, stroke=False)
        c.set_fill(0.72, 0.20, 0.50)
        c.rect(x0 + 0.5, cy - bar_h - 0.5, max(1.0, mx1(bp) - x0 - 0.5), bar_h, fill=True, stroke=False)
        c.set_fill(0.10, 0.10, 0.10)
        c.text(x0 - 5, cy - 2.5, name, size=7.3, bold=(name in ("Sb", "TaAs", "NbP", "Sb2Te3", "1T-PtTe2", "PtSb2")), align="right")

    # Legend in lower right
    lx1, ly1 = x0 + 132, y0 + 8
    c.set_fill(1.0, 1.0, 1.0)
    c.set_stroke(0.7, 0.7, 0.7, 0.7)
    c.rect(lx1, ly1, 118, 36, fill=True, stroke=True)
    c.set_fill(0.17, 0.42, 0.69); c.rect(lx1 + 6, ly1 + 23, 12, 6, fill=True, stroke=False)
    c.set_fill(0.1, 0.1, 0.1); c.text(lx1 + 22, ly1 + 23.5, "n-MoS2 Phi_Bn (meV)", size=6.8)
    c.set_fill(0.72, 0.20, 0.50); c.rect(lx1 + 6, ly1 + 10, 12, 6, fill=True, stroke=False)
    c.set_fill(0.1, 0.1, 0.1); c.text(lx1 + 22, ly1 + 10.5, "p-WSe2 Phi_Bp (meV)", size=6.8)

    c.set_stroke(0.2, 0.2, 0.2, 0.9)
    c.rect(x0, y0, pw, ph, fill=False, stroke=True)
    c.set_fill(0.05, 0.05, 0.05)
    c.text(x0 + pw / 2, y0 + ph + 10, "(a) Complementary n-MoS2 / p-WSe2 Barriers", size=9.2, bold=True, align="center")
    c.text(x0 + pw / 2, y0 - 27, "Schottky Barrier Height (meV)", size=8.2, align="center")

    # --- Panel (b): Sub-10 nm Interconnect Resistivity rho(w) ---
    x2, y2, pw2, ph2 = 392.0, 44.0, 270.0, 198.0
    w_min, w_max = 3.5, 40.0
    ly_min, ly_max = 0.40, 2.65  # 2.5 to 447 uOhm*cm

    def mx2(w):
        return x2 + pw2 * (w - w_min) / (w_max - w_min)

    def my2(r):
        lr = max(ly_min, min(ly_max, math.log10(max(r, 1.0))))
        return y2 + ph2 * (lr - ly_min) / (ly_max - ly_min)

    c.set_fill(0.99, 0.995, 1.0)
    c.set_stroke(0.2, 0.2, 0.2, 0.9)
    c.rect(x2, y2, pw2, ph2, fill=True, stroke=True)

    # Sub-10 nm shading
    c.set_fill(1.0, 0.94, 0.94)
    c.rect(x2 + 0.5, y2 + 0.5, mx2(10.0) - x2 - 0.5, ph2 - 1.0, fill=True, stroke=False)
    c.set_fill(0.65, 0.15, 0.15)
    c.text(mx2(6.8), y2 + ph2 - 14, "Sub-10 nm", size=7.0, bold=True, align="center")
    c.text(mx2(6.8), y2 + ph2 - 23, "GAA / M0", size=7.0, bold=True, align="center")

    c.set_stroke(0.84, 0.86, 0.89, 0.5)
    c.set_dash("2 2")
    for wv in (5, 10, 15, 20, 30, 40):
        gx = mx2(wv)
        c.line(gx, y2, gx, y2 + ph2)
        c.set_fill(0.15, 0.15, 0.15)
        c.text(gx, y2 - 12, f"{wv}", size=7.5, align="center")
    for rv in (5, 10, 20, 50, 100, 200):
        gy = my2(rv)
        c.line(x2, gy, x2 + pw2, gy)
        c.set_fill(0.15, 0.15, 0.15)
        c.text(x2 - 5, gy - 2.5, f"{rv}", size=7.5, align="right")

    widths = np.linspace(3.6, 40.0, 180)
    ic_styles = [
        ("Cu",         (0.77, 0.19, 0.19), "",        2.2, "Cu (1.5 nm TaN)"),
        ("NbP (poly)", (0.55, 0.32, 0.12), "2 2",     1.6, "NbP poly (p=0)"),
        ("Mo",         (0.86, 0.42, 0.13), "5 2",     1.6, "Mo (barrierless)"),
        ("Ru",         (0.17, 0.42, 0.69), "",        1.9, "Ru (barrierless)"),
        ("Ir",         (0.50, 0.35, 0.84), "6 2 2 2", 1.7, "Ir (barrierless)"),
        ("Rh",         (0.19, 0.59, 0.58), "4 2",     1.7, "Rh (barrierless)"),
        ("NbP (epi)",  (0.18, 0.52, 0.35), "",        2.2, "NbP epi (upper bd)"),
    ]
    for name, col, dash, lw, lbl in ic_styles:
        met = next(x for x in INTERCONNECT_METALS if x.name == name)
        bar = 1.5 if name == "Cu" else 0.0
        rho = interconnect_resistivity_uOhm_cm(met, widths, aspect_ratio=2.0, barrier_nm=bar)
        pts = [(mx2(float(wi)), my2(float(ri))) for wi, ri in zip(widths, rho)]
        c.set_stroke(*col, lw)
        c.set_dash(dash)
        c.polyline(pts)

    # Legend in upper right of Panel (b)
    c.set_dash("")
    lx2, ly2 = x2 + 144, y2 + 104
    c.set_fill(1.0, 1.0, 1.0)
    c.set_stroke(0.7, 0.7, 0.7, 0.7)
    c.rect(lx2, ly2, 120, 88, fill=True, stroke=True)
    for idx, (name, col, dash, lw, lbl) in enumerate(ic_styles):
        yy = ly2 + 78 - idx * 11.8
        c.set_stroke(*col, lw)
        c.set_dash(dash)
        c.line(lx2 + 5, yy, lx2 + 22, yy)
        c.set_fill(0.1, 0.1, 0.1)
        c.text(lx2 + 26, yy - 2.3, lbl, size=6.6, bold=(name in ("Cu", "Rh", "NbP (epi)", "NbP (poly)")))

    c.set_dash("")
    c.set_stroke(0.2, 0.2, 0.2, 0.9)
    c.rect(x2, y2, pw2, ph2, fill=False, stroke=True)
    c.set_fill(0.05, 0.05, 0.05)
    c.text(x2 + pw2 / 2, y2 + ph2 + 10, "(b) Sub-10 nm BEOL Interconnect Scaling vs. Cu", size=9.2, bold=True, align="center")
    c.text(x2 + pw2 / 2, y2 - 27, "Interconnect Trench Width w (nm, AR = 2)", size=8.2, align="center")
    c.text(x2 - 36, y2 + ph2 / 2 - 44, "Line Resistivity rho(w) (uOhm*cm)", size=8.2, rotate=90)

    out = OUT_DIR / "fig3_cmos_n_p_matrix_and_sub10nm_interconnects.pdf"
    c.save(out)
    print("Wrote", out)


def make_fig4(audit_v2):
    W, H = 680.0, 278.0
    c = PDFCanvas(W, H)
    btab = {(b["liner"], b["backing"]): b for b in audit_v2["bilayer_table"]}

    # --- Panel (a): Finite-L_c (12 nm) Optimal Bilayer Liner Thickness R_c(t_liner) ---
    x0, y0, pw, ph = 54.0, 44.0, 268.0, 198.0
    t_min, t_max = 0.3, 9.5
    ly_min, ly_max = 1.90, 4.35  # 80 to 22,000 Ohm*um

    def mx1(t):
        return x0 + pw * (t - t_min) / (t_max - t_min)

    def my1(rc):
        lrc = max(ly_min, min(ly_max, math.log10(max(rc, 50.0))))
        return y0 + ph * (lrc - ly_min) / (ly_max - ly_min)

    c.set_fill(0.99, 0.995, 1.0)
    c.set_stroke(0.2, 0.2, 0.2, 0.9)
    c.rect(x0, y0, pw, ph, fill=True, stroke=True)

    # Optimal 2-5 nm fab bilayer band
    c.set_fill(0.86, 0.96, 0.89)
    c.rect(mx1(2.2), y0 + 0.5, mx1(4.6) - mx1(2.2), ph - 1.0, fill=True, stroke=False)
    c.set_fill(0.10, 0.40, 0.20)
    c.text(mx1(3.4), y0 + ph - 12, "Optimal 2-5 nm", size=7.0, bold=True, align="center")
    c.text(mx1(3.4), y0 + ph - 21, "Bilayer Window", size=7.0, bold=True, align="center")

    # Ru bleed-through shading (< 1.5 nm)
    c.set_fill(1.0, 0.93, 0.93)
    c.rect(x0 + 0.5, y0 + 0.5, mx1(1.5) - x0 - 0.5, ph - 1.0, fill=True, stroke=False)
    c.set_fill(0.68, 0.14, 0.14)
    c.text(mx1(0.9), y0 + 18, "Ru 4d", size=6.6, bold=True, align="center")
    c.text(mx1(0.9), y0 + 9, "bleed", size=6.6, bold=True, align="center")

    # Trench pinch-off line at t = L_c / 2 = 6 nm
    c.set_stroke(0.75, 0.25, 0.25, 1.0)
    c.set_dash("3 2")
    c.line(mx1(6.0), y0, mx1(6.0), y0 + ph)
    c.set_fill(0.68, 0.14, 0.14)
    c.text(mx1(6.0) + 3, y0 + ph - 12, "Pinch-off (L_c/2)", size=6.6)

    c.set_stroke(0.84, 0.86, 0.89, 0.5)
    c.set_dash("2 2")
    for tv in (1, 2, 3, 4, 5, 6, 7, 8, 9):
        gx = mx1(tv)
        c.line(gx, y0, gx, y0 + ph)
        c.set_fill(0.15, 0.15, 0.15)
        c.text(gx, y0 - 12, f"{tv}", size=7.4, align="center")
    for p in (2, 3, 4):
        gy = my1(10**p)
        c.line(x0, gy, x0 + pw, gy)
        c.set_fill(0.15, 0.15, 0.15)
        c.text(x0 - 5, gy - 2.5, f"10^{p}", size=7.4, align="right")

    stacks = [
        (("Sb", "Ru"),           (0.17, 0.42, 0.69), "",        2.1, f"Ru/Sb (MoS2, {btab[('Sb','Ru')]['t_opt_nm']:.2f} nm)"),
        (("Bi0.20Sb0.80", "Ru"), (0.19, 0.59, 0.58), "4 2",     1.7, f"Ru/Bi0.2Sb0.8 ({btab[('Bi0.20Sb0.80','Ru')]['t_opt_nm']:.2f} nm)"),
        (("Sb2Te3", "Ru"),       (0.72, 0.20, 0.50), "",        1.9, f"Ru/Sb2Te3 ({btab[('Sb2Te3','Ru')]['t_opt_nm']:.2f} nm)"),
        (("1T-PtTe2", "Ru"),     (0.50, 0.35, 0.84), "6 2 2 2", 1.8, f"Ru/1T-PtTe2 ({btab[('1T-PtTe2','Ru')]['t_opt_nm']:.2f} nm)"),
        (("PtSb2", "Ru"),        (0.86, 0.42, 0.13), "3 2",     1.7, f"Ru/PtSb2 ({btab[('PtSb2','Ru')]['t_opt_nm']:.2f} nm)"),
    ]
    for key, col, dash, lw, lbl in stacks:
        b = btab[key]
        ts = b["t_grid"]
        rcs = b["rc_grid"]
        pts = [(mx1(t), my1(rc)) for t, rc in zip(ts, rcs) if t_min <= t <= t_max]
        c.set_stroke(*col, lw)
        c.set_dash(dash)
        c.polyline(pts)
        # Mark optimal point
        c.set_dash("")
        c.set_fill(*col)
        c.set_stroke(0.1, 0.1, 0.1, 0.7)
        c.circle(mx1(b["t_opt_nm"]), my1(b["r_c_opt_ohm_um"]), 3.2, fill=True, stroke=True)

    # Legend in upper right of Panel (a)
    lx1, ly1 = x0 + 132, y0 + 114
    c.set_fill(1.0, 1.0, 1.0)
    c.set_stroke(0.7, 0.7, 0.7, 0.7)
    c.rect(lx1, ly1, 132, 66, fill=True, stroke=True)
    for idx, (key, col, dash, lw, lbl) in enumerate(stacks):
        yy = ly1 + 56 - idx * 12.2
        c.set_stroke(*col, lw)
        c.set_dash(dash)
        c.line(lx1 + 5, yy, lx1 + 20, yy)
        c.set_fill(0.1, 0.1, 0.1)
        c.text(lx1 + 24, yy - 2.3, lbl, size=6.4, bold=(key[0] in ("Sb", "1T-PtTe2")))

    c.set_dash("")
    c.set_stroke(0.2, 0.2, 0.2, 0.9)
    c.rect(x0, y0, pw, ph, fill=False, stroke=True)
    c.set_fill(0.05, 0.05, 0.05)
    c.text(x0 + pw / 2, y0 + ph + 10, "(a) Optimal Bilayer Liner Thickness at L_c = 12 nm", size=9.0, bold=True, align="center")
    c.text(x0 + pw / 2, y0 - 27, "Semimetal / Intermetallic Liner Thickness t_liner (nm)", size=8.1, align="center")
    c.text(x0 - 36, y0 + ph / 2 - 46, "Total R_c at L_c=12 nm (Ohm*um)", size=8.1, rotate=90)

    # --- Panel (b): Parameterized TB-NEGF Bi_{1-x}Sb_x Alloy Sweep + BEOL Solidus ---
    x2, y2, pw2, ph2 = 392.0, 44.0, 270.0, 198.0
    ly2_min, ly2_max = 1.90, 3.55  # 80 to 3550 Ohm*um

    def mx2(xv):
        return x2 + pw2 * xv

    def my2(rc):
        lrc = max(ly2_min, min(ly2_max, math.log10(max(rc, 50.0))))
        return y2 + ph2 * (lrc - ly2_min) / (ly2_max - ly2_min)

    def my2_t(tc):
        return y2 + ph2 * (tc - 220.0) / (680.0 - 220.0)

    c.set_fill(0.99, 0.995, 1.0)
    c.set_stroke(0.2, 0.2, 0.2, 0.9)
    c.rect(x2, y2, pw2, ph2, fill=True, stroke=True)

    # BEOL-stable solidus zone x >= 0.65 (T_sol >= 450 C)
    c.set_fill(0.86, 0.96, 0.89)
    c.rect(mx2(0.65), y2 + 0.5, x2 + pw2 - mx2(0.65) - 0.5, ph2 - 1.0, fill=True, stroke=False)
    c.set_fill(0.10, 0.38, 0.20)
    c.text(mx2(0.825), y2 + ph2 - 12, "BEOL >= 450 C", size=7.0, bold=True, align="center")

    # Topological Insulator bulk-gap window x in [0.07, 0.22] (Hsieh+08)
    c.set_fill(1.0, 0.94, 0.86)
    c.rect(mx2(0.07), y2 + 0.5, mx2(0.22) - mx2(0.07), ph2 - 1.0, fill=True, stroke=False)
    c.set_fill(0.68, 0.32, 0.05)
    c.text(mx2(0.145), y2 + 12, "3D TI", size=6.8, bold=True, align="center")
    c.text(mx2(0.145), y2 + 4, "gap", size=6.8, bold=True, align="center")

    c.set_stroke(0.84, 0.86, 0.89, 0.5)
    c.set_dash("2 2")
    for xv in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        gx = mx2(xv)
        c.line(gx, y2, gx, y2 + ph2)
        c.set_fill(0.15, 0.15, 0.15)
        c.text(gx, y2 - 12, f"{xv:.1f}", size=7.4, align="center")
    for rv in (100, 200, 500, 1000, 2500):
        gy = my2(rv)
        c.line(x2, gy, x2 + pw2, gy)
        c.set_fill(0.15, 0.15, 0.15)
        c.text(x2 - 5, gy - 2.5, f"{rv}", size=7.4, align="right")

    bs = audit_v2["bi_sb_sweep"]
    # Plot R_c(12 nm) from TB-NEGF + TLM (navy solid)
    pts_rc = [(mx2(r["x_sb"]), my2(r["r_c_12nm_ohm_um"])) for r in bs]
    c.set_dash("")
    c.set_stroke(0.10, 0.21, 0.36, 2.1)
    c.polyline(pts_rc)
    for r in bs:
        px, py = mx2(r["x_sb"]), my2(r["r_c_12nm_ohm_um"])
        c.set_fill(0.18, 0.52, 0.35) if r["beol_ok"] else c.set_fill(0.77, 0.19, 0.19)
        c.set_stroke(0.1, 0.1, 0.1, 0.6)
        c.circle(px, py, 3.0, fill=True, stroke=True)

    # Overlay solidus temperature T_sol(x) curve (dashed red, scaled to right axis 220-680 C)
    pts_t = [(mx2(r["x_sb"]), my2_t(r["t_solidus_C"])) for r in bs]
    c.set_stroke(0.77, 0.19, 0.19, 1.4)
    c.set_dash("4 2")
    c.polyline(pts_t)
    c.set_fill(0.77, 0.19, 0.19)
    c.text(mx2(0.45), my2_t(390) - 9, "T_sol(x) -> 631 C", size=6.8, bold=True)

    # Callout box noting RuSb2 honest TB-NEGF disqualification
    c.set_dash("")
    c.set_fill(1.0, 1.0, 1.0)
    c.set_stroke(0.65, 0.65, 0.65, 0.7)
    c.rect(x2 + 64, y2 + 12, 134, 34, fill=True, stroke=True)
    c.set_fill(0.12, 0.12, 0.12)
    c.text(x2 + 70, y2 + 34, "TB-NEGF 8L rho_c (Ohm*cm^2):", size=6.4, bold=True)
    c.text(x2 + 70, y2 + 24, "Sb 8.0e-9 | PtSb2 9.4e-9", size=6.3)
    c.set_fill(0.72, 0.12, 0.12)
    c.text(x2 + 70, y2 + 15, "RuSb2 2.5e-2 (0.28 eV gap!)", size=6.3, bold=True)

    c.set_stroke(0.2, 0.2, 0.2, 0.9)
    c.rect(x2, y2, pw2, ph2, fill=False, stroke=True)
    c.set_fill(0.05, 0.05, 0.05)
    c.text(x2 + pw2 / 2, y2 + ph2 + 10, "(b) TB-NEGF Bi_{1-x}Sb_x Sweep & RuSb2 Audit", size=9.0, bold=True, align="center")
    c.text(x2 + pw2 / 2, y2 - 27, "Antimony Alloy Fraction x in Bi_{1-x}Sb_x", size=8.1, align="center")
    c.text(x2 - 36, y2 + ph2 / 2 - 42, "TB-NEGF R_c at 12 nm (Ohm*um)", size=8.1, rotate=90)

    out = OUT_DIR / "fig4_finite_lc_bilayer_and_tb_negf.pdf"
    c.save(out)
    print("Wrote", out)


if __name__ == "__main__":
    audit = run_full_audit()
    make_fig1(audit)
    make_fig2(audit)
    make_fig3(audit)
    audit_v2 = run_full_v2_fab_audit(n_k=10)
    make_fig4(audit_v2)
    print("All 4 Paper XII vector PDF figures generated cleanly.")
