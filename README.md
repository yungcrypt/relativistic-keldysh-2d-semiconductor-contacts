# Relativistic Spin–Orbit Keldysh Theory of Two-Dimensional Semiconductor Contacts and Sub-10 nm Interconnects (Paper XII)

**Author:** Peyton Randolph Barrett (`p@eftc.us`, Independent Theoretical Physics Research)

## Overview
This repository contains the self-contained numerical solver, verification suite (`14/14` passing tests), figure-generation scripts, and LaTeX manuscript for **Paper XII**, applying our **Relativistic Spin–Orbit Keldysh–Newns–Anderson (SO-KNA)** formalism and **Co-Arising Scaling Law** ($S = [1 + x_{\rm pin}^2]^{-1}$) to two critical bottlenecks in post-silicon semiconductor scaling:
1. **Fermi-Level Pinning & BEOL-Stable ($T_m \ge 450\,^\circ\mathrm{C}$) Complementary 2D CMOS Contacts:** Unifies evaporated 3D metals ($S_{\rm evap} = 0.073$, Das et al. RMSE $= 47.2\;\mathrm{meV}$), transferred van der Waals metals ($S_{\rm vdW} = 0.947$ vs. Liu et al. $0.96$), and relativistic semimetals ($\mathrm{Bi}$ $106.3\;\Omega\cdot\mu\mathrm{m}$ vs. Shen et al. $123$; $\mathrm{Sb}$ $36.7\;\Omega\cdot\mu\mathrm{m}$ vs. Li et al. $42$), derives the **Relativistic Semimetal Goldilocks Minimum** ($\rho_{\rm opt} = 0.041\;\mathrm{states/(eV\cdot atom)}$), and screens 26 contact materials across monolayer $\mathrm{MoS}_2$, $\mathrm{WS}_2$, and $\mathrm{WSe}_2$ to identify BEOL-stable $n$-FET (`TaAs`, `Sb`, `1T'-WTe2`, `t-PtBi2`, `NbP`) and $p$-FET (`Sb2Te3`, `1T-PtTe2`, `PtSb2`, `IrTe2`) winners.
2. **Sub-10 nm BEOL Interconnect Scaling:** Quantifies Fuchs–Sondheimer + Mayadas–Shatzkes trench resistivity $\rho(w)$ down to $w = 5\;\mathrm{nm}$, mapping exact barrierless crossover widths against copper with a $1.5\;\mathrm{nm}$ TaN diffusion liner (`Ru`, `Mo`, `Rh`, `Ir`, and topological `NbP`).

## Quick Start
```bash
python3 src/so_kna_2d_contacts.py --test
python3 src/so_kna_2d_contacts.py --export-json results/so_kna_audit.json
python3 scripts/generate_figures.py
```

## Repository Layout
- `src/so_kna_2d_contacts.py` — Standalone SO-KNA Keldysh pinning, Landauer–Keldysh $R_c$, 26-material CMOS/BEOL screener, sub-10 nm interconnect engine, and 14-test verification suite.
- `scripts/generate_figures.py` — Generates all three vector PDF figures in `paper/`.
- `results/so_kna_audit.json` — Exported numerical benchmark and screening ledger.
- `paper/Paper12_Relativistic_Keldysh_2D_Semiconductor_Contacts.pdf` — Compiled manuscript (`main.tex`, `references.bib`).
