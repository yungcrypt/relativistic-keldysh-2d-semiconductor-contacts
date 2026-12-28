# Relativistic Spin–Orbit Keldysh Theory, Finite-$L_c$ Bilayer TLM, and First-Principles TB-NEGF Slab Audit of 2D Semiconductor Contacts (Paper XII)

**Author:** Peyton Randolph Barrett (`p@eftc.us`, Independent Theoretical Physics Research)

## Overview
This repository contains the self-contained numerical solvers, **26-test verification suite** (`14/14` SO-KNA/interconnect + `8/8` TB-NEGF/bilayer TLM + `4/4` zero-switch blind hold-out audit), pure-Python vector PDF figure generator, and LaTeX manuscript for **Paper XII**:
1. **Relativistic SO-KNA Pinning & Goldilocks Window (`src/so_kna_2d_contacts.py`):** Exact Co-Arising pinning identity $S = [1 + x_{\rm pin}^2]^{-1}$ unifying evaporated 3D metals ($S_{\rm evap} = 0.073$, Das et al. RMSE $= 47.2\;\mathrm{meV}$), transferred vdW metals ($S_{\rm vdW} = 0.947$ vs. Liu et al. $0.96$), and relativistic semimetals ($\mathrm{Bi}$ $106.3$ vs. Shen et al. $123$; $\mathrm{Sb}$ $36.7$ vs. Li et al. $42\;\Omega\cdot\mu\mathrm{m}$), plus 26-material BEOL ($T_m \ge 450\,^\circ\mathrm{C}$) CMOS screening and sub-10 nm interconnect crossover vs. liner-constrained Cu.
2. **Strict Zero-Switch Blind Hold-Out Audit (`src/blind_holdout_audit.py`):** Removes all class-specific dipole switches, fits only 4 universal parameters strictly on $\mathrm{MoS}_2$ alone, freezes them permanently, and predicts 20 unseen published barriers across 4 held-out TMDs ($\mathrm{WS}_2$, $\mathrm{WSe}_2$, $\mathrm{MoSe}_2$, $\mathrm{MoTe}_2$) to **$156.1\;\mathrm{meV}$ RMSE** ($129.8\;\mathrm{meV}$ MAE, $r = 0.898$ — beating Schottky–Mott $475.8\;\mathrm{meV}$ by $3.05\times$ and Bardeen CNL $358.2\;\mathrm{meV}$ by $2.29\times$).
3. **First-Principles $\vec{k}_\parallel$-Resolved 6-Band Spin–Orbit TB-NEGF Slab Solver (`src/tb_negf_slab.py`):** Couples an exact Sancho–Rubio semi-infinite $\mathrm{Ru}/\mathrm{Mo}$ backing lead to explicit $N_L$-layer 6-band spin–orbit liners ($\mathrm{Bi}_{1-x}\mathrm{Sb}_x$, $\mathrm{PtSb}_2$, $1T\text{-}\mathrm{PtTe}_2$, $\mathrm{Sb}_2\mathrm{Te}_3$, $\mathrm{RuSb}_2$) atop the exact Liu et al. (*PRB* 88, 085433, 2013) 6-band $\mathrm{MoS}_2/\mathrm{WSe}_2$ Hamiltonian—verifying $\mathrm{PtSb}_2$ ($9.42\times 10^{-9}\;\Omega\cdot\mathrm{cm}^2$), capturing the Hsieh et al. $x \approx 0.10$ TI gap spike in $\mathrm{Bi}_{1-x}\mathrm{Sb}_x$, and disqualifying orthorhombic $\mathrm{RuSb}_2$ ($0.28\;\mathrm{eV}$ marcasite gap, $3.16\times 10^6\times$ higher 8L $\rho_c^{\rm NEGF}$).
4. **Finite Contact-Length ($L_c = 10\text{--}15\;\mathrm{nm}$) Bilayer TLM & Current-Crowding Optimizer (`src/finite_lc_bilayer_tlm.py`):** Determines the exact optimal $2.8\text{--}3.8\;\mathrm{nm}$ bilayer liner thicknesses under $\mathrm{Ru}/\mathrm{Mo}$ trench fill (`Ru/Sb` $2.90\;\mathrm{nm}$, `Ru/Bi0.20Sb0.80` $2.95\;\mathrm{nm}$, `Ru/PtSb2` $3.45\;\mathrm{nm}$, `Ru/1T-PtTe2` $3.80\;\mathrm{nm}$, `Ru/Sb2Te3` $3.80\;\mathrm{nm}$).

## Quick Start
```bash
python3 src/so_kna_2d_contacts.py --test
python3 src/blind_holdout_audit.py
python3 src/finite_lc_bilayer_tlm.py
python3 scripts/generate_figures.py
```
