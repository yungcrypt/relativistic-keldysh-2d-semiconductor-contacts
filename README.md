# Relativistic Spin–Orbit Keldysh Theory of Fermi-Level Pinning, BEOL-Stable Complementary 2D Semiconductor Contacts, and Sub-10 nm Interconnects (Paper XII — Unified v4)

**Author:** Peyton Randolph Barrett (`p@eftc.us`, Independent Theoretical Physics Research)

## Overview

This repository contains the complete, self-contained, zero-dependency reproduction package for **Paper XII** (Unified Zero-Switch v4). Every table, figure, blind hold-out audit, and finite-$L_c$ bilayer optimization executes **one single unified zero-switch four-parameter SO-KNA interface model** locked verbatim to published TMD band tables:

- **Verbatim Fixed Literature TMD Inputs (zero hand tuning):**
  - Monolayer electron affinities $\chi_s$: Kang *et al.*, *Appl. Phys. Lett.* **102**, 012111 (2013) Table I.
  - Screened-exchange gaps $E_g^{\mathrm{sX}}$ & isotropic CNLs: Guo, Liu & Robertson, *Appl. Phys. Lett.* **106**, 173106 (2015) Table I.
  - Relativistic VBM spin–orbit lift $\lambda_{\mathrm{SOC}}$: Liu *et al.*, *Phys. Rev. B* **88**, 085433 (2013) Table II.
- **Unified Zero-Switch 4-Parameter SO-KNA Model (fitted strictly on $\mathrm{MoS}_2$ alone):**
  - Exact Co-Arising pinning identity $S = [1 + x_{\mathrm{pin}}^2]^{-1}$ with one universal quantum-overlap Pauli-pillow dipole $\Delta V(d_{\mathrm{int}}) = -\Delta_0 \exp[-2\kappa_{sp}(d_{\mathrm{int}} - d_{\mathrm{ref}})]$.
  - $c_{\mathrm{MIGS}} = 0.275$, $c_{\mathrm{DIGS}} = 25.14$, $\Delta_0 = 0.650\;\mathrm{eV}$, $\kappa_{sp} = 1.607\;\text{\AA}^{-1}$ ($S_{\mathrm{evap}} = 0.079$, $S_{\mathrm{DFT}} = 0.340$, $S_{\mathrm{vdW}} = 0.961$, Das+13 RMSE $= 62.1\;\mathrm{meV}$).
- **Strict Mode-Matched Verbatim Blind Hold-Out Audit (`N = 14`, zero range midpoints, zero mode mismatches):**
  - Frozen on $\mathrm{MoS}_2$ alone and evaluated blindly with all *ab initio* DFT studies (Tang+19 $\mathrm{WS}_2$, Pan+16 $\mathrm{MoSe}_2$, and Wang+16 $\mathrm{WSe}_2$) strictly in `mode="dft"`, genuine experimental vdW (Wang+19 $\mathrm{In}/\mathrm{WSe}_2$) in `mode="vdw"`, and `MoTe2` on its $\Phi_{\rm vac}$-independent evaporated slope ($S = 0.095$ vs. Kim+17 $-0.07$): **All 14 RMSE = 247.1 meV** (vs. Schottky–Mott `340.7 meV`, Bardeen `496.3 meV`; **$134.5\;\mathrm{meV}$** across the 11 $\mathrm{WS}_2/\mathrm{MoSe}_2$ targets), while honestly exposing over-pinning of medium-bonded DFT $\mathrm{Pt}/\mathrm{Pd}$ on $\mathrm{WSe}_2$ under a fixed sulfide bond length.
- **Relativistic Semimetal Goldilocks Window & BEOL CMOS Screening (`26` materials):**
  - $\mathrm{Sb}(01\bar{1}2)$ ($41.0\;\Omega\cdot\mu\mathrm{m}$, exp. $42\;\Omega\cdot\mu\mathrm{m}$) beats $\mathrm{Bi}$ ($86.9\;\Omega\cdot\mu\mathrm{m}$, exp. $123\;\Omega\cdot\mu\mathrm{m}$) naturally via the Goldilocks DOS optimum ($\rho_{\mathrm{opt}} = 0.023\;\mathrm{states/(eV\cdot atom)}$).
  - BEOL-stable ($T_m \ge 450\,^\circ\mathrm{C}$) $n$-$\mathrm{MoS}_2$ winners: `TaAs`, `Sb`, `1T'-WTe2`, `NbP`, `t-PtBi2` ($38.3\text{--}55.5\;\Omega\cdot\mu\mathrm{m}$); $p$-$\mathrm{WSe}_2$ winners: `Sb2Te3`, `1T-PtTe2`, `IrTe2`, `PtSb2` ($43.9\text{--}73.8\;\Omega\cdot\mu\mathrm{m}$).
- **Directly Coupled Parameterized Multi-Orbital TB-NEGF + Finite-$L_c$ (`10–15 nm`) Bilayer TLM:**
  - DFT-fitted Liu+13 6-band $\mathrm{MoS}_2/\mathrm{WSe}_2$ monolayers coupled to parameterized 6-band effective $\mathrm{Ru}$ lead (Sancho–Rubio) and $N_L$-layer liner slabs.
  - Zero hand-set `base_rhoc` tables: every liner's zero-barrier interfacial resistivity is $\alpha_{\mathrm{cal}}\,\rho_c^{\mathrm{NEGF}}(8\mathrm{L})$ with one global scalar $\alpha_{\mathrm{cal}} = 1.413$ anchored once on `Sb` (`42 Ohm*um` at $L_c = 100\;\mathrm{nm}$).
  - Optimal $2.80\text{--}3.80\;\mathrm{nm}$ bilayer liners at $L_c = 12\;\mathrm{nm}$ (`Ru/Sb` `131.1`, `Ru/Bi0.20Sb0.80` `213.1`, `Ru/Sb2Te3` `235.5`, `Ru/1T-PtTe2` `250.5`, `Ru/PtSb2` `376.6` $\Omega\cdot\mu\mathrm{m}$), capturing the $\mathrm{Bi}_{1-x}\mathrm{Sb}_x$ TI spike (`2592 Ohm*um` at $x=0.10$) and disqualifying gapped $\mathrm{RuSb}_2$ ($3.16\times 10^6\times$ higher 8L $\rho_c^{\mathrm{NEGF}}$).
- **Sub-10 nm Interconnect Scaling (Polycrystalline Reality vs. Epitaxial Bound):**
  - Polycrystalline barrierless `Rh` ($12.2\;\mu\Omega\cdot\mathrm{cm}$ at $5\;\mathrm{nm}$), `Ir` ($14.2$), `Ru` ($19.6$), and `Mo` ($22.1$) lead practical damascene lines vs. liner-constrained `Cu` ($150.1$).
  - Single-crystal epitaxial `NbP` ($6.38\;\mu\Omega\cdot\mathrm{cm}$, $p_{\mathrm{spec}}=0.45$) is labeled explicitly as a theoretical upper bound contrasted with polycrystalline thin-film `NbP` ($70.9\;\mu\Omega\cdot\mathrm{cm}$, $p_{\mathrm{spec}}=0$).

## Repository Structure

```
src/
  so_kna_2d_contacts.py      # Unified zero-switch SO-KNA engine + 26-material BEOL screening + interconnect scaling (14 tests)
  blind_holdout_audit.py     # Strict 15-point verbatim single-study blind hold-out audit across 4 unseen TMDs (4 tests)
  tb_negf_slab.py            # Parameterized k_parallel-resolved 6-band spin-orbit TB-NEGF slab solver
  finite_lc_bilayer_tlm.py   # Directly coupled TB-NEGF + Murrmann-Widmann/Berger finite-L_c bilayer optimizer (8 tests)
scripts/
  generate_figures.py        # Pure-Python vector PDF 1.4 generator for Figs. 1–4
results/
  so_kna_audit.json
  blind_holdout_audit.json
  v2_tb_negf_bilayer_tlm.json
paper/
  main.tex
  references.bib
  fig1_pinning_unification_and_keldysh_migs.pdf
  fig2_landauer_goldilocks_and_beol_pareto.pdf
  fig3_cmos_n_p_matrix_and_sub10nm_interconnects.pdf
  fig4_finite_lc_bilayer_and_tb_negf.pdf
  Paper12_Relativistic_Keldysh_2D_Semiconductor_Contacts.pdf
```

## Quick Reproduction (26/26 Automated Verification Tests)

```bash
python3 src/so_kna_2d_contacts.py --test
python3 src/blind_holdout_audit.py
python3 src/finite_lc_bilayer_tlm.py
python3 scripts/generate_figures.py
```
