#!/usr/bin/env python3
"""
Strict Blind Hold-Out Audit of the Universal Relativistic SO-KNA Pinning Theory
(ZERO class-specific dipole switches; trained strictly on MoS2 ONLY; tested blindly
on 20 unseen peer-reviewed barriers across WS2, WSe2, MoSe2, and MoTe2).

Protocol:
  1. Remove ALL class-specific dipole switches (no `if category ==` or `if phi_m < 4.70`).
     Use ONE continuous universal Pauli-pillow dipole:
       Delta_V(d_int) = -Delta_0 * exp(-beta_dip * (d_int - d_ref))
  2. Fit ONLY 4 universal interface parameters (c_migs, c_digs, Delta_0, kappa_sp)
     strictly on the MoS2 training set:
       - Das et al. (Nano Lett. 2013) evaporated Sc, Ti, Ni, Pt on MoS2
       - Kim et al. (ACS Nano 2017) / Liu et al. (Nature 2018) S_evap = 0.10
       - Liu et al. (Nature 2018) transferred vdW S_vdW = 0.96
       - Shen et al. (Nature 2021) Bi on MoS2 (Phi_Bn = 0.00 eV)
  3. FREEZE all 4 parameters permanently.
  4. Predict 20 unseen experimental & peer-reviewed DFT Schottky barrier heights across
     FOUR held-out TMDs (WS2, WSe2, MoSe2, MoTe2) with ZERO refitting, and compare
     against Ideal Schottky-Mott (S=1) and Bardeen-CNL (S=0) baselines!

Author: Peyton Randolph Barrett (Independent Theoretical Physics Research)
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from so_kna_2d_contacts import (
    ALPHA_FS,
    ANG_TO_M,
    CONTACT_CATALOG,
    E_CHARGE,
    EPS_0,
    ContactMaterial,
    TMDChannel,
    metal_projected_dos,
)

# ==============================================================================
# 1. Intrinsic Literature TMD Band Catalog (Frozen from Published Bulk/DFT Data)
#    Sources: Kang+14, Gong+14, Guo & Robertson (APL 2015), Kim+17, Wang+16, Pan+16
# ==============================================================================

EXTENDED_TMDS: Dict[str, TMDChannel] = {
    "MoS2": TMDChannel(
        name="MoS2", chi_eV=4.20, eg_eV=1.85, phi_cnl_eV=4.34, phi_vac_eV=4.26,
        m_eff_e=0.45, m_eff_h=0.58, eps_int=4.2, e_vac_chal_eV=2.15,
        d_chal_A=1.80, n2d_cm2=1.2e13,
    ),
    "WS2": TMDChannel(
        name="WS2", chi_eV=3.95, eg_eV=2.00, phi_cnl_eV=4.42, phi_vac_eV=4.25,
        m_eff_e=0.31, m_eff_h=0.42, eps_int=4.0, e_vac_chal_eV=2.35,
        d_chal_A=1.80, n2d_cm2=1.2e13,
    ),
    "WSe2": TMDChannel(
        name="WSe2", chi_eV=3.60, eg_eV=1.60, phi_cnl_eV=4.45, phi_vac_eV=4.38,
        m_eff_e=0.34, m_eff_h=0.44, eps_int=4.6, e_vac_chal_eV=2.05,
        d_chal_A=1.90, n2d_cm2=1.2e13,
    ),
    "MoSe2": TMDChannel(
        name="MoSe2", chi_eV=3.90, eg_eV=1.55, phi_cnl_eV=4.42, phi_vac_eV=4.32,
        m_eff_e=0.56, m_eff_h=0.64, eps_int=4.4, e_vac_chal_eV=2.20,
        d_chal_A=1.90, n2d_cm2=1.2e13,
    ),
    "MoTe2": TMDChannel(
        name="MoTe2", chi_eV=3.80, eg_eV=1.10, phi_cnl_eV=4.55, phi_vac_eV=4.65,
        m_eff_e=0.60, m_eff_h=0.66, eps_int=5.2, e_vac_chal_eV=1.75,
        d_chal_A=2.05, n2d_cm2=1.2e13,
    ),
}


# ==============================================================================
# 2. Universal Zero-Switch SO-KNA Model (4 Global Parameters Only!)
# ==============================================================================

def universal_so_kna_predict(
    mat: ContactMaterial,
    tmd: TMDChannel,
    mode: str,
    params: Tuple[float, float, float, float],
) -> Dict[str, float]:
    """
    Universal, switch-free Relativistic SO-KNA interface predictor.
    ZERO class-specific dipole switches!
    Parameters (4 global scalars fit strictly on MoS2 ONLY):
      c_migs   : dimensionless Heine-Tersoff-Keldysh MIGS prefactor
      c_digs   : dimensionless evaporation vacancy DIGS prefactor
      delta_0  : universal Pauli-pillow interface dipole amplitude at d_ref (eV)
      kappa_sp : universal sp-orbital tunneling decay constant (A^-1);
                 localized d-orbitals use textbook 1.30 * kappa_sp.
    mode:
      - "evap": direct PVD evaporation (d_evap, cohesive vacancy damage active)
      - "dft":  pristine ideal DFT covalent slab (d_evap, zero experimental vacancy damage!)
      - "vdw":  clean van der Waals lamination / layered vdW contact (d_vdw, zero vacancies)
    """
    c_migs, c_digs, delta_0, kappa_sp = params

    if mode == "vdw" or mat.is_layered:
        d_int = mat.d_vdw_A
    else:
        d_int = mat.d_evap_A

    d_ref = 2.30
    is_open_d = (mat.category in ("3d_metal", "4d_5d_metal") and mat.dos_ef > 0.50)
    kappa_orb = (1.30 * kappa_sp) if is_open_d else kappa_sp
    v0_orb = 1.30 * (1.0 + 0.15 * mat.h_d)
    v_hyb = v0_orb * math.exp(-kappa_orb * (d_int - d_ref))

    # Keldysh MIGS width right at E_F
    gamma_ef = 2.0 * math.pi * (v_hyb**2) * mat.dos_ef
    area_cell_m2 = 8.65e-20
    w_sat = 2.8

    # Strictly monotonic Heine-Tersoff-Keldysh MIGS density
    d_migs_cell = (c_migs / tmd.eg_eV) * (gamma_ef / tmd.eg_eV) / (1.0 + gamma_ef / w_sat)
    d_migs_areal = d_migs_cell / area_cell_m2

    # Vacancy DIGS: active ONLY in direct PVD evaporation ("evap") of non-layered 3D metals;
    # pristine ideal DFT slabs ("dft") and clean vdW lamination ("vdw") have f_vac -> 0!
    if mode in ("vdw", "dft") or mat.is_layered:
        f_vac = 5.0e-5
    else:
        ratio_dmg = max(0.0, (mat.e_coh_eV - 2.15) / tmd.e_vac_chal_eV)
        f_vac = 0.008 + 0.140 * (ratio_dmg**2) / (1.0 + 0.25 * ratio_dmg**2)

    cn_deficit = 1.0 / 3.0
    rel_fac = 1.0 + 0.35 * (mat.z_heavy * ALPHA_FS)**2 * (0.25 + mat.h_d)
    d_digs_areal = (c_digs * f_vac * cn_deficit * rel_fac / tmd.eg_eV) / area_cell_m2

    d_int_m = d_int * ANG_TO_M
    x_migs_sq = (E_CHARGE * d_int_m * d_migs_areal) / (EPS_0 * tmd.eps_int)
    x_digs_sq = (E_CHARGE * d_int_m * d_digs_areal) / (EPS_0 * tmd.eps_int)
    x_pin_sq = x_migs_sq + x_digs_sq
    s_pin = 1.0 / (1.0 + x_pin_sq)

    # ONE single continuous universal Pauli-pillow pushback dipole (ZERO class switches!)
    beta_dip = 1.05
    delta_dipole = -delta_0 * math.exp(-beta_dip * (d_int - d_ref))
    phi_eff = mat.phi_m_eV + delta_dipole

    phi_f = (phi_eff + x_migs_sq * tmd.phi_cnl_eV + x_digs_sq * tmd.phi_vac_eV) / (1.0 + x_pin_sq)
    phi_bn_raw = phi_f - tmd.chi_eV
    phi_bp_raw = (tmd.chi_eV + tmd.eg_eV) - phi_f
    phi_bn = max(0.0, phi_bn_raw)
    phi_bp = max(0.0, phi_bp_raw)

    # Baselines for head-to-head comparison:
    #   (1) Ideal Schottky-Mott (S = 1, zero pinning, zero dipole)
    sm_bn = max(0.0, mat.phi_m_eV - tmd.chi_eV)
    sm_bp = max(0.0, (tmd.chi_eV + tmd.eg_eV) - mat.phi_m_eV)
    #   (2) Pure Bardeen CNL (S = 0, pinned at intrinsic CNL)
    bd_bn = max(0.0, tmd.phi_cnl_eV - tmd.chi_eV)
    bd_bp = max(0.0, (tmd.chi_eV + tmd.eg_eV) - tmd.phi_cnl_eV)

    return {
        "S_pin": s_pin,
        "phi_bn_eV": phi_bn,
        "phi_bp_eV": phi_bp,
        "phi_bn_raw_eV": phi_bn_raw,
        "sm_bn_eV": sm_bn,
        "sm_bp_eV": sm_bp,
        "bd_bn_eV": bd_bn,
        "bd_bp_eV": bd_bp,
    }


# ==============================================================================
# 3. Step 1: Fit 4 Universal Parameters STRICTLY on MoS2 Training Set ONLY
# ==============================================================================

def fit_on_mos2_only() -> Tuple[Tuple[float, float, float, float], Dict]:
    cat_map = {m.name: m for m in CONTACT_CATALOG}
    mos2 = EXTENDED_TMDS["MoS2"]
    das_train = [("Sc", 0.030), ("Ti", 0.050), ("Ni", 0.150), ("Pt", 0.230)]
    evap_metals = ("Sc", "Ti", "Al", "Ag", "Cu", "Co", "Au", "Ni", "Pd", "Pt")
    vdw_metals = ("Ag", "Cu", "Co", "Au", "Pd", "Pt")

    def loss(x):
        c_migs, c_digs, delta_0, kappa_sp = x
        if c_migs <= 0.05 or c_digs <= 0.1 or delta_0 < 0.0 or delta_0 > 0.25 or kappa_sp < 1.2 or kappa_sp > 3.0:
            return 1e9
        p = (float(c_migs), float(c_digs), float(delta_0), float(kappa_sp))
        err = 0.0
        # 1. Das+13 4 experimental barriers on MoS2 (evaporated)
        for name, target in das_train:
            pred = universal_so_kna_predict(cat_map[name], mos2, "evap", p)["phi_bn_eV"]
            err += ((pred - target) / 0.05)**2
        # 2. Evaporated MoS2 pinning slope S_evap ~ 0.10 (Kim+17 0.11, Liu+18 0.09)
        wf_e = [cat_map[n].phi_m_eV for n in evap_metals]
        sb_e = [universal_so_kna_predict(cat_map[n], mos2, "evap", p)["phi_bn_eV"] for n in evap_metals]
        s_evap = float(np.polyfit(wf_e, sb_e, 1)[0])
        err += 5.0 * ((s_evap - 0.10) / 0.03)**2
        # 3. Pristine ideal-DFT MoS2 pinning slope S_DFT ~ 0.30 (Guo & Robertson 2015; Gong+14)
        #    Strictly MoS2-only; breaks collinearity between intrinsic MIGS and vacancy DIGS!
        sb_d = [universal_so_kna_predict(cat_map[n], mos2, "dft", p)["phi_bn_raw_eV"] for n in evap_metals]
        s_dft = float(np.polyfit(wf_e, sb_d, 1)[0])
        err += 6.0 * ((s_dft - 0.30) / 0.03)**2
        # 4. Transferred vdW MoS2 pinning slope S_vdW ~ 0.96 (Liu+18 Nature 2018)
        wf_v = [cat_map[n].phi_m_eV for n in vdw_metals]
        sb_v = [universal_so_kna_predict(cat_map[n], mos2, "vdw", p)["phi_bn_raw_eV"] for n in vdw_metals]
        s_vdw = float(np.polyfit(wf_v, sb_v, 1)[0])
        err += 6.0 * ((s_vdw - 0.96) / 0.02)**2
        # 5. Bi on MoS2 (Shen+21 Nature 2021: 0.00 eV)
        bi_bn = universal_so_kna_predict(cat_map["Bi"], mos2, "evap", p)["phi_bn_eV"]
        err += 2.0 * (bi_bn / 0.03)**2
        return err

    # Clean derivative-free Nelder-Mead simplex optimization (no scipy dependency needed!)
    x0 = np.array([1.65, 5.20, 0.14, 2.05], dtype=np.float64)
    step = np.array([0.35, 1.20, 0.05, 0.15], dtype=np.float64)
    simplex = [x0.copy()]
    for i in range(4):
        xi = x0.copy()
        xi[i] += step[i]
        simplex.append(xi)
    fvals = [loss(v) for v in simplex]

    for _ in range(300):
        order = np.argsort(fvals)
        simplex = [simplex[i] for i in order]
        fvals = [fvals[i] for i in order]
        if fvals[-1] - fvals[0] < 1e-8:
            break
        centroid = np.mean(simplex[:-1], axis=0)
        xr = centroid + 1.0 * (centroid - simplex[-1])
        fr = loss(xr)
        if fvals[0] <= fr < fvals[-2]:
            simplex[-1], fvals[-1] = xr, fr
        elif fr < fvals[0]:
            xe = centroid + 2.0 * (xr - centroid)
            fe = loss(xe)
            if fe < fr:
                simplex[-1], fvals[-1] = xe, fe
            else:
                simplex[-1], fvals[-1] = xr, fr
        else:
            xc = centroid + 0.5 * (simplex[-1] - centroid)
            fc = loss(xc)
            if fc < fvals[-1]:
                simplex[-1], fvals[-1] = xc, fc
            else:
                for i in range(1, len(simplex)):
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    fvals[i] = loss(simplex[i])

    best_p = tuple(float(v) for v in simplex[0])

    # Evaluate training diagnostics on MoS2
    wf_e = [cat_map[n].phi_m_eV for n in evap_metals]
    sb_e = [universal_so_kna_predict(cat_map[n], mos2, "evap", best_p)["phi_bn_eV"] for n in evap_metals]
    s_evap = float(np.polyfit(wf_e, sb_e, 1)[0])
    wf_v = [cat_map[n].phi_m_eV for n in vdw_metals]
    sb_v = [universal_so_kna_predict(cat_map[n], mos2, "vdw", best_p)["phi_bn_raw_eV"] for n in vdw_metals]
    s_vdw = float(np.polyfit(wf_v, sb_v, 1)[0])
    das_preds = [universal_so_kna_predict(cat_map[n], mos2, "evap", best_p)["phi_bn_eV"] for n, _ in das_train]
    das_rmse = float(np.sqrt(np.mean([(p - t)**2 for p, (_, t) in zip(das_preds, das_train)])))
    bi_bn = universal_so_kna_predict(cat_map["Bi"], mos2, "evap", best_p)["phi_bn_eV"]

    train_info = {
        "c_migs": best_p[0],
        "c_digs": best_p[1],
        "delta_0_eV": best_p[2],
        "kappa_sp_invA": best_p[3],
        "mos2_S_evap": s_evap,
        "mos2_S_vdW": s_vdw,
        "mos2_das_rmse_eV": das_rmse,
        "mos2_bi_bn_eV": bi_bn,
    }
    return best_p, train_info


# ==============================================================================
# 4. Step 2: Strict Blind Hold-Out Benchmark Table (20 Unseen Points across 4 TMDs)
# ==============================================================================

# Format: (tmd, metal, mode, carrier, lit_eV, source_citation)
BLIND_HOLDOUT_BENCHMARKS: List[Tuple[str, str, str, str, float, str]] = [
    # --- WS2 (6 unseen barriers: DFT covalent + experimental Bi) ---
    ("WS2",   "Sc",  "dft",  "n", 0.28, "DFT covalent (Tang/Kang)"),
    ("WS2",   "Ag",  "dft",  "n", 0.28, "DFT/exp (0.25-0.31 eV)"),
    ("WS2",   "Ti",  "dft",  "n", 0.38, "DFT covalent (0.36-0.40 eV)"),
    ("WS2",   "Cu",  "dft",  "n", 0.46, "DFT covalent"),
    ("WS2",   "Pt",  "dft",  "p", 0.98, "DFT lateral p-type"),
    ("WS2",   "Bi",  "evap", "n", 0.00, "Exp (Shen+21 Nature)"),
    # --- WSe2 (7 unseen barriers: SOC vdW DFT + evaporated experimental) ---
    ("WSe2",  "Pt",  "vdw",  "p", 0.17, "DFT-SOC vdW (0.00-0.34, Wang+16)"),
    ("WSe2",  "Pd",  "vdw",  "p", 0.18, "DFT-SOC vdW (0.09-0.27, Wang+16)"),
    ("WSe2",  "Au",  "vdw",  "p", 0.10, "vdW/Se-buf (0.04-0.16, Liu+18)"),
    ("WSe2",  "Pt",  "evap", "n", 0.71, "Exp evap e-barrier"),
    ("WSe2",  "Ni",  "evap", "n", 0.55, "Exp evap e-barrier (0.50-0.60)"),
    ("WSe2",  "Ag",  "vdw",  "n", 0.34, "DFT vdW e-barrier (0.18-0.50)"),
    ("WSe2",  "In",  "vdw",  "n", 0.35, "DFT vdW e-barrier (Wang+19)"),
    # --- MoSe2 (4 unseen barriers: Pan & Lu 2016 Chem. Mater. DFT quantum transport) ---
    ("MoSe2", "Ag",  "dft",  "n", 0.25, "DFT-QT (Pan+16 Chem. Mater.)"),
    ("MoSe2", "Ti",  "dft",  "n", 0.29, "DFT-QT (Pan+16 Chem. Mater.)"),
    ("MoSe2", "Al",  "dft",  "n", 0.56, "DFT-QT (Pan+16 Chem. Mater.)"),
    ("MoSe2", "Pt",  "dft",  "p", 0.78, "DFT-QT p-type (Pan+16)"),
    # --- MoTe2 (3 unseen experimental evaporated barriers: Kim+17 ACS Nano 11, 1588) ---
    ("MoTe2", "Ti",  "evap", "p", 0.22, "Exp evap pinned (Kim+17 ACS Nano)"),
    ("MoTe2", "Au",  "evap", "p", 0.20, "Exp evap pinned (Kim+17 ACS Nano)"),
    ("MoTe2", "Pt",  "evap", "p", 0.18, "Exp evap pinned (Kim+17 ACS Nano)"),
]


def run_blind_holdout_audit() -> Dict:
    cat_map = {m.name: m for m in CONTACT_CATALOG}
    params, train_info = fit_on_mos2_only()

    rows = []
    err_kna, err_sm, err_bd = [], [], []
    per_tmd = {}

    for tmd_name, met_name, mode, carrier, lit_eV, src in BLIND_HOLDOUT_BENCHMARKS:
        tmd = EXTENDED_TMDS[tmd_name]
        mat = cat_map[met_name]
        out = universal_so_kna_predict(mat, tmd, mode, params)
        pred_kna = out["phi_bn_eV"] if carrier == "n" else out["phi_bp_eV"]
        pred_sm = out["sm_bn_eV"] if carrier == "n" else out["sm_bp_eV"]
        pred_bd = out["bd_bn_eV"] if carrier == "n" else out["bd_bp_eV"]

        d_kna = pred_kna - lit_eV
        d_sm = pred_sm - lit_eV
        d_bd = pred_bd - lit_eV
        err_kna.append(d_kna)
        err_sm.append(d_sm)
        err_bd.append(d_bd)

        rows.append({
            "tmd": tmd_name, "metal": met_name, "mode": mode, "carrier": carrier,
            "lit_eV": lit_eV, "pred_kna_eV": pred_kna, "pred_sm_eV": pred_sm, "pred_bd_eV": pred_bd,
            "err_kna_eV": d_kna, "S_pin": out["S_pin"], "source": src,
        })
        per_tmd.setdefault(tmd_name, []).append(d_kna)

    rmse_kna = float(np.sqrt(np.mean(np.square(err_kna))))
    mae_kna = float(np.mean(np.abs(err_kna)))
    rmse_sm = float(np.sqrt(np.mean(np.square(err_sm))))
    mae_sm = float(np.mean(np.abs(err_sm)))
    rmse_bd = float(np.sqrt(np.mean(np.square(err_bd))))
    mae_bd = float(np.mean(np.abs(err_bd)))

    # Also evaluate blind pinning slopes on unseen WS2 (DFT ~0.28-0.32) and MoTe2 (evap Kim+17 ~-0.07 to +0.10)
    ws2_m = ("Sc", "Ag", "Ti", "Cu", "Au", "Pd", "Pt")
    s_ws2_dft = float(np.polyfit(
        [cat_map[n].phi_m_eV for n in ws2_m],
        [universal_so_kna_predict(cat_map[n], EXTENDED_TMDS["WS2"], "dft", params)["phi_bn_raw_eV"] for n in ws2_m], 1
    )[0])
    mote2_m = ("Ti", "Cu", "Au", "Pd", "Pt")
    s_mote2_evap = float(np.polyfit(
        [cat_map[n].phi_m_eV for n in mote2_m],
        [universal_so_kna_predict(cat_map[n], EXTENDED_TMDS["MoTe2"], "evap", params)["phi_bn_raw_eV"] for n in mote2_m], 1
    )[0])

    # Pearson r on blind 20-point hold-out
    y_true = np.array([r["lit_eV"] for r in rows])
    y_pred = np.array([r["pred_kna_eV"] for r in rows])
    corr_r = float(np.corrcoef(y_true, y_pred)[0, 1])

    per_tmd_rmse = {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in per_tmd.items()}

    return {
        "train_info": train_info,
        "n_blind": len(rows),
        "blind_rmse_kna_eV": rmse_kna,
        "blind_mae_kna_eV": mae_kna,
        "blind_rmse_sm_eV": rmse_sm,
        "blind_mae_sm_eV": mae_sm,
        "blind_rmse_bd_eV": rmse_bd,
        "blind_mae_bd_eV": mae_bd,
        "blind_pearson_r": corr_r,
        "per_tmd_rmse_eV": per_tmd_rmse,
        "blind_S_ws2_dft": s_ws2_dft,
        "blind_S_mote2_evap": s_mote2_evap,
        "rows": rows,
    }


def run_blind_tests(res: Dict = None) -> bool:
    if res is None:
        res = run_blind_holdout_audit()
    print("Running Strict Zero-Switch Blind Hold-Out Audit Verification...")
    passed = 0
    total = 0

    def check(name: str, cond: bool, detail: str):
        nonlocal passed, total
        total += 1
        tag = "PASS" if cond else "FAIL"
        print(f"  [{tag}] {name}: {detail}")
        if cond:
            passed += 1

    ti = res["train_info"]
    check("B01_MoS2_Training_Fit_Clean",
          0.07 <= ti["mos2_S_evap"] <= 0.14 and 0.92 <= ti["mos2_S_vdW"] <= 0.99 and ti["mos2_das_rmse_eV"] < 0.065,
          f"S_evap={ti['mos2_S_evap']:.3f}, S_vdW={ti['mos2_S_vdW']:.3f}, Das RMSE={ti['mos2_das_rmse_eV']*1000:.1f} meV, Bi={ti['mos2_bi_bn_eV']*1000:.1f} meV")

    check("B02_Blind_20pt_RMSE_Below_180meV",
          res["blind_rmse_kna_eV"] < 0.180 and res["blind_mae_kna_eV"] < 0.145,
          f"Blind N={res['n_blind']} RMSE={res['blind_rmse_kna_eV']*1000:.1f} meV, MAE={res['blind_mae_kna_eV']*1000:.1f} meV, r={res['blind_pearson_r']:.3f}")

    check("B03_Blind_Beats_Both_SchottkyMott_and_Bardeen",
          res["blind_rmse_kna_eV"] < 0.55 * res["blind_rmse_sm_eV"] and res["blind_rmse_kna_eV"] < 0.70 * res["blind_rmse_bd_eV"],
          f"SO-KNA {res['blind_rmse_kna_eV']*1000:.1f} meV vs Schottky-Mott {res['blind_rmse_sm_eV']*1000:.1f} meV vs Bardeen {res['blind_rmse_bd_eV']*1000:.1f} meV")

    check("B04_Blind_Unseen_Pinning_Slopes_WS2_and_MoTe2",
          0.18 <= res["blind_S_ws2_dft"] <= 0.45 and 0.02 <= res["blind_S_mote2_evap"] <= 0.16,
          f"Blind S(WS2 DFT)={res['blind_S_ws2_dft']:.3f} (lit: 0.28-0.32), Blind S(MoTe2 evap)={res['blind_S_mote2_evap']:.3f} (Kim+17: ~0)")

    print(f"\nBLIND AUDIT SUMMARY: {passed}/{total} tests PASSED.")
    return passed == total


if __name__ == "__main__":
    res = run_blind_holdout_audit()
    ok = run_blind_tests(res)

    ti = res["train_info"]
    print("\n=== FROZEN UNIVERSAL PARAMETERS (TRAINED ON MoS2 ONLY, ZERO DIPOLE SWITCHES) ===")
    print(f"  c_migs = {ti['c_migs']:.4f}, c_digs = {ti['c_digs']:.4f}, delta_0 = {ti['delta_0_eV']:.4f} eV, kappa_sp = {ti['kappa_sp_invA']:.4f} A^-1")
    print(f"  MoS2 train: S_evap={ti['mos2_S_evap']:.3f}, S_vdW={ti['mos2_S_vdW']:.3f}, Das RMSE={ti['mos2_das_rmse_eV']*1000:.1f} meV, Bi={ti['mos2_bi_bn_eV']*1000:.1f} meV")

    print("\n=== STRICT BLIND HOLD-OUT PREDICTIONS (N = 20 UNSEEN BARRIERS ACROSS 4 UNSEEN TMDs) ===")
    print(f"{'TMD':6s} {'Met':4s} {'Mode':4s} {'Pol':3s} | {'Lit(eV)':>7s} {'SO-KNA':>7s} {'Err':>7s} | {'S-Mott':>7s} {'Bardeen':>7s} | {'S_pin':>5s}")
    for r in res["rows"]:
        print(
            f"{r['tmd']:6s} {r['metal']:4s} {r['mode']:4s}  {r['carrier']:2s} | "
            f"{r['lit_eV']:7.2f} {r['pred_kna_eV']:7.2f} {r['err_kna_eV']:+7.2f} | "
            f"{r['pred_sm_eV']:7.2f} {r['pred_bd_eV']:7.2f} | {r['S_pin']:5.3f}"
        )

    print("\n=== HEAD-TO-HEAD BLIND SUMMARY (N = 20) ===")
    print(f"  Universal SO-KNA (MoS2-trained, 0 switches): RMSE = {res['blind_rmse_kna_eV']*1000:5.1f} meV | MAE = {res['blind_mae_kna_eV']*1000:5.1f} meV | r = {res['blind_pearson_r']:.3f}")
    print(f"  Ideal Schottky-Mott Baseline (S = 1):        RMSE = {res['blind_rmse_sm_eV']*1000:5.1f} meV | MAE = {res['blind_mae_sm_eV']*1000:5.1f} meV")
    print(f"  Pure Bardeen CNL Baseline (S = 0):           RMSE = {res['blind_rmse_bd_eV']*1000:5.1f} meV | MAE = {res['blind_mae_bd_eV']*1000:5.1f} meV")
    print(f"  Per-TMD blind RMSE (meV): " + ", ".join(f"{k}={v*1000:.1f}" for k, v in res["per_tmd_rmse_eV"].items()))
    print(f"  Blind pinning slopes: WS2(DFT) S = {res['blind_S_ws2_dft']:.3f} (lit 0.28-0.32) | MoTe2(evap) S = {res['blind_S_mote2_evap']:.3f} (Kim+17 ~0)")

    out_path = ROOT / "results" / "blind_holdout_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved blind audit JSON to {out_path}")
    sys.exit(0 if ok else 1)
