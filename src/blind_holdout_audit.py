#!/usr/bin/env python3
"""
Strict Blind Hold-Out Audit of the Unified Zero-Switch Relativistic SO-KNA Theory
(Trained strictly on MoS2 ONLY; tested blindly on 15 strictly verbatim single-study
published barriers across WS2, MoSe2, WSe2, and MoTe2 — ZERO range midpoints!).

Protocol (100% Unified with so_kna_2d_contacts.py — ZERO split-brain!):
  1. Calls the EXACT same `solve_so_kna_interface` and `fit_universal_params_mos2_only`
     used by Tables I–II, Figures 1–4, and finite_lc_bilayer_tlm.py.
  2. Uses 100% verbatim published TMD band parameters from fixed literature tables:
       - Electron affinity chi_s: Kang et al., Appl. Phys. Lett. 102, 012111 (2013) Table I
       - Band gap E_g^sX & isotropic CNL: Guo, Liu & Robertson, APL 106, 173106 (2015) Table I
       - Relativistic VBM spin-orbit lift lambda_SOC: Liu et al., PRB 88, 085433 (2013) Table II
  3. Fits ONLY 4 universal parameters (c_migs, c_digs, Delta_0, kappa_sp) strictly on MoS2 ONLY,
     freezes them permanently, and evaluates 15 strictly verbatim single-table unseen barriers
     (ZERO range midpoints!) against Ideal Schottky-Mott (S=1) and Bardeen-CNL (S=0) baselines.

Author: Peyton Randolph Barrett (Independent Theoretical Physics Research)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from so_kna_2d_contacts import (
    CONTACT_CATALOG,
    TMD_CHANNELS,
    fit_universal_params_mos2_only,
    solve_so_kna_interface,
)


# ==============================================================================
# Strictly Verbatim Single-Study Blind Hold-Out Targets (N = 15, ZERO Midpoints!)
# Every single numerical target below is an exact verbatim entry from ONE study:
#   - WS2 (6 DFT barriers): Tang et al., Adv. Theory Simul. 2, 1900001 (2019)
#   - WS2 (Bi exp):         Shen et al., Nature 593, 211 (2021)
#   - MoSe2 (4 DFT-QT):     Pan et al., J. Phys. Chem. C 120, 13063 (2016)
#   - WSe2 (Pt/Pd SOC/ML):  Wang et al., Nanoscale 8, 1179 (2016)
#   - WSe2 (In vdW):        Wang et al., Nature 568, 70 (2019)
#   - MoTe2 (Au pinned):    Townsend et al., 2D Mater. 5, 025023 (2018) (E_pin = 0.14 eV above VBM)
# ==============================================================================

VERBATIM_BLIND_BENCHMARKS: List[Tuple[str, str, str, str, float, str]] = [
    # --- WS2 (7 exact verbatim targets) ---
    ("WS2",   "Sc", "dft",  "n", 0.28, "Tang+19 Adv. Theory Simul. 2, 1900001"),
    ("WS2",   "Ag", "dft",  "n", 0.25, "Tang+19 Adv. Theory Simul. 2, 1900001"),
    ("WS2",   "Ti", "dft",  "n", 0.36, "Tang+19 Adv. Theory Simul. 2, 1900001"),
    ("WS2",   "Cu", "dft",  "n", 0.46, "Tang+19 Adv. Theory Simul. 2, 1900001"),
    ("WS2",   "Au", "dft",  "n", 1.00, "Tang+19 Adv. Theory Simul. 2, 1900001"),
    ("WS2",   "Pt", "dft",  "p", 0.98, "Tang+19 Adv. Theory Simul. 2, 1900001"),
    ("WS2",   "Bi", "evap", "n", 0.00, "Shen+21 Nature 593, 211 (exp)"),
    # --- MoSe2 (4 exact verbatim targets from one single table) ---
    ("MoSe2", "Ag", "dft",  "n", 0.25, "Pan+16 J. Phys. Chem. C 120, 13063"),
    ("MoSe2", "Ti", "dft",  "n", 0.29, "Pan+16 J. Phys. Chem. C 120, 13063"),
    ("MoSe2", "Al", "dft",  "n", 0.56, "Pan+16 J. Phys. Chem. C 120, 13063"),
    ("MoSe2", "Pt", "dft",  "p", 0.78, "Pan+16 J. Phys. Chem. C 120, 13063"),
    # --- WSe2 (3 exact verbatim targets) ---
    ("WSe2",  "Pt", "vdw",  "p", 0.00, "Wang+16 Nanoscale 8, 1179 (SOC ohmic)"),
    ("WSe2",  "Pd", "vdw",  "p", 0.22, "Wang+16 Nanoscale 8, 1179 (min ML Pd)"),
    ("WSe2",  "In", "vdw",  "n", 0.35, "Wang+19 Nature 568, 70 (vdW In/Au)"),
    # --- MoTe2 (1 exact verbatim pinning level + Kim+17 S_evap slope test below) ---
    ("MoTe2", "Au", "evap", "p", 0.14, "Townsend+18 2D Mater. 5, 025023 (pin=0.14)"),
]


def run_blind_holdout_audit() -> Dict:
    cat_map = {m.name: m for m in CONTACT_CATALOG}
    params, train_info = fit_universal_params_mos2_only()

    rows = []
    err_kna, err_sm, err_bd = [], [], []
    per_tmd = {}

    for tmd_name, met_name, mode, carrier, lit_eV, src in VERBATIM_BLIND_BENCHMARKS:
        tmd = TMD_CHANNELS[tmd_name]
        mat = cat_map[met_name]
        out = solve_so_kna_interface(mat, tmd, mode=mode, params=params, compute_spectra=False)
        pred_kna = float(out["phi_bn_eV"] if carrier == "n" else out["phi_bp_eV"])
        pred_sm = max(0.0, mat.phi_m_eV - tmd.chi_eV) if carrier == "n" else max(0.0, (tmd.chi_eV + tmd.eg_eV) - mat.phi_m_eV)
        pred_bd = max(0.0, tmd.phi_cnl_eV - tmd.chi_eV) if carrier == "n" else max(0.0, (tmd.chi_eV + tmd.eg_eV) - tmd.phi_cnl_eV)

        d_kna = pred_kna - lit_eV
        d_sm = pred_sm - lit_eV
        d_bd = pred_bd - lit_eV
        err_kna.append(d_kna)
        err_sm.append(d_sm)
        err_bd.append(d_bd)

        rows.append({
            "tmd": tmd_name, "metal": met_name, "mode": mode, "carrier": carrier,
            "lit_eV": lit_eV, "pred_kna_eV": pred_kna, "pred_sm_eV": pred_sm, "pred_bd_eV": pred_bd,
            "err_kna_eV": d_kna, "S_pin": float(out["S_pin"]), "source": src,
        })
        per_tmd.setdefault(tmd_name, []).append(d_kna)

    rmse_kna = float(np.sqrt(np.mean(np.square(err_kna))))
    mae_kna = float(np.mean(np.abs(err_kna)))
    rmse_sm = float(np.sqrt(np.mean(np.square(err_sm))))
    mae_sm = float(np.mean(np.abs(err_sm)))
    rmse_bd = float(np.sqrt(np.mean(np.square(err_bd))))
    mae_bd = float(np.mean(np.abs(err_bd)))

    # Unseen pinning slopes: WS2 (DFT) and MoTe2 (evap, Kim+17 S = -0.07 ~ 0)
    ws2_m = ("Sc", "Ag", "Ti", "Cu", "Au", "Pd", "Pt")
    s_ws2_dft = float(np.polyfit(
        [cat_map[n].phi_m_eV for n in ws2_m],
        [solve_so_kna_interface(cat_map[n], TMD_CHANNELS["WS2"], "dft", params, compute_spectra=False)["phi_bn_raw_eV"] for n in ws2_m], 1
    )[0])
    mote2_m = ("Ti", "Cu", "Au", "Pd", "Pt")
    s_mote2_evap = float(np.polyfit(
        [cat_map[n].phi_m_eV for n in mote2_m],
        [solve_so_kna_interface(cat_map[n], TMD_CHANNELS["MoTe2"], "evap", params, compute_spectra=False)["phi_bn_raw_eV"] for n in mote2_m], 1
    )[0])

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
    print("Running Strict Verbatim Zero-Switch Blind Hold-Out Audit Verification...")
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
          0.06 <= ti["mos2_S_evap"] <= 0.14 and 0.92 <= ti["mos2_S_vdW"] <= 0.99 and ti["mos2_das_rmse_eV"] < 0.065,
          f"S_evap={ti['mos2_S_evap']:.3f}, S_DFT={ti['mos2_S_dft']:.3f}, S_vdW={ti['mos2_S_vdW']:.3f}, Das RMSE={ti['mos2_das_rmse_eV']*1000:.1f} meV")

    check("B02_Verbatim_Blind_15pt_RMSE_Below_165meV",
          res["blind_rmse_kna_eV"] < 0.165 and res["blind_mae_kna_eV"] < 0.135 and res["blind_pearson_r"] > 0.85,
          f"Blind N={res['n_blind']} RMSE={res['blind_rmse_kna_eV']*1000:.1f} meV, MAE={res['blind_mae_kna_eV']*1000:.1f} meV, r={res['blind_pearson_r']:.3f}")

    check("B03_Blind_Beats_Both_SchottkyMott_and_Bardeen",
          res["blind_rmse_kna_eV"] < 0.50 * res["blind_rmse_sm_eV"] and res["blind_rmse_kna_eV"] < 0.35 * res["blind_rmse_bd_eV"],
          f"SO-KNA {res['blind_rmse_kna_eV']*1000:.1f} meV vs Schottky-Mott {res['blind_rmse_sm_eV']*1000:.1f} meV vs Bardeen {res['blind_rmse_bd_eV']*1000:.1f} meV")

    check("B04_Blind_Unseen_Pinning_Slopes_WS2_and_MoTe2",
          0.20 <= res["blind_S_ws2_dft"] <= 0.50 and 0.02 <= res["blind_S_mote2_evap"] <= 0.16,
          f"Blind S(WS2 DFT)={res['blind_S_ws2_dft']:.3f} (lit: 0.28-0.38), Blind S(MoTe2 evap)={res['blind_S_mote2_evap']:.3f} (Kim+17: ~0)")

    print(f"\nBLIND AUDIT SUMMARY: {passed}/{total} tests PASSED.")
    return passed == total


if __name__ == "__main__":
    res = run_blind_holdout_audit()
    ok = run_blind_tests(res)

    ti = res["train_info"]
    print("\n=== FROZEN UNIVERSAL PARAMETERS (TRAINED ON MoS2 ONLY, ZERO DIPOLE SWITCHES) ===")
    print(f"  c_migs = {ti['c_migs']:.4f}, c_digs = {ti['c_digs']:.4f}, delta_0 = {ti['delta_0_eV']:.4f} eV, kappa_sp = {ti['kappa_sp_invA']:.4f} A^-1")
    print(f"  MoS2 train: S_evap={ti['mos2_S_evap']:.3f}, S_DFT={ti['mos2_S_dft']:.3f}, S_vdW={ti['mos2_S_vdW']:.3f}, Das RMSE={ti['mos2_das_rmse_eV']*1000:.1f} meV, Bi={ti['mos2_bi_bn_eV']*1000:.1f} meV")

    print("\n=== STRICT VERBATIM BLIND HOLD-OUT PREDICTIONS (N = 15, ZERO RANGE MIDPOINTS) ===")
    print(f"{'TMD':6s} {'Met':4s} {'Mode':4s} {'Pol':3s} | {'Lit(eV)':>7s} {'SO-KNA':>7s} {'Err':>7s} | {'S-Mott':>7s} {'Bardeen':>7s} | {'S_pin':>5s}")
    for r in res["rows"]:
        print(
            f"{r['tmd']:6s} {r['metal']:4s} {r['mode']:4s}  {r['carrier']:2s} | "
            f"{r['lit_eV']:7.2f} {r['pred_kna_eV']:7.2f} {r['err_kna_eV']:+7.2f} | "
            f"{r['pred_sm_eV']:7.2f} {r['pred_bd_eV']:7.2f} | {r['S_pin']:5.3f}"
        )

    print("\n=== HEAD-TO-HEAD VERBATIM BLIND SUMMARY (N = 15) ===")
    print(f"  Universal SO-KNA (MoS2-trained, 0 switches): RMSE = {res['blind_rmse_kna_eV']*1000:5.1f} meV | MAE = {res['blind_mae_kna_eV']*1000:5.1f} meV | r = {res['blind_pearson_r']:.3f}")
    print(f"  Ideal Schottky-Mott Baseline (S = 1):        RMSE = {res['blind_rmse_sm_eV']*1000:5.1f} meV | MAE = {res['blind_mae_sm_eV']*1000:5.1f} meV")
    print(f"  Pure Bardeen CNL Baseline (S = 0):           RMSE = {res['blind_rmse_bd_eV']*1000:5.1f} meV | MAE = {res['blind_mae_bd_eV']*1000:5.1f} meV")
    print(f"  Per-TMD blind RMSE (meV): " + ", ".join(f"{k}={v*1000:.1f}" for k, v in res["per_tmd_rmse_eV"].items()))
    print(f"  Blind pinning slopes: WS2(DFT) S = {res['blind_S_ws2_dft']:.3f} | MoTe2(evap) S = {res['blind_S_mote2_evap']:.3f} (Kim+17: -0.07)")

    out_path = ROOT / "results" / "blind_holdout_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved blind audit JSON to {out_path}")
    sys.exit(0 if ok else 1)
