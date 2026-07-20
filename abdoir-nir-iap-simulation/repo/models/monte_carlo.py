# -*- coding: utf-8 -*-
"""
================================================================================
  Monte-Carlo (MCML-style) reflectometry of a SINGLE equivalent tissue layer
  ------------------------------------------------------------------------------
  פרויקט AbdoIR — הערכת IAP באמצעות רפלקטומטריית NIR ב-850 ננומטר.

  במקום לסמלץ 7 שכבות נפרדות, כל הקיר הבטני מקופל לשכבה הומוגנית אחת:
      • עובי   L_eff = Σ Lᵢ                         (סכום עובי כל השכבות)
      • תכונה  p_eff = Σ(pᵢ·Lᵢ) / Σ Lᵢ              (ממוצע משוקלל לפי עובי)
        עבור p ∈ {μ_a, μ_s, μ_s', n}. המיצוע המשוקלל משמר את העומק
        האופטי הכולל Σ μᵢ·Lᵢ — הבחירה הפיזיקלית הנכונה.
      • g_eff = 1 − μ_s'_eff / μ_s_eff

  שיטה:
    סימולציית הולכת פוטונים סטוכסטית בסגנון MCML (Wang–Jacques–Zheng 1995),
    "hop–drop–spin" עם פיזור Henyey–Greenstein והחזרות Fresnel בגבולות.
    הפלט: רפלקטנס דיפוזי מרחבי R(r). אות הגלאי נקרא במרחק SDS = 3.8 מ"מ
    ומכויל ל-V_out לפי עוגן ניסויי (0.925 V ב-5 mmHg, כמו בדו"ח).

  האצה (use_similarity=True, ברירת מחדל):
    בגלל הבליעה הנמוכה (μ_a≈0.008) הולכת הפוטונים המלאה איטית מאוד.
    במרחק 3.8 מ"מ (≈6 אורכי מסלול-תחבורה) שולט רק μ_s', ולכן לפי
    "יחס הדמיון" מדיום (μ_s, g) שקול ל-(μ_s'=μ_s(1−g), g=0). זה מאיץ פי ~10
    ותואם את מסקנת הדו"ח ש-μ_s' הוא הפרמטר השולט. ניתן לכבות ולקבל פיזיקה
    מלאה (איטי) עם use_similarity=False.

  שימוש:
      python mc_single_layer_iap.py
================================================================================
"""

import math
import os
import numpy as np
from numba import njit

# ---------------------------------------------------------------------------
# 1) MONTE-CARLO CORE  (JIT-compiled, releases the GIL)
# ---------------------------------------------------------------------------
@njit(nogil=True, cache=True, fastmath=True)
def mc_chunk(n_photons, mu_a, mu_s, g, n_in, n_above, n_below,
             thickness, r_edges, seed, w_thr=1e-4, chance=0.1, z_max=1e30):
    # w_thr / z_max are *speed* knobs:
    #   w_thr  -> Russian-roulette weight threshold (UNBIASED for any value).
    #   z_max  -> kill photons deeper than z_max [mm]. Default 1e30 = OFF (pure
    #             physics). A finite z_max (e.g. 12 mm) skips deep wanderers that
    #             cannot reach the few-mm detector; validated to leave the
    #             *calibrated* V_out(IAP) trend unchanged (<0.05%) while ~2.5x faster.
    """Launch n_photons into a homogeneous slab; return diffuse-reflectance
    weight binned by exit radius, plus total R and bottom transmittance."""
    np.random.seed(seed)
    nbins = r_edges.shape[0] - 1
    rmax = r_edges[nbins]
    bin_w = rmax / nbins
    Rd = np.zeros(nbins)
    R_total = 0.0
    T_total = 0.0
    mu_t = mu_a + mu_s
    rsp = ((n_above - n_in) / (n_above + n_in)) ** 2   # specular at entry

    for _ in range(n_photons):
        w = 1.0 - rsp
        x = 0.0; y = 0.0; z = 0.0
        ux = 0.0; uy = 0.0; uz = 1.0
        alive = True
        while alive:
            s = -math.log(np.random.random()) / mu_t          # HOP
            while True:                                        # consume step, handle z-boundaries
                if uz < 0.0:
                    d_b = (0.0 - z) / uz
                elif uz > 0.0:
                    d_b = (thickness - z) / uz
                else:
                    d_b = 1e30
                if s < d_b:
                    x += s * ux; y += s * uy; z += s * uz
                    break
                x += d_b * ux; y += d_b * uy; z += d_b * uz
                s -= d_b
                nt = n_above if z <= 0.0 else n_below          # Fresnel at boundary
                ca_i = abs(uz)
                sa_i = math.sqrt(max(0.0, 1.0 - ca_i * ca_i))
                sa_t = n_in / nt * sa_i
                if sa_t >= 1.0:
                    Rf = 1.0
                else:
                    ca_t = math.sqrt(max(0.0, 1.0 - sa_t * sa_t))
                    rs = (n_in * ca_i - nt * ca_t) / (n_in * ca_i + nt * ca_t)
                    rp = (n_in * ca_t - nt * ca_i) / (n_in * ca_t + nt * ca_i)
                    Rf = 0.5 * (rs * rs + rp * rp)
                if np.random.random() <= Rf:
                    uz = -uz                                   # internal reflection
                else:
                    if z <= 0.0:                               # escapes top -> reflectance
                        r = math.sqrt(x * x + y * y)
                        R_total += w
                        if r < rmax:
                            ib = int(r / bin_w)
                            if ib >= nbins:
                                ib = nbins - 1
                            Rd[ib] += w
                    else:                                      # escapes bottom -> transmittance
                        T_total += w
                    alive = False
                    break
            if not alive:
                break
            if z > z_max:                                      # depth cutoff (speed)
                break
            w -= w * mu_a / mu_t                               # DROP (implicit capture)
            if g != 0.0:                                       # SPIN (Henyey-Greenstein)
                tmp = (1.0 - g * g) / (1.0 - g + 2.0 * g * np.random.random())
                cost = (1.0 + g * g - tmp * tmp) / (2.0 * g)
            else:
                cost = 2.0 * np.random.random() - 1.0
            cost = min(1.0, max(-1.0, cost))
            sint = math.sqrt(max(0.0, 1.0 - cost * cost))
            psi = 2.0 * math.pi * np.random.random()
            cp = math.cos(psi); sp = math.sin(psi)
            if abs(uz) > 0.99999:
                ux = sint * cp; uy = sint * sp
                uz = cost if uz >= 0.0 else -cost
            else:
                d = math.sqrt(1.0 - uz * uz)
                ux2 = sint * (ux * uz * cp - uy * sp) / d + ux * cost
                uy2 = sint * (uy * uz * cp + ux * sp) / d + uy * cost
                uz2 = -sint * cp * d + uz * cost
                ux = ux2; uy = uy2; uz = uz2
            if w < w_thr:                                      # ROULETTE
                if np.random.random() <= chance:
                    w /= chance
                else:
                    alive = False
    return Rd, R_total, T_total


def run_mc(mu_a, mu_s, g, n_in, thickness, r_edges,
           n_photons, seeds, n_above=1.0, n_below=1.0,
           w_thr=1e-4, z_max=1e30):
    """Sum several fixed-seed chunks. Reusing the SAME `seeds` across IAP
    points implements common random numbers (variance reduction for trends)."""
    per = n_photons // len(seeds)
    Rd = np.zeros(r_edges.shape[0] - 1)
    R_tot = 0.0; T_tot = 0.0; N = 0
    for sd in seeds:
        rd, rt, tt = mc_chunk(per, mu_a, mu_s, g, n_in, n_above, n_below,
                              thickness, r_edges, sd, w_thr, 0.1, z_max)
        Rd += rd; R_tot += rt; T_tot += tt; N += per
    return Rd, R_tot / N, T_tot / N, N


# ---------------------------------------------------------------------------
# 2) DIFFUSION-THEORY REFERENCE  (Farrell–Patterson–Wilson 1992, ref [10])
# ---------------------------------------------------------------------------
def farrell_Rr(rho, mu_a, mu_sp, n_rel):
    mu_tp = mu_a + mu_sp
    mu_eff = math.sqrt(3.0 * mu_a * mu_tp)
    D = 1.0 / (3.0 * mu_tp)
    z0 = 1.0 / mu_tp
    Reff = -1.440 / n_rel**2 + 0.710 / n_rel + 0.668 + 0.0636 * n_rel
    A = (1.0 + Reff) / (1.0 - Reff)
    zb = 2.0 * A * D
    out = np.zeros_like(rho)
    for i, r in enumerate(rho):
        r1 = math.sqrt(z0**2 + r**2)
        r2 = math.sqrt((z0 + 2.0 * zb)**2 + r**2)
        t1 = z0 * (mu_eff + 1.0 / r1) * math.exp(-mu_eff * r1) / r1**2
        t2 = (z0 + 2.0 * zb) * (mu_eff + 1.0 / r2) * math.exp(-mu_eff * r2) / r2**2
        out[i] = (t1 + t2) / (4.0 * math.pi)
    return out


# ---------------------------------------------------------------------------
# 3) DATA: parse layers and collapse to one thickness-weighted layer
# ---------------------------------------------------------------------------
def load_layers(xlsx_path, sheet="850_nm"):
    import openpyxl
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws = wb[sheet]
    rows = list(ws.iter_rows(values_only=True))
    pressures = [c for c in rows[0][2:] if c is not None]

    def ptype(p):
        p = str(p)
        if 'mu_a' in p:  return 'mu_a'
        if "mu_s'" in p: return 'mu_sp'
        if 'mu_s' in p:  return 'mu_s'
        if p.strip() == 'n': return 'n'
        if p.strip().startswith('L'): return 'L'
        return None

    data = {}
    order = []
    for r in rows[1:]:
        layer, param = r[0], r[1]
        if layer is None:
            continue
        pt = ptype(param)
        if pt is None:
            continue
        if layer not in data:
            data[layer] = {}; order.append(layer)
        data[layer][pt] = [float(v) for v in r[2:2 + len(pressures)]]
    return pressures, order, data


def collapse(data, layers, col):
    """Thickness-weighted effective single-layer properties at pressure index col."""
    L = np.array([data[l]['L'][col] for l in layers])
    eff = {}
    for k in ('mu_a', 'mu_s', 'mu_sp', 'n'):
        v = np.array([data[l][k][col] for l in layers])
        eff[k] = float(np.sum(v * L) / np.sum(L))
    eff['L_total'] = float(np.sum(L))
    eff['g'] = 1.0 - eff['mu_sp'] / eff['mu_s']
    return eff


# ---------------------------------------------------------------------------
# 4) MAIN: IAP sweep at 850 nm  ->  V_out vs IAP
# ---------------------------------------------------------------------------
def main(xlsx_path=os.path.join(os.path.dirname(__file__), '..', 'data', 'tissue_properties_spectral.xlsx'),
         sheet="850_nm",
         sds_mm=3.8,            # source-detector separation (AbdoIR reference)
         det_halfwidth=0.30,    # detector window [SDS-Δ, SDS+Δ] for readout
         n_photons=2_400_000,   # photons per IAP point
         use_similarity=True,   # True: (μs',g=0) fast ; False: (μs,g) full physics (slow)
         v_ref=0.925,           # experimental V_out at the calibration anchor
         anchor_idx=0,          # 0 = lowest IAP (5 mmHg)
         w_thr=1e-4,            # roulette threshold (speed; unbiased)
         z_max=1e30,            # depth cutoff in mm (speed; 1e30 = off / pure physics)
         seeds=(101, 102, 103, 104),   # fixed across IAP -> common random numbers
         out_prefix="mc_single_layer"):

    pressures, layers, data = load_layers(xlsx_path, sheet)
    iap = np.array([float(p.split()[0]) for p in pressures])
    r_edges = np.linspace(0.0, 12.0, 121)        # 0.1 mm radial bins
    rc = 0.5 * (r_edges[:-1] + r_edges[1:])
    area = math.pi * (r_edges[1:]**2 - r_edges[:-1]**2)
    seeds = list(seeds)                          # fixed -> common random numbers
    det = (rc >= sds_mm - det_halfwidth) & (rc <= sds_mm + det_halfwidth)

    mode_str = "similarity (mu_s', g=0)" if use_similarity else "FULL (mu_s, g)"
    head = "IAP    L_eff    mu_a     mu_s    mu_s'      g      n   Rdiff   R_det[/mm2]"
    print(f"Sheet={sheet}  SDS={sds_mm} mm  photons/pt={n_photons:,}  mode={mode_str}")
    print("-" * 96)
    print(head)

    rows = []
    profiles = []
    for ci, p in enumerate(iap):
        e = collapse(data, layers, ci)
        if use_similarity:
            ms, gg = e['mu_sp'], 0.0
        else:
            ms, gg = e['mu_s'], e['g']
        Rd, Rdiff, T, N = run_mc(e['mu_a'], ms, gg, e['n'], e['L_total'],
                                 r_edges, n_photons, seeds,
                                 w_thr=w_thr, z_max=z_max)
        Rr = Rd / (N * area)                      # reflectance per unit area
        R_det = float(np.mean(Rr[det]))           # detector readout at SDS
        profiles.append(Rr)
        rows.append((p, e['L_total'], e['mu_a'], e['mu_s'], e['mu_sp'],
                     e['g'], e['n'], Rdiff, R_det))
        print(f"{p:4.0f} {e['L_total']:7.3f} {e['mu_a']:7.4f} {e['mu_s']:8.4f} "
              f"{e['mu_sp']:7.4f} {e['g']:6.3f} {e['n']:6.4f} {Rdiff:7.4f} {R_det:12.4e}")

    rows = np.array(rows)
    R_det = rows[:, 8]
    v_out = v_ref * R_det / R_det[anchor_idx]     # calibrate to experiment

    # linear regression V_out vs IAP
    A = np.vstack([iap, np.ones_like(iap)]).T
    slope, intercept = np.linalg.lstsq(A, v_out, rcond=None)[0]
    pred = slope * iap + intercept
    ss_res = np.sum((v_out - pred)**2)
    ss_tot = np.sum((v_out - v_out.mean())**2)
    r2 = 1.0 - ss_res / ss_tot
    rel_change = (v_out[-1] - v_out[0]) / v_out[0] * 100.0

    print("-" * 96)
    print(f"slope = {slope*1000:.2f} mV/mmHg    R^2 = {r2:.4f}    "
          f"total relative change (5->15 mmHg) = {rel_change:+.2f} %")

    np.savez(out_prefix + "_results.npz",
             iap=iap, table=rows, v_out=v_out, rc=rc, profiles=np.array(profiles),
             slope=slope, intercept=intercept, r2=r2, sds=sds_mm,
             det_halfwidth=det_halfwidth, use_similarity=use_similarity)

    # CSV
    import csv
    with open(out_prefix + "_results.csv", "w", newline="") as f:
        wri = csv.writer(f)
        wri.writerow(["IAP_mmHg", "L_eff_mm", "mu_a", "mu_s", "mu_sp", "g", "n",
                      "R_diffuse_total", "R_det_per_mm2", "V_out_calibrated_V"])
        for k in range(len(iap)):
            wri.writerow([f"{x:.6g}" for x in list(rows[k]) + [v_out[k]]])

    return dict(iap=iap, rows=rows, v_out=v_out, rc=rc, profiles=profiles,
                slope=slope, intercept=intercept, r2=r2, sds=sds_mm, det=det,
                rel_change=rel_change)


if __name__ == "__main__":
    # High-statistics run: 10M photons/point with validated speed knobs
    # (roulette w_thr=5e-3 + depth cutoff z_max=12 mm). Both leave the
    # calibrated V_out(IAP) trend unchanged; together ~2.5x faster.
    res = main(n_photons=10_000_000, w_thr=5e-3, z_max=12.0)

