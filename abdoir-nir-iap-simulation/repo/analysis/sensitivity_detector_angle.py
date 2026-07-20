#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
אופטימיזציית זווית גלאי — סריקה פרמטרית על בסיס סימולציית FDM
================================================================
קוד זה מבוסס על סימולציית הדיפוזיה (untitled2.py) ומוסיף את זווית
הטיית הגלאי (θ_tilt) כפרמטר חופשי.

פיזיקה:
--------
כאשר הגלאי מוטה בזווית θ_tilt ביחס לנורמל של פני השטח:
  1. פוטונים שיוצאים מהרקמה בזווית θ_exit (ביחס לנורמל) פוגעים
     בגלאי בזווית θ_eff = |θ_exit − θ_tilt| ביחס לנורמל הגלאי.
  2. הרגישות הזוויתית של הגלאי מיושמת על θ_eff (לא על θ_exit).
  3. שטח האיסוף האפקטיבי קטן בגורם cos(θ_tilt) (שטח מוקרן).

פונקציית המטרה:
  sensitivity = |ΔV_out| / ΔIAP   [mV/mmHg]
  (ממוקסמת — רגישות גבוהה = הבחנה טובה יותר בין לחצים)

פלט:
  1. גרף רגישות כפונקציה של זווית הגלאי
  2. גרף V_out vs IAP עבור הזווית האופטימלית
  3. טבלת תוצאות מלאה
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from scipy.interpolate import interp1d
from scipy.optimize import minimize_scalar
import warnings
import os
import math
import sys
import time

# =====================================================================
#  קבועים גלובליים (מועתקים מהקוד המקורי)
# =====================================================================

LED_EMISSION_SPECTRUM_RAW = {
    780: 2,  790: 5,  800: 11, 810: 21, 820: 38, 830: 62, 840: 88,
    850: 100, 860: 85, 870: 58, 880: 30, 890: 12, 900: 5,  910: 2, 920: 1
}

LED_RADIATION_PATTERN = {
    0: 1.00, 1: 0.99, 2: 0.99, 3: 0.98, 4: 0.98, 5: 0.97, 6: 0.97, 7: 0.96, 8: 0.96, 9: 0.95,
    10: 0.95, 11: 0.94, 12: 0.93, 13: 0.92, 14: 0.91, 15: 0.91, 16: 0.90, 17: 0.89, 18: 0.88, 19: 0.88,
    20: 0.88, 21: 0.86, 22: 0.84, 23: 0.83, 24: 0.81, 25: 0.79, 26: 0.77, 27: 0.76, 28: 0.74, 29: 0.72,
    30: 0.70, 31: 0.68, 32: 0.66, 33: 0.64, 34: 0.62, 35: 0.60, 36: 0.58, 37: 0.56, 38: 0.54, 39: 0.52,
    40: 0.50, 41: 0.48, 42: 0.46, 43: 0.44, 44: 0.42, 45: 0.40, 46: 0.38, 47: 0.36, 48: 0.34, 49: 0.32,
    50: 0.30, 51: 0.29, 52: 0.27, 53: 0.26, 54: 0.24, 55: 0.23, 56: 0.21, 57: 0.20, 58: 0.18, 59: 0.17,
    60: 0.15, 61: 0.14, 62: 0.13, 63: 0.12, 64: 0.11, 65: 0.10, 66: 0.09, 67: 0.08, 68: 0.07, 69: 0.06,
    70: 0.05, 71: 0.05, 72: 0.04, 73: 0.04, 74: 0.04, 75: 0.03, 76: 0.03, 77: 0.02, 78: 0.02, 79: 0.02,
    80: 0.02, 81: 0.02, 82: 0.02, 83: 0.01, 84: 0.01, 85: 0.01, 86: 0.01, 87: 0.00, 88: 0.00, 89: 0.00,
    90: 0.00
}

DETECTOR_RESPONSIVITY_AW = {
    780: 9.0, 790: 9.3, 800: 9.4, 810: 9.5, 820: 9.6,
    830: 9.7, 840: 9.8, 850: 9.7, 860: 9.6, 870: 9.5,
    880: 9.3, 890: 9.2, 900: 9.0, 910: 8.8, 920: 8.6
}

DETECTOR_ANGULAR_SENSITIVITY = {
    0: 1.0, 10: 0.99, 20: 0.97, 30: 0.92, 40: 0.84, 50: 0.72,
    60: 0.50, 70: 0.28, 80: 0.10, 90: 0.0
}

# פרמטרים גיאומטריים
SOURCE_DETECTOR_DISTANCE_MM = 3.8
DETECTOR_SIDE_MM = 2.0
LED_POWER_PER_LED_W = 0.012
NUM_LEDS = 2

_det_half_angle = math.atan((DETECTOR_SIDE_MM / 2) / SOURCE_DETECTOR_DISTANCE_MM)
GEOM_CORRECTION_3D = NUM_LEDS * (2 * _det_half_angle) / (2 * math.pi)

LED_TOTAL_POWER_W = LED_POWER_PER_LED_W * NUM_LEDS

# פרמטרי מעגל
V_IN = 0.3
R1_OHM = 48.7
R2_OHM = 10000.0
R3_OHM = 4700.0
R4_OHM = 15000.0
I_LED_A = V_IN * (R3_OHM / (R3_OHM + R2_OHM)) * (1.0 / R1_OHM)

# פרמטרי רשת FDM
N_R = 100
R_MAX_MM = 15.0
N_Z_PER_MM = 40
Z_PADDING_MM = 5.0

# נתיב קובץ נתונים
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in dir() else os.getcwd()
DATA_FILE_NAME = os.path.join(os.path.dirname(__file__), '..', 'data', 'tissue_properties_850nm.xlsx')
TISSUE_DATA_FILE = os.path.join(SCRIPT_DIR, DATA_FILE_NAME)


# =====================================================================
#  פונקציות ליבה (מהקוד המקורי — ללא שינוי)
# =====================================================================

def load_tissue_data(filepath):
    df = pd.read_excel(filepath, engine='openpyxl')
    df.columns = df.columns.str.strip()
    pressure_col = 'Pressure'
    df[pressure_col] = df[pressure_col].astype(str).str.replace('mmHg', '').str.strip()
    df[pressure_col] = pd.to_numeric(df[pressure_col])
    return df


def get_layers_for_pressure(df, pressure):
    PRESSURE_COLUMN = 'Pressure'
    LAYER_COLUMN = 'Layer'
    COL_MU_A = 'mu_a'
    COL_MU_S_PRIME = 'mu_s_prime'
    COL_THICKNESS = 'L_mm'

    tissue_order = [
        'Epidermis', 'Dermis', "Camper's Fascia", "Scarpa's Fascia",
        'Muscle', 'Transversalis Fascia', 'Peritoneum'
    ]
    layers = []
    available_pressures = df[PRESSURE_COLUMN].unique()
    closest_pressure = min(available_pressures, key=lambda x: abs(x - pressure))
    df[LAYER_COLUMN] = df[LAYER_COLUMN].str.strip()
    df_pressure = df[df[PRESSURE_COLUMN] == closest_pressure].set_index(LAYER_COLUMN)

    for tissue_name in tissue_order:
        data = df_pressure.loc[tissue_name]
        mu_a = data[COL_MU_A]
        mu_s_prime = data[COL_MU_S_PRIME]
        thickness = data[COL_THICKNESS]
        D = 1.0 / (3.0 * (mu_a + mu_s_prime)) if (mu_a + mu_s_prime) > 0 else np.inf
        layers.append({
            'name': tissue_name, 'mu_a': mu_a,
            'mu_s_prime': mu_s_prime, 'D': D, 'thickness': thickness
        })
    return layers


def create_interpolators():
    lam_spec = sorted(LED_EMISSION_SPECTRUM_RAW.keys())
    val_spec = [LED_EMISSION_SPECTRUM_RAW[k] for k in lam_spec]
    interp_spectrum = interp1d(lam_spec, val_spec, kind='linear', fill_value="extrapolate")

    ang_patt = sorted(LED_RADIATION_PATTERN.keys())
    val_patt = [LED_RADIATION_PATTERN[k] for k in ang_patt]
    interp_pattern = interp1d(ang_patt, val_patt, kind='linear', fill_value="extrapolate")

    lam_resp = sorted(DETECTOR_RESPONSIVITY_AW.keys())
    val_resp = [DETECTOR_RESPONSIVITY_AW[k] for k in lam_resp]
    interp_responsivity = interp1d(lam_resp, val_resp, kind='linear', fill_value="extrapolate")

    ang_fov = sorted(DETECTOR_ANGULAR_SENSITIVITY.keys())
    val_fov = [DETECTOR_ANGULAR_SENSITIVITY[k] for k in ang_fov]
    interp_det_fov = interp1d(ang_fov, val_fov, kind='linear', fill_value="extrapolate")

    return interp_spectrum, interp_pattern, interp_responsivity, interp_det_fov


def run_fdm_simulation(layers, r_grid, z_grid):
    dr = r_grid[1] - r_grid[0]
    dz = z_grid[1] - z_grid[0]
    N_r_local = len(r_grid)
    N_z = len(z_grid)
    N_total = N_r_local * N_z

    A = lil_matrix((N_total, N_total), dtype=float)
    B = np.zeros(N_total, dtype=float)

    mu_a_vec = np.zeros(N_z)
    D_vec = np.zeros(N_z)

    current_z = 0.0
    z_end_idx = 0
    for layer in layers:
        z_start_idx = int(np.round(current_z / dz))
        if layer['thickness'] <= 0:
            continue
        current_z += layer['thickness']
        z_end_idx = int(np.round(current_z / dz))
        if z_end_idx >= N_z:
            z_end_idx = N_z - 1
            if z_start_idx >= z_end_idx:
                z_start_idx = z_end_idx - 1
        mu_a_vec[z_start_idx:z_end_idx] = layer['mu_a']
        D_vec[z_start_idx:z_end_idx] = layer['D']

    if z_end_idx < N_z:
        mu_a_vec[z_end_idx:] = layers[-1]['mu_a']
        D_vec[z_end_idx:] = layers[-1]['D']

    mu_t_layer1 = layers[0]['mu_a'] + layers[0]['mu_s_prime']
    z0 = 1.0 / mu_t_layer1 if mu_t_layer1 > 0 else dz
    j0 = int(np.round(z0 / dz))
    j0 = max(1, min(j0, N_z - 2))

    k_source = 0 * N_z + j0
    B[k_source] = -1.0

    for i in range(N_r_local):
        for j in range(N_z):
            k = i * N_z + j
            if j == 0 or j == N_z - 1 or i == N_r_local - 1:
                A[k, k] = 1.0
                B[k] = 0.0
                continue
            mu_a = mu_a_vec[j]
            D_j_plus = D_vec[j+1] if (D_vec[j] * D_vec[j+1] == 0) else 2*D_vec[j]*D_vec[j+1]/(D_vec[j]+D_vec[j+1])
            D_j_minus = D_vec[j-1] if (D_vec[j] * D_vec[j-1] == 0) else 2*D_vec[j]*D_vec[j-1]/(D_vec[j]+D_vec[j-1])
            D_i = D_vec[j]
            term_z_plus = D_j_plus / (dz**2)
            term_z_minus = D_j_minus / (dz**2)
            if i == 0:
                term_r = 4.0 * D_i / (dr**2)
                A[k, k] = -term_r - term_z_plus - term_z_minus - mu_a
                A[k, (i+1)*N_z + j] = term_r
                A[k, i*N_z + (j+1)] = term_z_plus
                A[k, i*N_z + (j-1)] = term_z_minus
            else:
                r = r_grid[i]
                term_r1 = D_i / (dr**2)
                term_r2 = D_i / (2.0 * r * dr)
                A[k, k] = -2.0*term_r1 - term_z_plus - term_z_minus - mu_a
                A[k, (i+1)*N_z + j] = term_r1 + term_r2
                A[k, (i-1)*N_z + j] = term_r1 - term_r2
                A[k, i*N_z + (j+1)] = term_z_plus
                A[k, i*N_z + (j-1)] = term_z_minus

    A = A.tocsc()
    Phi_vec = spsolve(A, B)
    Phi_2D = Phi_vec.reshape((N_r_local, N_z))

    D_surface = layers[0]['D']
    R_r = D_surface * Phi_2D[:, 1] / dz
    R_r[R_r < 0] = 0.0
    return R_r


# =====================================================================
#  פונקציית V_out עם תלות בזווית הגלאי (הפונקציה החדשה)
# =====================================================================

def calculate_v_out_with_tilt(df_tissue, pressure, wavelengths, interp_funcs,
                              theta_tilt_deg=0.0):
    """
    מחשב V_out עבור לחץ IAP נתון וזווית הטיית גלאי θ_tilt.

    θ_tilt_deg : זווית הטיית הגלאי [מעלות] ביחס לנורמל לפני השטח.
                 0° = גלאי מאונך לרקמה (כמו במקור).
                 θ > 0 = גלאי מוטה לכיוון מקור האור (מגדיל איסוף
                         של פוטונים בזוויות גבוהות יותר).

    הפיזיקה:
      פוטון שיוצא מהרקמה בזווית θ_exit ביחס לנורמל פוגע בגלאי
      בזווית אפקטיבית:
          θ_eff = |θ_exit − θ_tilt|
      הרגישות הזוויתית של הגלאי מיושמת על θ_eff.
      בנוסף, השטח האפקטיבי של הגלאי קטן ב-cos(θ_tilt).
    """
    interp_spectrum, interp_pattern, interp_responsivity, interp_det_fov = interp_funcs

    # 1. שכבות
    layers = get_layers_for_pressure(df_tissue, pressure)

    # 2. רשת
    total_thickness = sum(l['thickness'] for l in layers)
    if total_thickness <= 0:
        return 0.0
    z_max = total_thickness + Z_PADDING_MM
    N_z = max(2, int(np.ceil(z_max * N_Z_PER_MM)))
    z_grid, dz = np.linspace(0, z_max, N_z, retstep=True)
    r_grid, dr = np.linspace(0, R_MAX_MM, N_R, retstep=True)
    if dr == 0:
        dr = 1.0

    # 3. FDM
    R_r = run_fdm_simulation(layers, r_grid, z_grid)
    if R_r is None:
        return 0.0

    # 4. איסוף אור על פני הגלאי — עם הטייה
    r_det_min = max(0, SOURCE_DETECTOR_DISTANCE_MM - DETECTOR_SIDE_MM / 2.0)
    r_det_max = SOURCE_DETECTOR_DISTANCE_MM + DETECTOR_SIDE_MM / 2.0
    mask = (r_grid >= r_det_min) & (r_grid <= r_det_max)
    r_det = r_grid[mask]
    R_det = R_r[mask]

    try:
        z_eff = layers[0]['thickness'] + layers[1]['thickness'] / 2.0
        if z_eff <= 0:
            z_eff = 1.0
    except Exception:
        z_eff = 1.0

    theta_tilt_rad = np.radians(theta_tilt_deg)

    if len(r_det) < 2:
        P_D_prime = 0.0
    else:
        R_det_weighted = np.zeros_like(R_det)
        for i, r in enumerate(r_det):
            # זווית יציאה של הפוטון ביחס לנורמל של פני השטח
            theta_exit_rad = np.arctan(r / z_eff)
            theta_exit_deg = np.degrees(theta_exit_rad)

            # === הטיית הגלאי: זווית אפקטיבית על הגלאי ===
            theta_eff_deg = abs(theta_exit_deg - theta_tilt_deg)

            # אם הזווית האפקטיבית > 90° הפוטון לא נקלט
            if theta_eff_deg >= 90.0:
                fov_factor = 0.0
            else:
                fov_factor = float(interp_det_fov(theta_eff_deg))
                fov_factor = max(fov_factor, 0.0)

            R_det_weighted[i] = R_det[i] * fov_factor

        # תיקון שטח מוקרן: cos(θ_tilt)
        cos_tilt = np.cos(theta_tilt_rad)
        integral_r = DETECTOR_SIDE_MM * cos_tilt * R_det_weighted
        P_D_prime = np.trapz(integral_r, r_det)

    R_eff_base = P_D_prime

    # 5. דפוס קרינת LED
    r_d_center = SOURCE_DETECTOR_DISTANCE_MM
    theta_eff_rad = np.arctan(r_d_center / z_eff)
    theta_eff_deg_led = min(np.degrees(theta_eff_rad), 90.0)
    pattern_factor = float(interp_pattern(theta_eff_deg_led))

    R_eff_total = R_eff_base * pattern_factor
    if R_eff_total < 0:
        R_eff_total = 0.0

    # 6. חישוב V_out
    raw_spectrum_vals = np.array([LED_EMISSION_SPECTRUM_RAW[lam] for lam in wavelengths])
    norm_factor = np.sum(raw_spectrum_vals)
    if norm_factor == 0:
        norm_factor = 1.0
    norm_spectrum = raw_spectrum_vals / norm_factor

    RESPONSIVITY_PEAK_AW = 0.55
    resp_vals = np.array([float(interp_responsivity(lam)) for lam in wavelengths])
    resp_peak = np.max(resp_vals) if np.max(resp_vals) > 0 else 1.0
    resp_normalized = resp_vals / resp_peak

    spectral_integral = np.sum(norm_spectrum * resp_normalized)
    P_detected = R_eff_total * LED_TOTAL_POWER_W * GEOM_CORRECTION_3D
    I_photosensor = P_detected * spectral_integral * RESPONSIVITY_PEAK_AW
    v_out = I_photosensor * R4_OHM

    return v_out


# =====================================================================
#  אופטימיזציה ראשית
# =====================================================================

def run_angle_optimization():
    print("=" * 70)
    print("  אופטימיזציית זווית גלאי — סריקה פרמטרית")
    print("=" * 70)

    # 1. טעינת נתונים
    df_tissue = load_tissue_data(TISSUE_DATA_FILE)
    if df_tissue is None:
        print(f"שגיאה: לא ניתן לטעון את {TISSUE_DATA_FILE}")
        return
    print(f"נתוני רקמות נטענו מ-'{DATA_FILE_NAME}'")

    interp_funcs = create_interpolators()
    wavelengths = np.array(sorted(LED_EMISSION_SPECTRUM_RAW.keys()))
    iap_values = np.sort(df_tissue['Pressure'].unique())
    print(f"לחצים זמינים: {iap_values} mmHg")

    # 2. טווח סריקת זוויות
    theta_tilt_range = np.arange(0, 16, 1)  # 0° עד 15° בצעדים של 1°
    print(f"סורק זוויות גלאי: {theta_tilt_range[0]}° – {theta_tilt_range[-1]}°")
    print("-" * 70)

    # 3. מטריצת תוצאות: [theta × IAP]
    V_REF = 0.931  # V — קיבוע כמו במקור

    results = {}  # theta -> list of calibrated V_out
    sensitivities = []
    dynamic_ranges = []
    snr_metrics = []

    t_start = time.time()

    for idx, theta in enumerate(theta_tilt_range):
        vout_raw = []
        for iap in iap_values:
            v = calculate_v_out_with_tilt(df_tissue, iap, wavelengths,
                                          interp_funcs, theta_tilt_deg=theta)
            vout_raw.append(v)

        # קיבוע: V_out(IAP_min) = V_REF
        raw_v0 = vout_raw[0]
        if raw_v0 > 0:
            cal = V_REF / raw_v0
        else:
            cal = 1.0
        vout_cal = [v * cal for v in vout_raw]
        results[theta] = vout_cal

        # מטריקות
        vout_arr = np.array(vout_cal)
        dyn_range = vout_arr.max() - vout_arr.min()
        dynamic_ranges.append(dyn_range * 1000)  # mV

        # רגישות = שיפוע לינארי |ΔV/ΔIAP| [mV/mmHg]
        if len(iap_values) > 1:
            coeffs = np.polyfit(iap_values, vout_arr, 1)
            slope = abs(coeffs[0]) * 1000  # mV/mmHg
        else:
            slope = 0.0
        sensitivities.append(slope)

        # SNR פשוט: dynamic range / std(residuals from linear fit)
        if len(iap_values) > 2:
            fit_vals = np.polyval(coeffs, iap_values)
            residuals_std = np.std(vout_arr - fit_vals) * 1000  # mV
            snr = dyn_range * 1000 / residuals_std if residuals_std > 0 else 0.0
        else:
            snr = 0.0
            residuals_std = 0.0
        snr_metrics.append(snr)

        elapsed = time.time() - t_start
        pct = (idx + 1) / len(theta_tilt_range) * 100
        print(f"  θ={theta:4.0f}°  |  sensitivity={slope:.4f} mV/mmHg  |  "
              f"ΔV={dyn_range*1000:.2f} mV  |  linearity SNR={snr:.1f}  |  "
              f"[{pct:.0f}% — {elapsed:.0f}s]")

    # 4. מציאת הזווית האופטימלית
    idx_best_sens = np.argmax(sensitivities)
    theta_opt = theta_tilt_range[idx_best_sens]
    best_sens = sensitivities[idx_best_sens]
    best_dyn = dynamic_ranges[idx_best_sens]

    print("\n" + "=" * 70)
    print(f"  תוצאת האופטימיזציה:")
    print(f"  זווית אופטימלית: θ_tilt = {theta_opt}°")
    print(f"  רגישות מקסימלית: {best_sens:.4f} mV/mmHg")
    print(f"  טווח דינמי: {best_dyn:.2f} mV")
    print("=" * 70)

    # 5. טבלת השוואה: θ=0° (מקור) vs θ_opt
    print(f"\n{'IAP [mmHg]':>12} | {'V_out @ 0°':>14} | {'V_out @ '+str(theta_opt)+'°':>14}")
    print("-" * 48)
    for i, iap in enumerate(iap_values):
        v0 = results[0][i]
        v_opt = results[theta_opt][i]
        print(f"{iap:12.0f} | {v0:14.4f} | {v_opt:14.4f}")

    # =====================================================================
    #  גרפים
    # =====================================================================

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # --- (a) רגישות vs זווית ---
    ax = axes[0, 0]
    ax.plot(theta_tilt_range, sensitivities, 'b.-', linewidth=2, markersize=6)
    ax.axvline(theta_opt, color='r', linestyle='--', alpha=0.7,
               label=f'Optimal: {theta_opt}°')
    ax.set_xlabel('Detector Tilt Angle  $\\theta_{tilt}$  [°]', fontsize=12)
    ax.set_ylabel('Sensitivity  |$\\Delta V_{out}/\\Delta$IAP|  [mV/mmHg]', fontsize=12)
    ax.set_title('(a) Sensitivity vs. Detector Tilt Angle', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.5)

    # --- (b) טווח דינמי vs זווית ---
    ax = axes[0, 1]
    ax.plot(theta_tilt_range, dynamic_ranges, 'g.-', linewidth=2, markersize=6)
    ax.axvline(theta_opt, color='r', linestyle='--', alpha=0.7,
               label=f'Optimal: {theta_opt}°')
    ax.set_xlabel('Detector Tilt Angle  $\\theta_{tilt}$  [°]', fontsize=12)
    ax.set_ylabel('Dynamic Range  $\\Delta V$  [mV]', fontsize=12)
    ax.set_title('(b) Dynamic Range vs. Detector Tilt Angle', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.5)

    # --- (c) V_out vs IAP לזוויות נבחרות ---
    ax = axes[1, 0]
    angles_to_plot = [0, theta_opt]
    # הוסף גם כמה זוויות ביניים
    for extra in [5, 10, 15]:
        if extra not in angles_to_plot and extra in results:
            angles_to_plot.append(extra)
    angles_to_plot = sorted(set(angles_to_plot))

    colors = plt.cm.viridis(np.linspace(0, 0.9, len(angles_to_plot)))
    for angle, color in zip(angles_to_plot, colors):
        lw = 2.5 if angle == theta_opt else 1.2
        ls = '-' if angle == theta_opt else '--'
        label = f'θ={angle}°' + (' (optimal)' if angle == theta_opt else '')
        ax.plot(iap_values, results[angle], color=color, linewidth=lw,
                linestyle=ls, marker='o', markersize=4, label=label)

    ax.set_xlabel('Intra-Abdominal Pressure (IAP)  [mmHg]', fontsize=12)
    ax.set_ylabel('$V_{out}$  [V]', fontsize=12)
    ax.set_title('(c) $V_{out}$ vs. IAP — Selected Tilt Angles', fontsize=12)
    ax.legend(fontsize=8, loc='best')
    ax.grid(True, linestyle='--', alpha=0.5)

    # --- (d) Linearity SNR vs זווית ---
    ax = axes[1, 1]
    ax.plot(theta_tilt_range, snr_metrics, 'm.-', linewidth=2, markersize=6)
    ax.axvline(theta_opt, color='r', linestyle='--', alpha=0.7,
               label=f'Optimal (sens): {theta_opt}°')
    ax.set_xlabel('Detector Tilt Angle  $\\theta_{tilt}$  [°]', fontsize=12)
    ax.set_ylabel('Linearity SNR  [$\\Delta V$ / $\\sigma_{residual}$]', fontsize=12)
    ax.set_title('(d) Linearity SNR vs. Detector Tilt Angle', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.5)

    plt.suptitle(
        'Detector Tilt Angle Optimization\n'
        f'$d_{{SD}}={SOURCE_DETECTOR_DISTANCE_MM}$ mm, '
        f'Detector {DETECTOR_SIDE_MM}×{DETECTOR_SIDE_MM} mm², '
        f'$R_4={R4_OHM/1000:.0f}$ kΩ',
        fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()

    output_fig = 'detector_angle_optimization.png'
    fig.savefig(output_fig, dpi=150, bbox_inches='tight')
    print(f"\nגרפים נשמרו: {output_fig}")

    # שמירת תוצאות לקובץ CSV
    df_results = pd.DataFrame({
        'theta_tilt_deg': theta_tilt_range,
        'sensitivity_mV_per_mmHg': sensitivities,
        'dynamic_range_mV': dynamic_ranges,
        'linearity_SNR': snr_metrics
    })
    csv_out = 'detector_angle_optimization_results.csv'
    df_results.to_csv(csv_out, index=False)
    print(f"תוצאות מספריות נשמרו: {csv_out}")

    plt.show()
    return theta_opt, results


if __name__ == "__main__":
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    warnings.filterwarnings('ignore', category=pd.errors.DtypeWarning)
    run_angle_optimization()