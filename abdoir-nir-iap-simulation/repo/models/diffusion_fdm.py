#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
סימולציית FDM להחזרת אור NIR מרקמות ביולוגיות מרובדות
================================================================
מטרת הקוד היא לבצע סימולציה של החזרת אור (Reflectance) בתחום ה-NIR
דרך מודל רב-שכבתי של רקמות ביולוגיות.

הקוד כולל:
1. פתרון FDM של משוואת הדיפוזיה.
2. טעינת תכונות אופטיות תלויות-לחץ מקובץ Excel (פורמט ארוך).
3. חישוב V_out סופי והצגת גרף V_out כפונקציה של IAP.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix, csc_matrix 
from scipy.sparse.linalg import spsolve
from scipy.interpolate import interp1d
import sys
import warnings
import os 

# --- קבועים גלובליים ונתוני המערכת ---

# נתוני רכיבים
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

# פרמטרים גיאומטריים ופיזיקליים
SOURCE_DETECTOR_DISTANCE_MM = 3.8
DETECTOR_SIDE_MM = 2.0        # גלאי ריבועי 2mm × 2mm (ADPD2211)
LED_POWER_PER_LED_W = 0.012  # 12 mW לכל LED בנפרד (E_e = 12 mW/mm² לפי המאמר)
NUM_LEDS = 2                  # שני מקורות אור — כמו במכשיר האמיתי

# === תיקון גיאומטרי 2D→3D לגלאי מרובע ===
#
# ה-FDM הגלילי מחשב שטף דרך **טבעות** (annular rings) עם גורם 2π·r.
# הגלאי האמיתי הוא **ריבוע** של 2mm × 2mm ממורכז במרחק d=3.8mm מה-LED.
#
# אורך המיתר האזימוטלי של הריבוע ברדיוס r (בקירוב לr ≈ d):
#   L_chord(r) ≈ DETECTOR_SIDE_MM  (הצלע הניצבת לציר מקור-גלאי)
#
# לכן יש להחליף בחישוב האינטגרל:
#   2π·r  →  DETECTOR_SIDE_MM          (ראה שימוש בפונקציה calculate_spectral_v_out)
#
# מקדם התיקון האזימוטלי (לנורמליזציית ה-FDM):
#   C_3D = NUM_LEDS × 2·arctan((a/2)/d) / (2π)
#   a = DETECTOR_SIDE_MM = 2mm, d = 3.8mm
import math as _math
_det_half_angle = _math.atan((DETECTOR_SIDE_MM / 2) / SOURCE_DETECTOR_DISTANCE_MM)
GEOM_CORRECTION_3D = NUM_LEDS * (2 * _det_half_angle) / (2 * _math.pi)
# = 2 × 2·arctan(1/3.8) / 2π ≈ 2 × 0.510 / 6.283 ≈ 0.162

LED_TOTAL_POWER_W = LED_POWER_PER_LED_W * NUM_LEDS  # 24 mW סה"כ

# === פרמטרי המעגל לפי המאמר ===
# V_out = I_photosensor * R4
# I_LED = Vin * (R3/(R3+R2)) * (1/R1) = Vin/152Ω ≈ 2mA  (Eq. 1 במאמר)
V_IN = 0.3          # [V]  - מתח כניסה (qqוין = 0.3V במאמר)
R1_OHM = 48.7       # [Ω]  - נגד קביעת זרם LED
R2_OHM = 10000.0    # [Ω]  - מחלק מתח (10kΩ)
R3_OHM = 4700.0     # [Ω]  - מחלק מתח (4.7kΩ)
R4_OHM = 15000.0    # [Ω]  - נגד המרת זרם→מתח של הפוטוסנסור (15kΩ במאמר)

# I_LED מחושב לפי נוסחה (1) במאמר:
I_LED_A = V_IN * (R3_OHM / (R3_OHM + R2_OHM)) * (1.0 / R1_OHM)  # ≈ 2 mA

# פרמטרים של רשת ה-FDM
N_R = 100
R_MAX_MM = 15.0
N_Z_PER_MM = 40
Z_PADDING_MM = 5.0

# === הגדרת נתיב הקובץ ===
try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    SCRIPT_DIR = os.getcwd() 

DATA_FILE_NAME = os.path.join(os.path.dirname(__file__), '..', 'data', 'tissue_properties_850nm.xlsx') 
TISSUE_DATA_FILE = os.path.join(SCRIPT_DIR, DATA_FILE_NAME)


def load_tissue_data(filepath):
    """
    טוען את נתוני הרקמות מקובץ Excel.
    כולל תיקון לניקוי עמודת הלחץ.
    """
    try:
        df = pd.read_excel(filepath, engine='openpyxl') 
        
        # ודא ששמות העמודות נקיים מרווחים
        df.columns = df.columns.str.strip()
        
        # === תיקון 1: ניקוי עמודת הלחץ ===
        pressure_col = 'Pressure' 
        
        if pressure_col not in df.columns:
            raise KeyError(f"עמודת הלחץ '{pressure_col}' לא נמצאה בקובץ.")
            
        df[pressure_col] = df[pressure_col].astype(str).str.replace('mmHg', '').str.strip()
        df[pressure_col] = pd.to_numeric(df[pressure_col])
        
        return df
    except FileNotFoundError:
        print(f"שגיאה: הקובץ לא נמצא: {filepath}")
        return None
    except ImportError:
        print("\n*** שגיאת תלות חסרה ***")
        print("כדי לקרוא קבצי Excel, יש להתקין את חבילת 'openpyxl'.")
        print("אנא הרץ: pip install openpyxl")
        return None
    except Exception as e:
        print(f"שגיאה בטעינת הקובץ: {e}")
        return None


def get_layers_for_pressure(df, pressure):
    """
    מחלץ נתוני שכבות עבור לחץ IAP נתון מהקובץ בפורמט "ארוך".
    """
    
    # הגדרות עמודות מבוססות על פלט השגיאה
    PRESSURE_COLUMN = 'Pressure'
    LAYER_COLUMN = 'Layer'
    COL_MU_A = 'mu_a'
    COL_MU_S_PRIME = 'mu_s_prime'
    COL_THICKNESS = 'L_mm' # הנחה ש-L_mm הוא העובי

    # === התיקון הקריטי נמצא כאן ===
    # רשימה זו תואמת כעת לפלט השגיאה שקיבלת
    tissue_order = [
        'Epidermis',
        'Dermis',
        "Camper's Fascia",
        "Scarpa's Fascia",
        'Muscle',
        'Transversalis Fascia',
        'Peritoneum'
    ]
    # === סוף התיקון ===
    
    layers = []

    # 1. מצא את הלחץ הקרוב ביותר
    available_pressures = df[PRESSURE_COLUMN].unique()
    closest_pressure = min(available_pressures, key=lambda x: abs(x - pressure))
    
    if abs(closest_pressure - pressure) > 0.1:
        warnings.warn(f"לחץ {pressure} לא קיים. משתמש בלחץ הקרוב ביותר: {closest_pressure} mmHg")
        
    # 2. סנן את ה-DataFrame הראשי ללחץ הרצוי
    df_pressure = df[df[PRESSURE_COLUMN] == closest_pressure]
    
    if df_pressure.empty:
        raise ValueError(f"לא נמצאו נתונים כלל עבור לחץ {closest_pressure} mmHg")

    # 3. הפוך את עמודת 'Layer' לאינדקס לחיפוש מהיר
    try:
        # ננקה רווחים מיותרים משמות השכבות לפני הפיכה לאינדקס
        df[LAYER_COLUMN] = df[LAYER_COLUMN].str.strip()
        df_pressure = df[df[PRESSURE_COLUMN] == closest_pressure].set_index(LAYER_COLUMN)
    except KeyError:
        raise KeyError(f"העמודה '{LAYER_COLUMN}' לא נמצאה בקובץ ה-Excel.")

    # 4. בנה את רשימת השכבות לפי הסדר
    for tissue_name in tissue_order:
        try:
            # שלוף את השורה הרלוונטית (לפי שם הרקמה)
            data = df_pressure.loc[tissue_name]
            
            # שלוף את הנתונים מהעמודות הנכונות
            mu_a = data[COL_MU_A]
            mu_s_prime = data[COL_MU_S_PRIME]
            thickness = data[COL_THICKNESS]
            
            # 5. חשב פרמטרים פיזיקליים
            if (mu_a + mu_s_prime) == 0:
                D = np.inf
            else:
                D = 1.0 / (3.0 * (mu_a + mu_s_prime))
                
            layers.append({
                'name': tissue_name,
                'mu_a': mu_a,
                'mu_s_prime': mu_s_prime,
                'D': D,
                'thickness': thickness
            })
        
        except KeyError as e:
            if tissue_name not in df_pressure.index:
                print(f"\n*** שגיאת הגדרת שכבות ***")
                print(f"הקוד חיפש את השכבה '{tissue_name}' ולא מצא אותה בלחץ {closest_pressure} mmHg.")
                print(f"השכבות הזמינות בקובץ שלך הן: {list(df_pressure.index)}")
                print(f"אנא ודא שהרשימה 'tissue_order' בפונקציה 'get_layers_for_pressure' תואמת בדיוק (כולל אותיות גדולות/קטנות וסימנים).")
            else:
                print(f"שגיאת עמודה: לא נמצאה עמודה {e}. ודא שהעמודות '{COL_MU_A}', '{COL_MU_S_PRIME}', '{COL_THICKNESS}' קיימות.")
            raise
        except Exception as e:
            print(f"שגיאה לא צפויה בעיבוד שכבת '{tissue_name}': {e}")
            raise

    return layers

def create_interpolators():
    """
    יוצר פונקציות אינטרפולציה עבור נתוני הרכיבים.
    (ללא שינוי)
    """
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
    """
    הפונקציה המרכזית לפתרון FDM של משוואת הדיפוזיה ב-2D (r,z).
    (ללא שינוי)
    """
    dr = r_grid[1] - r_grid[0]
    dz = z_grid[1] - z_grid[0]
    N_r = len(r_grid)
    N_z = len(z_grid)
    N_total = N_r * N_z
    
    try:
        sys.setrecursionlimit(N_total + 100)
    except Exception as e:
        warnings.warn(f"לא ניתן לשנות מגבלת רקורסיה: {e}")

    A = lil_matrix((N_total, N_total), dtype=float)
    B = np.zeros(N_total, dtype=float)
    
    mu_a_vec = np.zeros(N_z)
    D_vec = np.zeros(N_z)
    
    current_z = 0.0
    z_end_idx = 0 
    for layer in layers:
        z_start_idx = int(np.round(current_z / dz))
        # הגנה מפני עובי אפס
        if layer['thickness'] <= 0:
            warnings.warn(f"שכבת '{layer['name']}' היא בעובי 0 או שלילי. מדלג עליה.")
            continue
            
        current_z += layer['thickness']
        z_end_idx = int(np.round(current_z / dz))
        
        # הגנה מפני חריגה מהרשת (אם N_Z_PER_MM נמוך מדי)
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
    if j0 == 0: j0 = 1 
    if j0 >= N_z: j0 = N_z - 2 
    
    k_source = 0 * N_z + j0
    B[k_source] = -1.0
    
    for i in range(N_r):
        for j in range(N_z):
            k = i * N_z + j
            
            if j == 0 or j == N_z - 1 or i == N_r - 1:
                A[k, k] = 1.0
                B[k] = 0.0
                continue
                
            mu_a = mu_a_vec[j]
            D_j_plus = D_vec[j+1] if (D_vec[j] * D_vec[j+1] == 0) else 2*D_vec[j]*D_vec[j+1] / (D_vec[j]+D_vec[j+1])
            D_j_minus = D_vec[j-1] if (D_vec[j] * D_vec[j-1] == 0) else 2*D_vec[j]*D_vec[j-1] / (D_vec[j]+D_vec[j-1])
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

    print(f"  פותר מערכת FDM... (גודל N={N_total}x{N_total})")
    try:
        A = A.tocsc()
        Phi_vec = spsolve(A, B)
    except Exception as e:
        print(f"שגיאה בפתרון המערכת הדלילה: {e}")
        return None

    Phi_2D = Phi_vec.reshape((N_r, N_z))
    
    D_surface = layers[0]['D']
    R_r = D_surface * Phi_2D[:, 1] / dz
    R_r[R_r < 0] = 0.0
    
    return R_r

def calculate_spectral_v_out(df_tissue, pressure, wavelengths, interp_funcs):
    """
    מחשב את V_out הסופי עבור לחץ IAP נתון.
    (ללא שינוי)
    """
    interp_spectrum, interp_pattern, interp_responsivity, interp_det_fov = interp_funcs
    
    # 1. קבלת נתוני השכבות עבור הלחץ
    try:
        layers = get_layers_for_pressure(df_tissue, pressure)
    except (ValueError, KeyError) as e:
        print(f"שגיאה בקבלת נתוני שכבות עבור לחץ {pressure}: {e}")
        return 0.0
        
    # 2. הגדרת רשת הסימולציה
    total_thickness = sum(l['thickness'] for l in layers)
    if total_thickness <= 0:
        warnings.warn(f"עובי כולל הוא 0 או שלילי עבור לחץ {pressure}. מדלג.")
        return 0.0
        
    z_max = total_thickness + Z_PADDING_MM
    N_z = int(np.ceil(z_max * N_Z_PER_MM))
    if N_z < 2: N_z = 2
    z_grid, dz = np.linspace(0, z_max, N_z, retstep=True)
    
    r_grid, dr = np.linspace(0, R_MAX_MM, N_R, retstep=True)
    if dr == 0: dr = 1.0
    
    # 3. הרצת סימולציית FDM
    print(f"  מריץ סימולציית FDM עבור IAP={pressure} mmHg...")
    R_r = run_fdm_simulation(layers, r_grid, z_grid)
    if R_r is None:
        return 0.0

    # 4. חישוב ההחזרה האפקטיבית דרך גלאי מרובע
    # הגלאי הריבועי: מרכז ב-r = SOURCE_DETECTOR_DISTANCE_MM, צלע = DETECTOR_SIDE_MM
    # טווח רדיאלי: [d - a/2 , d + a/2]
    r_det_min = max(0, SOURCE_DETECTOR_DISTANCE_MM - DETECTOR_SIDE_MM / 2.0)
    r_det_max = SOURCE_DETECTOR_DISTANCE_MM + DETECTOR_SIDE_MM / 2.0

    mask = (r_grid >= r_det_min) & (r_grid <= r_det_max)
    r_det = r_grid[mask]
    R_det = R_r[mask]

    try:
        z_eff = layers[0]['thickness'] + layers[1]['thickness'] / 2.0
        if z_eff <= 0: z_eff = 1.0
    except Exception:
        z_eff = 1.0

    if len(r_det) < 2:
        warnings.warn(f"רזולוציית הרשת נמוכה מדי. הגלאי אינו מכוסה ב-IAP={pressure}")
        P_D_prime = 0.0
    else:
        R_det_weighted = np.zeros_like(R_det)
        for i, r in enumerate(r_det):
            theta_rad = np.arctan(r / z_eff)
            theta_deg = np.degrees(theta_rad)
            fov_factor = interp_det_fov(min(theta_deg, 90.0))
            R_det_weighted[i] = R_det[i] * fov_factor

        # אינטגרל על שטח הגלאי המרובע:
        #   ∫ R(r) · L_chord(r) · dr
        # L_chord(r) = DETECTOR_SIDE_MM (אורך מיתר הריבוע בכיוון האזימוטלי ≈ קבוע לr ≈ d)
        # שים לב: זה מחליף את 2π·r של הגיאומטריה הגלילית
        integral_r = DETECTOR_SIDE_MM * R_det_weighted  # [1/mm] × [mm] = [ללא יחידות]
        P_D_prime = np.trapz(integral_r, r_det)
        
    R_eff_base = P_D_prime

    # 5. שקלול דפוס קרינת ה-LED (קירוב)
    try:
        r_d_center = SOURCE_DETECTOR_DISTANCE_MM
        theta_eff_rad = np.arctan(r_d_center / z_eff)
        theta_eff_deg = np.degrees(theta_eff_rad)
        theta_eff_deg = min(theta_eff_deg, 90.0)
        pattern_factor = interp_pattern(theta_eff_deg)
    except Exception:
        pattern_factor = 1.0
        
    R_eff_total = R_eff_base * pattern_factor
    if R_eff_total < 0: R_eff_total = 0.0
    
    # 6. חישוב V_out לפי נוסחת המאמר:
    #
    #    V_out = I_photosensor × R4           (מאמר, סעיף 2.2)
    #    I_photosensor = P_detected × R_det   [A]
    #    P_detected = R_eff_total × P_LED     [W]
    #    AWER = V_out / V_in                  (הגדרת המאמר)
    #
    # הערה על קיבוע (Calibration):
    #   ה-FDM מחזיר R_eff ביחידות שרירותיות (הזרקת מקור=1 יח').
    #   הסקאלה האבסולוטית מקובעת בפונקציית main() כך ש-V_out
    #   בלחץ הנמוך ביותר = 0.931V (טבלה 1 במאמר).
    #   השינויים היחסיים בין הלחצים נשמרים נכון מה-FDM.

    # ספקטרום LED מנורמל (סכום = 1)
    raw_spectrum_vals = np.array([LED_EMISSION_SPECTRUM_RAW[lam] for lam in wavelengths])
    norm_factor = np.sum(raw_spectrum_vals)
    if norm_factor == 0:
        norm_factor = 1.0
    norm_spectrum = raw_spectrum_vals / norm_factor

    # רספונסיביות הגלאי — ערכי הטבלה הם ביחידות יחסיות; מנרמלים לפיק=1
    # ואז מכפילים בערך אופייני של Si photodiode באינפרא-אדום: 0.55 A/W
    RESPONSIVITY_PEAK_AW = 0.55          # [A/W] — ערך אופייני ל-Si ב-850nm
    resp_vals = np.array([interp_responsivity(lam) for lam in wavelengths])
    resp_peak = np.max(resp_vals) if np.max(resp_vals) > 0 else 1.0
    resp_normalized = resp_vals / resp_peak   # ספקטרום יחסי [ללא יחידות, 0–1]

    # אינטגרציה ספקטרלית:
    #   I_sensor = P_LED × R_eff_total × Σ_λ [S_N(λ) × resp_norm(λ)] × R_peak
    spectral_integral = np.sum(norm_spectrum * resp_normalized)  # [ללא יחידות]

    P_detected = R_eff_total * LED_TOTAL_POWER_W                     # [W] — הספק מסה"כ שני LED
    P_detected *= GEOM_CORRECTION_3D                                 # תיקון 2D→3D (טבעת → שתי נקודות)
    I_photosensor = P_detected * spectral_integral * RESPONSIVITY_PEAK_AW  # [A]

    # V_out = I_photosensor × R4   [V]
    v_out_final = I_photosensor * R4_OHM

    # AWER = V_out / V_in (הגדרת המאמר, לפני קיבוע)
    awer_raw = v_out_final / V_IN if V_IN > 0 else 0.0

    print(f"  IAP={pressure} mmHg -> R_eff={R_eff_base:.4e}, P_factor={pattern_factor:.3f}, "
          f"C_3D={GEOM_CORRECTION_3D:.4f}, I_sensor={I_photosensor*1e6:.4f} µA, V_out_raw={v_out_final:.6f} V")

    return v_out_final

# --- פונקציה ראשית להרצת הסימולציה ---
def main():
    """
    הרצה ראשית של הסימולציה.
    """
    print("מתחיל סימולציית החזרת אור NIR...")
    
    # 1. טעינת נתונים
    df_tissue = load_tissue_data(TISSUE_DATA_FILE)
    if df_tissue is None:
        print(f"לא ניתן להמשיך ללא טעינת הקובץ: {TISSUE_DATA_FILE}")
        return
    print(f"נתוני רקמות נטענו בהצלחה מ-'{TISSUE_DATA_FILE}'")

    # 2. יצירת פונקציות אינטרפולציה
    interp_funcs = create_interpolators()
    wavelengths = np.array(sorted(LED_EMISSION_SPECTRUM_RAW.keys()))
    
    # 3. הגדרת טווח הלחצים
    try:
        pressure_col_name = 'Pressure' 
        
        if pressure_col_name not in df_tissue.columns:
             raise KeyError(f"עמודת הלחץ '{pressure_col_name}' לא נמצאה.")

        iap_values = np.sort(df_tissue[pressure_col_name].unique())
        if len(iap_values) == 0:
            raise ValueError("לא נמצאו ערכי לחץ בעמודה.")
            
    except Exception as e:
        print(f"שגיאה בקריאת טווח הלחצים מהקובץ: {e}")
        print("ברירת מחדל: שימוש בטווח 5-14 mmHg")
        iap_values = np.arange(5, 15, 1)

    vout_values = []
    
    print(f"מריץ סימולציה עבור IAP בטווח: {iap_values}")
    
    # 4. לולאה ראשית - ריצה עבור כל לחץ
    for iap in iap_values:
        v_out = calculate_spectral_v_out(df_tissue, iap, wavelengths, interp_funcs)
        vout_values.append(v_out)
        
    # 5. קיבוע (Calibration) לנקודת ייחוס מהמאמר
    #    V_out(IAP_min) = 0.931V  (טבלה 1, IAP=4 mmHg)
    #    ה-FDM נותן שינויים יחסיים נכונים; הסקאלה האבסולוטית מקובעת כאן.
    #    זה מקביל לכיול מכשיר אמיתי כנגד נקודת התחלה ידועה.
    V_REF_ARTICLE = 0.931  # [V]  — V_out ב-IAP הנמוך ביותר לפי טבלה 1

    raw_v0 = vout_values[0]
    if raw_v0 > 0:
        cal_factor = V_REF_ARTICLE / raw_v0
    else:
        print("אזהרה: V_out הגולמי הוא אפס — לא ניתן לקבע. בדוק נתוני רקמות/FDM.")
        cal_factor = 1.0

    vout_calibrated = [v * cal_factor for v in vout_values]

    print(f"\nגורם קיבוע: {cal_factor:.4e}  (מקובע ל-{V_REF_ARTICLE} V ב-IAP={iap_values[0]} mmHg)")
    print("\nתוצאות אחרי קיבוע (IAP [mmHg] vs V_out [V]):")
    for iap, vout in zip(iap_values, vout_calibrated):
        awer_cal = vout / V_IN
        print(f"  {iap:2.0f} mmHg : {vout:.4f} V   (AWER = {awer_cal:.4f})")

    # 6. יצירת גרף — V_out מכויל כפונקציה של IAP (כמו Figure 3 במאמר)
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(iap_values, vout_calibrated, 'bo-', linewidth=2, markersize=8,
            label='Simulated $V_{out}$')

    ax.set_xlabel('Intra-Abdominal Pressure (IAP) [mmHg]', fontsize=13)
    ax.set_ylabel('Output Voltage $V_{out}$ [V]', fontsize=13)
    ax.set_title(
        '$V_{out}$ vs. IAP  —  FDM Simulation\n'
        r'$V_{out} = I_{photosensor} \times R_4$  '
        r'($R_4=15\,k\Omega$, $V_{in}=0.3\,V$)',
        fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(fontsize=11)
    plt.tight_layout()
    
    output_filename = 'vout_vs_iap_simulation.png'
    fig.savefig(output_filename, dpi=150)
    print(f"\nהגרף נשמר בקובץ: {output_filename}")
    plt.show()


if __name__ == "__main__":
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    warnings.filterwarnings('ignore', category=pd.errors.DtypeWarning)
    main()