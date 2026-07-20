import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix, csc_matrix, SparseEfficiencyWarning
from scipy.sparse.linalg import spsolve
import sys
import warnings
import os
import re

# --- הגדרות קובץ ---
EXCEL_FILE_NAME = os.path.join(os.path.dirname(__file__), '..', 'data', 'tissue_properties_spectral.xlsx')

# --- הגדרות סימולציה כלליות ---
# רזולוציית רשת (Grid)
N_R = 200   # מספר נקודות רדיאליות
N_Z = 300   # מספר נקודות בעומק

MAX_R_MM = 25.0  # רדיוס מקסימלי (מ"מ)
MAX_Z_MM = 30.0  # עומק מקסימלי (מ"מ)

# הגדרות מקור אור (LED)
SOURCE_TYPE = 'ring'
SOURCE_R_MIN_MM = 4.0
SOURCE_R_MAX_MM = 6.0
SOURCE_POWER_W = 0.05  # 50mW

# הגדרות גלאי
DETECTOR_R_MIN_MM = 0.5
DETECTOR_R_MAX_MM = 2.5

# הגדרות המרה והגברה
F_AMP = 2800 

LAYER_NAMES = [
    "Epidermis", 
    "Dermis", 
    "Camper's Fascia", 
    "Scarpa's Fascia", 
    "Muscle", 
    "Transversalis Fascia", 
    "Peritoneum"
]

# --- פונקציות פיזיקה וחישוב ---

def fresnel_reflectance(n1, n2):
    if n1 == n2: return 0.0
    R_sp = ((n1 - n2) / (n1 + n2))**2
    if n1 > n2:
        n_rel = n1 / n2
        A = 504.1 - 2641.0*n_rel + 5923.6*n_rel**2 - 7376.4*n_rel**3 + \
            5507.5*n_rel**4 - 2463.3*n_rel**5 + 610.9*n_rel**6 - 64.8*n_rel**7
        R_eff = R_sp + (1.0 - R_sp) * (1.0 - (1.0 + 1.0/A)**(-A))
        return R_eff
    return R_sp

def setup_fdm_parameters(optical_properties):
    params = {}
    params['dr'] = MAX_R_MM / (N_R - 1)
    params['dz'] = MAX_Z_MM / (N_Z - 1)
    params['r'] = np.linspace(0, MAX_R_MM, N_R)
    params['z'] = np.linspace(0, MAX_Z_MM, N_Z)
    
    dr, dz, r, z = params['dr'], params['dz'], params['r'], params['z']

    mu_a_grid = np.zeros((N_Z, N_R))
    mu_s_prime_grid = np.zeros((N_Z, N_R))
    n_grid = np.zeros((N_Z, N_R))
    D_grid = np.zeros((N_Z, N_R))
    
    n_air = 1.0
    current_z_idx = 0
    
    for layer_props in optical_properties:
        mu_a = layer_props['mu_a']
        mu_s = layer_props['mu_s']
        g = layer_props['g']
        n = layer_props['n']
        L_mm = layer_props['L_mm']
        
        mu_s_prime = mu_s * (1 - g)
        D = 1.0 / (3.0 * (mu_a + mu_s_prime))
        
        z_end_mm = z[current_z_idx] + L_mm
        next_z_idx = np.searchsorted(z, z_end_mm)
        if next_z_idx >= N_Z: next_z_idx = N_Z
            
        mu_a_grid[current_z_idx:next_z_idx, :] = mu_a
        mu_s_prime_grid[current_z_idx:next_z_idx, :] = mu_s_prime
        n_grid[current_z_idx:next_z_idx, :] = n
        D_grid[current_z_idx:next_z_idx, :] = D
        
        current_z_idx = next_z_idx
        if current_z_idx >= N_Z: break
            
    if current_z_idx < N_Z:
        mu_a_grid[current_z_idx:, :] = mu_a_grid[current_z_idx - 1, 0]
        mu_s_prime_grid[current_z_idx:, :] = mu_s_prime_grid[current_z_idx - 1, 0]
        n_grid[current_z_idx:, :] = n_grid[current_z_idx - 1, 0]
        D_grid[current_z_idx:, :] = D_grid[current_z_idx - 1, 0]

    params['mu_a_grid'] = mu_a_grid
    params['D_grid'] = D_grid
    params['n_grid'] = n_grid
    
    R_eff_top = fresnel_reflectance(n_grid[0, 0], n_air)
    params['A_top'] = (1.0 + R_eff_top) / (1.0 - R_eff_top) * (1 / (2 * D_grid[0, 0]))
    R_eff_bottom = fresnel_reflectance(n_grid[-1, 0], n_grid[-1, 0]) 
    params['A_bottom'] = (1.0 + R_eff_bottom) / (1.0 - R_eff_bottom) * (1 / (2 * D_grid[-1, 0]))
    R_eff_side = 0.0
    params['A_side'] = (1.0 + R_eff_side) / (1.0 - R_eff_side) * (1 / (2 * D_grid[:, -1]))

    Q = np.zeros((N_Z, N_R))
    z_s = 1.0 / (mu_a_grid[0, 0] + mu_s_prime_grid[0, 0])
    z_s_idx = np.searchsorted(z, z_s)
    if z_s_idx >= N_Z: z_s_idx = N_Z - 1
        
    if SOURCE_TYPE == 'ring':
        r_min_idx = np.searchsorted(r, SOURCE_R_MIN_MM)
        r_max_idx = np.searchsorted(r, SOURCE_R_MAX_MM)
        if r_max_idx >= N_R: r_max_idx = N_R - 1
        if r_min_idx >= r_max_idx: r_min_idx = r_max_idx - 1
        source_area = np.pi * (SOURCE_R_MAX_MM**2 - SOURCE_R_MIN_MM**2)
        Q[z_s_idx, r_min_idx:r_max_idx] = SOURCE_POWER_W / (source_area * dz)

    params['Q'] = Q
    det_r_min_idx = np.searchsorted(r, DETECTOR_R_MIN_MM)
    det_r_max_idx = np.searchsorted(r, DETECTOR_R_MAX_MM)
    if det_r_max_idx >= N_R: det_r_max_idx = N_R - 1
    params['detector_radii_indices'] = np.arange(det_r_min_idx, det_r_max_idx)

    return params

def run_fdm_simulation(params):
    dr, dz, r, z = params['dr'], params['dz'], params['r'], params['z']
    mu_a = params['mu_a_grid']
    D = params['D_grid']
    Q = params['Q']
    A_top, A_bottom, A_side = params['A_top'], params['A_bottom'], params['A_side']

    N = N_R * N_Z
    A = lil_matrix((N, N), dtype=float)
    B = np.zeros(N, dtype=float)
    
    def idx(i, j): return i * N_R + j

    for i in range(N_Z):
        for j in range(N_R):
            k = idx(i, j)
            if i == 0:
                A[k, k] = -D[i,j] * A_top - (D[i+1,j] + D[i,j]) / (2 * dz)
                A[k, idx(i+1, j)] = (D[i+1,j] + D[i,j]) / (2 * dz)
            elif i == N_Z - 1:
                A[k, k] = (D[i,j] + D[i-1,j]) / (2 * dz) + D[i,j] * A_bottom
                A[k, idx(i-1, j)] = -(D[i,j] + D[i-1,j]) / (2 * dz)
            elif j == 0:
                A[k, k] = -4*D[i,j]/(dr**2) - (D[i+1,j]+D[i,j])/(dz**2) - (D[i,j]+D[i-1,j])/(dz**2) - mu_a[i,j]
                A[k, idx(i, j+1)] = 4*D[i,j]/(dr**2)
                A[k, idx(i-1, j)] = (D[i,j]+D[i-1,j])/(dz**2)
                A[k, idx(i+1, j)] = (D[i+1,j]+D[i,j])/(dz**2)
                B[k] = -Q[i,j]
            elif j == N_R - 1:
                A[k, k] = (D[i,j] + D[i,j-1]) / (2 * dr) + D[i,j] * A_side[i]
                A[k, idx(i, j-1)] = -(D[i,j] + D[i,j-1]) / (2 * dr)
            else:
                term_z1 = (D[i+1,j] + D[i,j]) / (2 * dz**2)
                term_z2 = (D[i,j] + D[i-1,j]) / (2 * dz**2)
                r_j = r[j]
                term_r1 = (D[i,j+1] + D[i,j]) * (r_j + dr/2) / (2 * r_j * dr**2)
                term_r2 = (D[i,j] + D[i,j-1]) * (r_j - dr/2) / (2 * r_j * dr**2)
                A[k, k] = -term_z1 - term_z2 - term_r1 - term_r2 - mu_a[i,j]
                A[k, idx(i+1, j)] = term_z1
                A[k, idx(i-1, j)] = term_z2
                A[k, idx(i, j+1)] = term_r1
                A[k, idx(i, j-1)] = term_r2
                B[k] = -Q[i,j]
                
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=SparseEfficiencyWarning)
            phi_vec = spsolve(A.tocsc(), B)
        return phi_vec.reshape((N_Z, N_R))
    except Exception as e:
        print(f"שגיאה בפתרון: {e}")
        return np.zeros((N_Z, N_R))

def calculate_reflectance(phi, params_fdm):
    R_tot = 0.0
    detector_radii_indices = params_fdm['detector_radii_indices']
    r_values = params_fdm['r']
    dr = params_fdm['dr']
    for r_idx in detector_radii_indices:
        r = r_values[r_idx]
        area_ring = 2 * np.pi * r * dr
        R_tot += phi[0, r_idx] * area_ring
    return R_tot

def extract_properties_from_wavelength_file(df_indexed, pressure_col):
    optical_properties = []
    g = 0.9 
    for layer in LAYER_NAMES:
        try:
            mu_a = df_indexed.loc[(layer, r'$\mu_a$ (1/mm)'), pressure_col]
            mu_s_prime = df_indexed.loc[(layer, r"$\mu_s'$ (1/mm)"), pressure_col]
            n = df_indexed.loc[(layer, 'n'), pressure_col]
            L_mm = df_indexed.loc[(layer, 'L (mm)'), pressure_col]
            
            mu_s = mu_s_prime / (1 - g)
            
            optical_properties.append({
                'mu_a': mu_a, 'mu_s': mu_s, 'g': g, 'n': n, 'L_mm': L_mm
            })
        except KeyError as e:
            print(f"חסר נתון: {e} בשכבה {layer} בעמודה {pressure_col}")
            return None
    return optical_properties

# --- פונקציה ראשית ---

def main():
    if not os.path.exists(EXCEL_FILE_NAME):
        print(f"!!! שגיאה קריטית: הקובץ '{EXCEL_FILE_NAME}' לא נמצא בתיקייה הנוכחית.")
        print(f"נתיב נוכחי: {os.getcwd()}")
        return

    print(f"טוען את כל הגליונות מקובץ האקסל: {EXCEL_FILE_NAME}...")
    try:
        all_sheets = pd.read_excel(EXCEL_FILE_NAME, sheet_name=None)
        print(f"נטענו {len(all_sheets)} גליונות בהצלחה.")
    except Exception as e:
        print(f"שגיאה בטעינת קובץ האקסל: {e}")
        return

    # מילון לאגירת כל התוצאות לטובת הגרף המאוחד
    # המפתח יהיה אורך הגל, והערך יהיה (רשימת לחצים, רשימת מתחים)
    all_results_data = {}

    for sheet_name, df in all_sheets.items():
        
        match = re.search(r"(\d+)", sheet_name)
        if match:
             wavelength = int(match.group(1))
        else:
             print(f"--- מדלג על גיליון '{sheet_name}': לא מצליח לזהות מספר בשם ---")
             continue

        print(f"\n========== מעבד אורך גל: {wavelength} nm (גיליון: '{sheet_name}') ==========")
        
        try:
            df_indexed = df.set_index(['Layer', 'Parameter'])
        except Exception as e:
            print(f"שגיאה במבנה הנתונים בגיליון {sheet_name}: {e}")
            continue

        pressure_cols = [col for col in df.columns if "mmHg" in col]
        def extract_pressure_val(col_name):
            try:
                return int(col_name.split()[0])
            except:
                return 0
        pressure_cols.sort(key=extract_pressure_val)
        
        if not pressure_cols:
            print(f"לא נמצאו נתוני לחץ בגיליון {sheet_name}.")
            continue

        iap_results = []
        vout_results = []

        for p_col in pressure_cols:
            iap_val = extract_pressure_val(p_col)
            
            props = extract_properties_from_wavelength_file(df_indexed, p_col)
            if props is None: continue
                
            params_fdm = setup_fdm_parameters(props)
            phi = run_fdm_simulation(params_fdm)
            reflectance = calculate_reflectance(phi, params_fdm)
            v_out = reflectance * F_AMP
            
            iap_results.append(iap_val)
            vout_results.append(v_out)
        
        # שמירת תוצאות הגרף האינדיבידואלי
        if iap_results:
            # 1. יצירת גרף בודד (כמו קודם)
            plt.figure(figsize=(8, 5))
            plt.plot(iap_results, vout_results, 'o-', linewidth=2, markersize=6, label=f'{wavelength} nm')
            plt.xlabel('Intra-Abdominal Pressure (mmHg)')
            plt.ylabel('Output Voltage (V)')
            plt.title(f'Simulation Results: {wavelength} nm')
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.legend()
            plt.tight_layout()
            
            plot_filename = f"results_{wavelength}_nm.png"
            plt.savefig(plot_filename)
            print(f"  >>> גרף נשמר: {plot_filename}")
            plt.close() # סגירת הגרף כדי לחסוך זיכרון

            # 2. שמירת הנתונים לגרף המאוחד
            all_results_data[wavelength] = (iap_results, vout_results)

    # --- יצירת גרף מאוחד בסיום הלולאה ---
    print("\nמייצר גרף מאוחד לכל אורכי הגל...")
    
    if all_results_data:
        plt.figure(figsize=(12, 8))
        
        # שימוש במפת צבעים כדי שלכל קו יהיה צבע שונה
        colors = plt.cm.jet(np.linspace(0, 1, len(all_results_data)))
        
        # מיון לפי אורך גל כדי שהמקרא יהיה מסודר
        sorted_wavelengths = sorted(all_results_data.keys())

        for idx, wl in enumerate(sorted_wavelengths):
            iap_vals, vout_vals = all_results_data[wl]
            plt.plot(iap_vals, vout_vals, 'o-', linewidth=2, markersize=5, 
                     color=colors[idx], label=f'{wl} nm')

        plt.xlabel('Intra-Abdominal Pressure (mmHg)', fontsize=12)
        plt.ylabel('Output Voltage (V)', fontsize=12)
        plt.title('Combined Simulation Results: All Wavelengths', fontsize=16)
        plt.grid(True, which='both', linestyle='--', alpha=0.6)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
        plt.tight_layout()
        
        combined_filename = "combined_results_all_wavelengths.png"
        plt.savefig(combined_filename)
        print(f"  >>> גרף מאוחד נשמר בהצלחה: {combined_filename}")
        plt.show()
    else:
        print("לא נאספו נתונים ליצירת גרף מאוחד.")

    print("\nכל הסימולציות הסתיימו.")

if __name__ == "__main__":
    main()