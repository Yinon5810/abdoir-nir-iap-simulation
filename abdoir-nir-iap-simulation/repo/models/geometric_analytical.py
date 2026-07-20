import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------
# נתוני לד וגלאי
# ----------------------------

LED_EMISSION_SPECTRUM_RAW: Dict[int, float] = {
    780: 2,  790: 5,  800: 11, 810: 21, 820: 38, 830: 62, 840: 88,
    850: 100, 860: 85, 870: 58, 880: 30, 890: 12, 900: 5,  910: 2, 920: 1
}

LED_RADIATION_PATTERN: Dict[int, float] = {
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

DETECTOR_RESPONSIVITY_AW: Dict[int, float] = {
    780: 9.0, 790: 9.3, 800: 9.4, 810: 9.5, 820: 9.6,
    830: 9.7, 840: 9.8, 850: 9.7, 860: 9.6, 870: 9.5,
    880: 9.3, 890: 9.2, 900: 9.0, 910: 8.8, 920: 8.6
}

DETECTOR_ANGULAR_SENSITIVITY: Dict[int, float] = {
    0: 1.0, 10: 0.99, 20: 0.97, 30: 0.92, 40: 0.84, 50: 0.72,
    60: 0.50, 70: 0.28, 80: 0.10, 90: 0.0
}

# ----------------------------
# מודל שכבות (אקסל)
# ----------------------------

DATA_FILE_NAME = os.path.join(os.path.dirname(__file__), '..', 'data',
                              'tissue_properties_porcine.xlsx')

TISSUE_ORDER = [
    'Skin + Subcutaneous',
    'Camper Fascia',
    'Scarpa Fascia',
    'Muscle',
    'Transversalis Fascia',
    'Peritoneum',
]

@dataclass
class Layer:
    name: str
    n: float
    mu_a: float
    thickness_mm: float

class AbdominalWallModel:
    def __init__(self, excel_path: str):
        self.df = pd.read_excel(excel_path, sheet_name="Sheet1")

    def available_pressures(self) -> List[int]:
        return sorted(self.df['Pressure (mmHg)'].dropna().unique().astype(int).tolist())

    def get_layers_for_pressure(self, pressure_mmHg: int) -> List[Layer]:
        sub = self.df[self.df['Pressure (mmHg)'] == pressure_mmHg].copy()
        if sub.empty:
            raise ValueError(f"No data for pressure {pressure_mmHg} mmHg. Available: {self.available_pressures()}")

        order_map = {t: i for i, t in enumerate(TISSUE_ORDER)}
        sub['order'] = sub['Tissue'].map(order_map)
        sub = sub.sort_values('order')

        layers: List[Layer] = []
        for _, row in sub.iterrows():
            layers.append(Layer(
                name=str(row['Tissue']),
                n=float(row['n (RI)']),
                mu_a=float(row['μa (1/mm)']),
                thickness_mm=float(row['Thickness (mm)']),
            ))
        return layers

# ----------------------------
# פרנל + אינטרפולציה
# ----------------------------

def fresnel_unpolarized_R(n1: float, n2: float, theta1_rad: float) -> float:
    sin1 = math.sin(theta1_rad)
    cos1 = math.cos(theta1_rad)
    if n2 == 0:
        return 1.0
    sin2 = (n1 / n2) * sin1
    if abs(sin2) > 1.0:
        return 1.0
    cos2 = math.sqrt(max(0.0, 1.0 - sin2 ** 2))

    rs_num = n1 * cos1 - n2 * cos2
    rs_den = n1 * cos1 + n2 * cos2
    rp_num = n1 * cos2 - n2 * cos1
    rp_den = n1 * cos2 + n2 * cos1
    if rs_den == 0 or rp_den == 0:
        return 1.0

    Rs = (rs_num / rs_den) ** 2
    Rp = (rp_num / rp_den) ** 2
    return 0.5 * (Rs + Rp)

def interp_from_dict(table: Dict[int, float], angle_deg: float) -> float:
    keys = sorted(table.keys())
    if angle_deg <= keys[0]:
        return table[keys[0]]
    if angle_deg >= keys[-1]:
        return table[keys[-1]]
    for k1, k2 in zip(keys[:-1], keys[1:]):
        if k1 <= angle_deg <= k2:
            v1, v2 = table[k1], table[k2]
            t = (angle_deg - k1) / (k2 - k1)
            return v1 + t * (v2 - v1)
    return table[keys[-1]]

# ----------------------------
# סימולטור
# ----------------------------

class FresnelLambertSimulator:
    def __init__(self, excel_path: str, cavity_n: float = 1.0, led_detector_distance_mm: float = 3.8):
        self.model = AbdominalWallModel(excel_path)
        self.cavity_n = cavity_n
        self.led_detector_distance_mm = led_detector_distance_mm

        total_led_raw = sum(LED_EMISSION_SPECTRUM_RAW.values())
        self.led_spectrum_norm = {wl: val / total_led_raw for wl, val in LED_EMISSION_SPECTRUM_RAW.items()}

    def _single_pressure_response(self, pressure_mmHg: int) -> float:
        layers = self.model.get_layers_for_pressure(pressure_mmHg)
        total_thickness_mm = sum(l.thickness_mm for l in layers)
        if total_thickness_mm <= 0:
            return 0.0

        theta_air_rad = math.atan(self.led_detector_distance_mm / (2.0 * total_thickness_mm))
        theta_air_deg = math.degrees(theta_air_rad)

        n_air = 1.0
        n_sin_theta_const = n_air * math.sin(theta_air_rad)

        thetas_layer = []
        for l in layers:
            sin_theta_l = n_sin_theta_const / l.n
            if abs(sin_theta_l) > 1.0:
                return 0.0
            thetas_layer.append(math.asin(sin_theta_l))

        n_first = layers[0].n
        R_front = fresnel_unpolarized_R(n_air, n_first, theta_air_rad)
        T_front = 1.0 - R_front

        n_last = layers[-1].n
        theta_last = thetas_layer[-1]
        R_bottom = fresnel_unpolarized_R(n_last, self.cavity_n, theta_last)

        total_absorption_exponent = 0.0
        for l, theta_l in zip(layers, thetas_layer):
            cos_t = math.cos(theta_l)
            if cos_t <= 0:
                return 0.0
            L_mm = l.thickness_mm / cos_t
            total_absorption_exponent += l.mu_a * (2.0 * L_mm)
        absorption_factor = math.exp(-total_absorption_exponent)

        led_ang = interp_from_dict(LED_RADIATION_PATTERN, theta_air_deg)
        det_ang = interp_from_dict(DETECTOR_ANGULAR_SENSITIVITY, theta_air_deg)
        angular_weight = led_ang * det_ang

        spectral_sum = 0.0
        for wl, w_led in self.led_spectrum_norm.items():
            resp = DETECTOR_RESPONSIVITY_AW.get(wl, 0.0)
            spectral_sum += w_led * resp

        geometric_factor = (T_front ** 2) * R_bottom
        return angular_weight * spectral_sum * geometric_factor * absorption_factor

    @staticmethod
    def paper_vout_at_pressure(p_mmHg: int) -> Optional[float]:
        """
        ערכי Vout מהמאמר (Vin=0.3V): 4,6,8,10,12,14
        אם מבקשים לחץ שלא קיים – מחזיר אינטרפולציה ליניארית בין הנקודות הקרובות.
        """
        paper = {
            4: 0.931,
            6: 0.920,
            8: 0.896,
            10: 0.881,
            12: 0.860,
            14: 0.840,
        }
        if p_mmHg in paper:
            return paper[p_mmHg]

        keys = sorted(paper.keys())
        if p_mmHg < keys[0] or p_mmHg > keys[-1]:
            return None

        for a, b in zip(keys[:-1], keys[1:]):
            if a <= p_mmHg <= b:
                va, vb = paper[a], paper[b]
                t = (p_mmHg - a) / (b - a)
                return va + t * (vb - va)
        return None

    def simulate_pressures(self,
                           pressures: List[int],
                           calibration_pressure: int = 5,
                           calibration_vout: Optional[float] = None) -> pd.DataFrame:
        """
        מחזיר Vout מכויל.
        ברירת מחדל: כיול ב-5mmHg.
        אם calibration_vout לא ניתן — לוקחים אינטרפולציה מהמאמר.
        """
        raw_values: Dict[int, float] = {p: self._single_pressure_response(p) for p in pressures}

        if calibration_pressure not in raw_values:
            raise ValueError(f"Calibration pressure {calibration_pressure} not in pressures list")

        if calibration_vout is None:
            calibration_vout = self.paper_vout_at_pressure(calibration_pressure)

        if calibration_vout is None:
            raise ValueError("No calibration_vout provided and cannot infer it from paper range")

        model_ref = raw_values[calibration_pressure]
        if model_ref == 0:
            raise ValueError("Model response at calibration pressure is zero")

        k = calibration_vout / model_ref

        records = []
        for p in pressures:
            records.append({
                "Pressure_mmHg": p,
                "ModelResponse": raw_values[p],
                "Vout_V": k * raw_values[p],
            })
        return pd.DataFrame(records)

# ----------------------------
# MAIN + גרף
# ----------------------------

if __name__ == "__main__":
    sim = FresnelLambertSimulator(
        excel_path=DATA_FILE_NAME,
        cavity_n=1.0,
        led_detector_distance_mm=3.8
    )

    pressures = list(range(5, 16))  # 5–15 mmHg

    # כיול ב-5mmHg. Vout(5) יחושב באינטרפולציה מהמאמר: 0.9255V
    df_results = sim.simulate_pressures(
        pressures=pressures,
        calibration_pressure=5,
        calibration_vout=None
    )

    print(df_results)

    plt.figure()
    plt.plot(df_results["Pressure_mmHg"], df_results["Vout_V"], marker="o")
    plt.xlabel("Pressure [mmHg]")
    plt.ylabel("Vout [V]")
    plt.title("Calibrated Vout vs IAP (Fresnel + Lambert model)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
