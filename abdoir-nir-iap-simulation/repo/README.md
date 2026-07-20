# AbdoIR — NIR Reflectometry for Non-Invasive Intra-Abdominal Pressure Measurement

Optical simulation framework supporting the development of a non-invasive intra-abdominal
pressure (IAP) sensor based on near-infrared (NIR) diffuse reflectometry.

Elevated IAP is a clinically significant condition whose current gold-standard measurement
is invasive and intermittent. This project models the optical response of the abdominal wall
to NIR illumination and demonstrates that pressure-induced changes in tissue thickness and
scattering produce a measurable change in diffusely reflected intensity.

Developed as a final-year capstone project in the Department of Electro-Optics and Applied
Physics, Jerusalem College of Technology (JCT).

---

## Overview

The abdominal wall is modelled as a stack of seven tissue layers (epidermis, dermis,
Camper's fascia, Scarpa's fascia, muscle, transversalis fascia, peritoneum), each with
pressure-dependent optical properties (μₐ, μₛ, μₛ′, n) and thickness. Three independent
forward models compute the reflected signal at a photodiode placed at a fixed
source–detector separation, and the results are cross-validated against one another and
against published experimental data.

## Repository structure

```
models/      Three independent forward models of the optical response
analysis/    Parametric sensitivity and design-optimization studies
data/        Pressure-dependent optical properties of the tissue layers
docs/        Project report
```

## Models

| Script | Method |
|---|---|
| `models/diffusion_fdm.py` | Steady-state diffusion equation solved by finite differences on a 2D axisymmetric (r, z) grid, with a 2D→3D geometric correction for the square detector window and spectral integration over the LED emission band. |
| `models/monte_carlo.py` | MCML-style stochastic photon transport (hop–drop–spin) with Henyey–Greenstein scattering and Fresnel boundaries. The seven layers are collapsed to one thickness-weighted equivalent layer, preserving total optical depth. Includes a Farrell–Patterson–Wilson diffusion reference. |
| `models/geometric_analytical.py` | Closed-form analytical model combining Fresnel reflection at layer interfaces with Beer–Lambert absorption along the geometric ray path. Used for the porcine tissue configuration. |

## Sensitivity analysis

| Script | Swept parameter |
|---|---|
| `analysis/sensitivity_wavelength.py` | Wavelength, 800–900 nm |
| `analysis/sensitivity_sds.py` | Source–detector separation, 2.4–4.5 mm |
| `analysis/sensitivity_wavelength_sds.py` | Wavelength × separation, combined |
| `analysis/sensitivity_detector_angle.py` | Detector tilt angle, maximizing d(V_out)/d(IAP) |

## Data

| File | Contents |
|---|---|
| `data/tissue_properties_850nm.xlsx` | Seven layers at 850 nm, IAP 5–15 mmHg (long format) |
| `data/tissue_properties_spectral.xlsx` | Eleven sheets, 800–900 nm in 10 nm steps, IAP 5–15 mmHg |
| `data/tissue_properties_porcine.xlsx` | Six grouped layers with explicit anisotropy factor g, porcine configuration |

Optical coefficients are taken from published tissue-optics literature; layer thicknesses as
a function of pressure follow the compression model described in the project report.

## Installation

```bash
git clone https://github.com/Yinon5810/abdoir-nir-iap-simulation.git
cd abdoir-nir-iap-simulation
pip install -r requirements.txt
```

Python 3.9 or later is required.

## Usage

Each script is standalone and reads its data file from `data/`:

```bash
python models/diffusion_fdm.py
python models/monte_carlo.py
python analysis/sensitivity_sds.py
```

Figures and result tables (`.png`, `.csv`) are written to the working directory.

The Monte Carlo model is the most computationally demanding. Photon count and the
`use_similarity` flag are set at the bottom of `models/monte_carlo.py`; reducing the photon
count gives a faster, noisier estimate.

## Calibration

All models are relative and are anchored to a single experimental point at the lowest
pressure in the sweep. Absolute output voltage therefore depends on the anchor value, while
the trend and sensitivity (mV/mmHg) are model predictions.

## Documentation

The full project report — theoretical background, derivation of the models, validation
methodology, and results — is in `docs/`.

## License

MIT — see `LICENSE`.
