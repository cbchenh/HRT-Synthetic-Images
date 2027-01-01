# HRT synthetic images

Synthetic image inputs for *Heterogeneous Recurrence Tensor Analysis for Characterizing State-Dependent Spatial Structures* by Yujie Wang and Cheng-Bang Chen.

![Synthetic images and state maps](hrt_synthetic/HRT_Synthetic_Overview.png)

## Data

| Manuscript | Inputs | Resolution |
|---|---|---|
| [Fig. 4](hrt_synthetic/fig4) | Trapping and shifting illustrations reconstructed from the manuscript color grids | 128 × 128 |
| [Fig. 7](hrt_synthetic/fig7) | Pattern A and its intensity inversion, Pattern B | 89 rows × 96 columns |
| [Fig. 8](hrt_synthetic/fig8) | Uniform noise, spatial AR(2), compound cyclic, periodic surface and smooth multipeak | 256 × 256 sources and 128 × 128 analysis grids |

The full smooth multipeak field also underlies Figs. 5 and 6. This repository covers synthetic inputs only. It excludes histopathology images, recurrence quantification and classifier training.

## Reproduce the images

Run from the repository root with Python 3.12 on Linux or WSL. The reference data remain in `hrt_synthetic/`. The commands below write a separate copy to `reproduced/`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python generate_hrt_synthetic_images.py --out reproduced
```

The generator uses a fixed seed (20261106) and reports 19 checks. Add `--strict` to stop before writing if a reference checksum differs. CPU math libraries can affect the last bits of floating-point values. The report includes a separate check of all seven analysis grids rounded to nine decimal places and their exact category labels. Use the archived NPZ files for the original full-precision arrays.

## Load an analysis grid

```python
import numpy as np

with np.load("hrt_synthetic/fig8/04_periodic_surface.npz") as data:
    s = data["s_xy"]              # Cartesian scalar values, y increases upward
    z = data["category_xy"]       # Categories 1 through 4
    image = s.T[::-1, :]          # Top-down image rows
```

Use the numerical arrays for analysis. The PNGs display colors. CSV files use top-down image rows. For Fig. 8 the generator normalizes the full field and then selects every other grid point along both Cartesian axes, starting at index zero. See the [data guide](hrt_synthetic/README.txt) and [reference checks](hrt_synthetic/manifest.json).
