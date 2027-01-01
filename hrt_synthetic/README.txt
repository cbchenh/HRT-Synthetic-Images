HRT synthetic images
====================
This package regenerates seven experimental images and two illustrative grids.
Run the single Python script with Python 3.10+, NumPy >=1.24 and Pillow >=10.1.
The reference run used Python 3.12, NumPy 2.3.5 and Pillow 13.0.0.

    python generate_hrt_synthetic_images.py --out hrt_synthetic --strict

Use a new output directory to keep earlier runs. Reusing a directory replaces
files with the same names. Reference checks run before writing. With --strict
any checksum discrepancy stops the run. The default reports discrepancies and
records them in manifest.json. CPU math libraries can affect the last bits of
sin and exp, including a few values close to category boundaries.

Analysis
--------
Use the seven NPZ files named pattern_A, pattern_B and 01 through 05.
From the output directory, for example,

    import numpy as np
    with np.load("fig8/04_periodic_surface.npz") as d:
        s_xy = d["s_xy"]                   # float64 scalar values in [0,1]
        labels = d["category_xy"]          # uint8 state categories 1 to 4
        image = s_xy.T[::-1, :]            # image rows starting at the top

Arrays use zero-based Cartesian [x,y], x to the right, y upward. For a matrix
in image rows use rows[::-1, :].T to return to Cartesian order. CSV files
ending in _s_rows.csv contain the same analysis values as s_xy, stored in
top-down image order with 17 significant digits, no header or index.
PNG files show the fields in color. Analyze the numeric arrays directly.
The state intervals are [0,.25), [.25,.5), [.5,.75) and [.75,1].
The experiments use |s1-s2| <= 0.08. Recurrence tensors, block measures,
classification and patient images are outside this image generator.

fig4/  Illustrations
    The two RGB grids reconstruct the cell colors in the trapping and shifting
    illustrations. Each cell in the 32 x 32 design spans 4 x 4 pixels.

fig7/  Controlled inversion
    source_128.npz contains the continuous compound-sine field, the 16-level
    grid, bin edges and the zero-based, half-open crop [6:95,27:123] in
    top-down rows. The source uses a seventh-order Hilbert traversal.
    Level intervals are right-closed with 7% padding at both range endpoints.
    Each controlled image has 89 rows and 96 columns, shape (96,89) in xy.
    Pattern A uses s=(k+0.5)/16. Pattern B uses 1-s at the same location.
    Fig7_levels_A.csv and Fig7_levels_B.csv store level indices 0 to 15.

fig8/  Five spatial patterns
    field_xy stores each raw 256 x 256 source. s_full_xy and category_full_xy
    are the normalized field and labels for the complete grid. On the full
    Cartesian grid, take every other x and y starting at index zero. This gives
    the 128 x 128 s_xy and category_xy used in the quantitative experiments.
    There is no interpolation or further normalization. The 16 display colors
    do not quantize the continuous input to the analysis.
    The PNGs directly in fig8 show the 256 x 256 originals. The analysis_128
    subfolder shows the selected 128 x 128 grids with the original color scale.
    The source keys a,b,d,e,f follow the archived experiments. The first two
    use independent PCG64 streams from SeedSequence(20261106).spawn(2).
    The compound cyclic model here uses an eighth-order Hilbert traversal.
    The full smooth multipeak field also underlies Figs. 5 and 6.
