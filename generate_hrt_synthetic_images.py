#!/usr/bin/env python3
"""Generate the synthetic inputs to Heterogeneous Recurrence Tensor Analysis
for Characterizing State-Dependent Spatial Structures.

Run with Python 3.10+ and NumPy and Pillow installed:
    python generate_hrt_synthetic_images.py --out hrt_synthetic

The seven experimental images are calculated from the equations and seed.
The two Fig. 4 illustration grids are reconstructed from the manuscript.
The smooth multipeak field also provides the input to Figs. 5 and 6.
No input files, network access, HRT software or GPU are required.

Numerical NPZ keys ending in _xy use Cartesian indexing [x, y], y up.
PNG images and CSV tables have image rows from top to bottom. Use the s_xy
arrays for analysis. Color maps are for display only. See README.txt in
the output directory for indexing and file details.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFont

SEED = 20261106
N = 256
CROP_RC = (6, 95, 27, 123)  # half-open image rows and columns, zero based
MODELS = (
    ("a", "01_uniform_noise", "Uniform noise"),
    ("b", "02_spatial_ar2", "Spatial AR(2)"),
    ("d", "03_compound_cyclic", "Compound cyclic"),
    ("e", "04_periodic_surface", "Periodic surface"),
    ("f", "05_smooth_multipeak", "Smooth multipeak"),
)
# Amplitude, x center, y center, x width, y width, rotation in degrees.
GAUSSIANS = (
    ( 4.20, .80, .20, .12, .15, -10),
    ( 2.40, .20, .80, .15, .13, -20),
    ( 1.90, .13, .35, .11, .13,  15),
    ( 1.70, .54, .67, .12, .19,  25),
    ( 1.30, .47, .24, .11, .14, -35),
    (-2.70, .30, .48, .14, .10,  20),
    (-2.10, .76, .76, .12, .13,  20),
    (-1.50, .48, .88, .08, .07, -25),
    (-1.90, .16, .10, .16, .12,  20),
    (-0.80, .96, .52, .17, .24,   0),
)


def rows(xy):
    """Convert a scalar Cartesian grid to top-down image rows."""
    return np.ascontiguousarray(xy.T[::-1, :])


def cartesian(image_rows):
    return np.ascontiguousarray(image_rows[::-1, :].T)


def rescale(field, upper=1.0):
    lo, hi = field.min(), field.max()
    if not np.isfinite([lo, hi]).all() or not hi > lo:
        raise ValueError("Expected a finite, nonconstant field.")
    return upper * (field - lo) / (hi - lo)


def categories(s):
    """Intervals [0,.25), [.25,.50), [.50,.75), [.75,1]."""
    return np.minimum(3, np.floor(4 * s)).astype(np.uint8) + 1


def levels16(field):
    """Use the original 7% range padding and right-closed intervals."""
    lo, hi = field.min(), field.max()
    pad = 0.07 * (hi - lo)
    edges = np.linspace(lo - pad, hi + pad, 17)
    k = np.searchsorted(edges, field, side="left") - 1
    return k.astype(np.uint8), edges


def compound_cyclic(order):
    """Construct the Hilbert index grid and fill it in traversal order."""
    # h[y,x] is a zero-based path index, starting at the lower left.
    h = np.zeros((1, 1), dtype=np.int64)
    for _ in range(order):
        m = h.size
        h = np.block([[h.T, 3*m + h.T[::-1, ::-1]],
                      [m + h, 2*m + h]])
    # Preserve the original one-based phases and floating-point operation order.
    t = np.arange(1, h.size + 1, dtype=np.float64)
    g = sum(127.5 * w * np.sin(2 * np.pi * c * t / h.size)
            for w, c in ((1.0, 16), (0.70, 32), (0.40, 256)))
    return rescale(g, 255.0)[h.T]


def fig7_pair():
    """Return the full source and the two controlled images, in Cartesian order."""
    field = compound_cyclic(order=7)
    levels, edges = levels16(field)
    r0, r1, c0, c1 = CROP_RC
    k = cartesian(rows(levels)[r0:r1, c0:c1])
    a = (k + 0.5) / 16.0
    b = 1.0 - a
    source = dict(field_xy=field, level_xy=levels, edges=edges, crop_rc=np.array(CROP_RC))
    pair = {}
    for name, indices, s in (("A", k, a), ("B", 15-k, b)):
        pair[name] = dict(s_xy=s, category_xy=categories(s), level_xy=indices)
    return source, pair


def spatial_ar2(n, rng):
    """Original AR(2) kernel indexed by [dx,dy], including edge draw order."""
    a = np.array([[0.0, .16, .15], [.155, -.21, -.15], [.155, -.16, -.565]])
    noise = rng.normal(0.0, .01, n*n - 4)
    m = np.zeros((n, n), dtype=np.float64)
    # Leave the lower-left 2 x 2 corner at zero. Interleave four edge updates.
    k = 0
    for i in range(2, n):
        m[0,i] = a[0,1]*m[0,i-1] + a[0,2]*m[0,i-2] + noise[k]
        m[1,i] = (a[0,1]*m[1,i-1] + a[0,2]*m[1,i-2] + a[1,0]*m[0,i]
                  + a[1,1]*m[0,i-1] + a[1,2]*m[0,i-2] + noise[k+1])
        m[i,0] = a[1,0]*m[i-1,0] + a[2,0]*m[i-2,0] + noise[k+2]
        m[i,1] = (a[1,0]*m[i-1,1] + a[2,0]*m[i-2,1] + a[0,1]*m[i,0]
                  + a[1,1]*m[i-1,0] + a[2,1]*m[i-2,0] + noise[k+3])
        k += 4
    lags = [(dx, dy) for dy in range(3) for dx in range(3) if (dx, dy) != (0, 0)]
    for x in range(2, n):
        for y in range(2, n):
            m[x, y] = sum(a[dx, dy]*m[x-dx, y-dy] for dx, dy in lags) + noise[k]
            k += 1
    if k != noise.size:
        raise RuntimeError("Incorrect number of innovations.")
    return rescale(m, 128.0)


def periodic_surface(n):
    t = np.arange(1, n + 1, dtype=np.float64)
    v = np.sin(4 * np.pi * t / n)
    return 127.5 + 127.5 * v[:, None] * v[None, :]


def smooth_multipeak(n):
    t = np.linspace(0, 1, n, dtype=np.float64)
    z = np.zeros((n, n), dtype=np.float64)
    for amp, cx, cy, sx, sy, angle in GAUSSIANS:
        dx, dy = t[:, None] - cx, t[None, :] - cy
        theta = np.deg2rad(angle)
        u = np.cos(theta)*dx + np.sin(theta)*dy
        v = -np.sin(theta)*dx + np.cos(theta)*dy
        z += amp * np.exp(-.5 * ((u/sx)**2 + (v/sy)**2))
    return rescale(z, 255.0)


def fig8_fields():
    """Return the five 256 x 256 source fields, using historical model keys."""
    seq0, seq1 = np.random.SeedSequence(SEED).spawn(2)
    u = np.random.Generator(np.random.PCG64(seq0))
    ar = np.random.Generator(np.random.PCG64(seq1))
    return {
        "a": u.uniform(0.0, 255.0, N*N).reshape((N, N), order="F"),
        "b": spatial_ar2(N, ar),
        "d": compound_cyclic(order=8),
        "e": periodic_surface(N),
        "f": smooth_multipeak(N),
    }


def prepare_fig8(field):
    """Normalize the full field once, then select x,y = 1,3,...,255 (one based)."""
    full = rescale(field)
    s = np.ascontiguousarray(full[::2, ::2])
    return dict(field_xy=field, s_full_xy=full, category_full_xy=categories(full),
                s_xy=s, category_xy=categories(s))


def fig4_sources():
    """Return the two illustrative RGB images in Fig. 4(I-A, II-A).

    Each image is reconstructed from the 32 x 32 grid of cell colors in
    the manuscript's lossless figure panels. These are illustrations,
    separate from the quantitative experiments. Arrays use [row, column,
    channel], with row zero at the top. Each cell covers 4 x 4 pixels.
    """
    trapping = np.full((32, 32, 3), 255, dtype=np.uint8)
    trapping[4:10, 3:9] = 175
    trapping[12:18, 13:25] = 165
    trapping[22:28, 20:29] = 145

    # One 5 x 8 RGB motif repeated in full and in two partial copies.
    motif = np.frombuffer(bytes.fromhex(
        "f2f2f2 808080 dae9f8 c0e6f5 fbe2d5 c1f0c8 f2ceef daf2d0 "
        "d9d9d9 595959 a6c9ec 83cceb f7c7ac 83e28e e49edd b5e6a2 "
        "bfbfbf 404040 4d93d9 44b3e1 f1a983 47d359 d86dcd 8ed973 "
        "a6a6a6 262626 215c98 215c98 be5014 12501a 782170 3c7d22 "
        "808080 0d0d0d 153d64 0b3040 7e350e 0d3512 51154a 275317"
    ), dtype=np.uint8).reshape(5, 8, 3)
    shifting = np.full_like(trapping, 255)
    shifting[4:9, 10:18] = motif
    shifting[14:17, 22:28] = motif[1:4, 2:]
    shifting[18:23, 16:21] = motif[:, :5]
    shifting[24:29, 3:11] = motif
    return tuple(img.repeat(4, axis=0).repeat(4, axis=1)
                 for img in (trapping, shifting))


# Display palettes sampled from the original plotting functions.
def palette(hex_values):
    return np.frombuffer(bytes.fromhex(hex_values), dtype=np.uint8).reshape(-1, 3)


VIRIDIS = palette("440154 48196b 462f7c 404387 38568b 30678d 29788e 23888d "
                  "1e988a 22a784 35b778 53c567 79d151 a5da35 d2e11b fde724")
JET = palette("00007f 0000c3 0008ff 004cff 0090ff 00d4ff 19ffe5 5dffa1 "
              "a1ff5d e5ff19 ffd400 ff9000 ff4c00 ff0800 c30000 7f0000")
JET_PERIODIC = JET.copy()  # Sampled from 1024 colors for the periodic field.
JET_PERIODIC[7:9] = palette("5cffa1 a1ff5c")
YLGNBU = palette("ffffd9 f5fbc3 eaf7b1 d6efb2 bde5b4 97d6b8 72c8bc 51bcc1 "
                 "37acc2 2498c0 1e80b8 2164ab 234da0 243695 172978 081d58")
STATES = palette("000080 00d4ff ffe600 800000")


def checksum(a):
    """Canonical little-endian byte sequence in C order, independent of NPZ headers."""
    return hashlib.sha256(a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes()).hexdigest()


# SHA-256 checks against the reference inputs. These values are used only for
# verification. Fig. 7 checks top-down level indices. Fig. 8 checks Cartesian
# source, analysis grid and full category map in that order.
REFERENCE = {
    "source": "f6c439f8ab50cfd52e9e3f69eeae4fc35ab2577e8c26e25ed64825de26f01b2f",
    "A": "bd349650e74aade31958894dfcc8ca06a901b81e424320b199c659bffe8f4f59",
    "B": "9aec4a6eaf1e7e4b900172b8fcc6b9509324fdb4f3978b1ac77aa7243699a428",
    "a": (
        "ab758e419013211b86b2d32e503cee681131c8834ba9baa191d9744df4368243",
        "e40e9c19e0341bffe59f4764018367bdd89556794a0d4ebc0783f806560e14e6",
        "9426671efb3c187604e7f192a82487b565dfb287118890385082e04fb9838059",
    ),
    "b": (
        "54d60b97b494c9b5c1bfae7c80ffc29702867f7f1e7358496d60f7094508ac81",
        "9a66e1df4463c8a4dd1621eef253914c8a41bab251079c27d6b815e52e26c276",
        "96ded7462d6a9ce8edea07f2dc9ea1a8fb936671058e4d1dc4c66a588043818b",
    ),
    "d": (
        "99bc5255145d9decb6b9abacb376e7f5ca6d2d4a037ab90065f5019e9cddc0b9",
        "0cae977af6f63e4fa68a0a6965866e96f56b3201ae7bc07a0a86abac6f533b41",
        "f5612f2aa67edef26491abead692f9b41ad3bd0292befba3fd8b87b37e187bb6",
    ),
    "e": (
        "3d17c92a85b5ba671db8f6b61bf08697de11bca90cedfd736ec87f8c7a327e44",
        "17e41590ab20055e209e87b05851cad8934dede2f978e50323de343f720bb81a",
        "ceacec79b6091a90c01e9b9441b2bc53298074b2cf2b4c635c34d23e7c517d41",
    ),
    "f": (
        "eaee0d71ffcc4746983baad44c1bc1f6ed0ecb34a50b8e54483750ae33baec87",
        "7eeeef25fa9228db4d5876db0316ceec512cfa5390662a9f210a7d1f9135f59f",
        "bd4d6feb2cc33de73110aad5113d3f1524226872f18bb3fb7649c504c61f9e5a",
    ),
}


def verify(source, pair, models):
    """Check before writing. Report last-bit variation across math libraries."""
    checks = {}

    def check(name, a, expected):
        actual = checksum(a)
        checks[name] = dict(sha256=actual, matches=actual == expected)

    check("fig7_source_levels", rows(source["level_xy"]), REFERENCE["source"])
    for name, d in pair.items():
        check("fig7_" + name, rows(d["level_xy"]), REFERENCE[name])
    a, b = pair["A"], pair["B"]
    np.testing.assert_array_equal(b["s_xy"], 1.0 - a["s_xy"])
    np.testing.assert_array_equal(b["category_xy"], 5 - a["category_xy"])
    for d in pair.values():
        np.testing.assert_array_equal(np.bincount(d["level_xy"].ravel(), minlength=16),
                                      [36, 351, 379, 683, 401, 492, 1011, 919,
                                       919, 1011, 492, 401, 683, 379, 351, 36])
    for key, d in models.items():
        for name, ref in zip(("field_xy", "s_xy", "category_full_xy"), REFERENCE[key]):
            check("fig8_" + key + "_" + name, d[name], ref)
        np.testing.assert_array_equal(d["category_xy"], d["category_full_xy"][::2, ::2])
    # A second test distinguishes harmless last-bit variation from changes
    # visible at nine decimal places. Never round the saved analysis inputs.
    rounded = hashlib.sha256()
    for d in (*pair.values(), *models.values()):
        rounded.update(np.rint(d["s_xy"] * 1e9).astype("<i8").tobytes())
        rounded.update(d["category_xy"].tobytes())
    digest = rounded.hexdigest()
    checks["seven_analysis_grids_9dp_and_labels"] = dict(
        sha256=digest,
        matches=digest == "ff760ec7a02b91a884cfa1356fd05d8251fb033c5a175a2082d1d18f783aa552")
    return checks


def overview(top, fields, maps):
    """Make a contact sheet. Only the contact sheet scales individual images."""
    paper, ink, muted, teal = "#FFFFFF", "#142D41", "#486076", "#006E69"
    sheet = Image.new("RGB", (1504, 1250), paper)
    draw = ImageDraw.Draw(sheet)

    def label(x, y, text, size, color=ink, bold=False, anchor="lm"):
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
        except OSError:
            font = ImageFont.load_default(size=size)
        draw.text((x, y), text, fill=color, font=font, anchor=anchor)

    def tile(col, top_y, rgb):
        im = Image.fromarray(rgb)
        w, h = 256, round(256 * im.height / im.width)
        x, y = 48 + 288*col, top_y + (256-h)//2
        draw.rectangle((x-1, y-1, x+w, y+h), outline="#C1CFD9")
        sheet.paste(im.resize((w, h), Image.Resampling.NEAREST), (x, y))

    label(48, 51, "Synthetic images for spatial recurrence analysis", 39, bold=True)
    label(48, 113, "FIG. 4    Illustrations", 22, teal, True)
    label(624, 113, "FIG. 7    Intensity inversion", 22, teal, True)
    first = ("Spatial trapping", "Spatial shifting", "Source", "Pattern A", "Pattern B")
    for i, (name, im) in enumerate(zip(first, top)):
        label(176+288*i, 157, name, 21, anchor="mm")
        tile(i, 184, im)
    label(320, 468, "128 × 128 pixels each", 18, muted, anchor="mm")
    label(752, 468, "128 × 128 pixels", 18, muted, anchor="mm")
    label(1184, 468, "89 rows × 96 columns each", 18, muted, anchor="mm")
    draw.line((48, 507, 1456, 507), fill="#C1CFD9", width=2)
    label(48, 551, "FIG. 8    Spatial fields", 22, teal, True)
    label(1456, 551, "256 × 256 source grids   /   128 × 128 analysis grids", 19, muted, anchor="rm")
    for i, (_, _, name) in enumerate(MODELS):
        label(176+288*i, 600, name, 21, anchor="mm")
        tile(i, 627, fields[i])
        tile(i, 952, maps[i])
    label(48, 919, "State categories", 21, teal, True)
    for i, interval in enumerate(("[0, 0.25)", "[0.25, 0.50)", "[0.50, 0.75)", "[0.75, 1]")):
        x = 350 + 285*i
        draw.rectangle((x, 907, x+25, 930), fill=tuple(map(int, STATES[i])))
        label(x+37, 919, f"{i+1}   {interval}", 19)
    return sheet


README = """HRT synthetic images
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
"""

def save_experiment(base, arrays, rgb, state_grid):
    np.savez_compressed(base.with_suffix(".npz"), **arrays)
    np.savetxt(base.with_name(base.name + "_s_rows.csv"), rows(arrays["s_xy"]),
               delimiter=",", fmt="%.17g")
    Image.fromarray(rgb).save(base.with_suffix(".png"))
    state_rgb = STATES[rows(state_grid) - 1]
    Image.fromarray(state_rgb).save(base.with_name(base.name + "_categories.png"))
    return state_rgb


def generate(out, strict=False):
    out = Path(out)
    source, pair = fig7_pair()
    models = {key: prepare_fig8(field) for key, field in fig8_fields().items()}
    checks = verify(source, pair, models)
    failed = [name for name, v in checks.items() if not v["matches"]]
    if failed:
        msg = "Reference differences in " + ", ".join(failed)
        if strict:
            raise RuntimeError(msg + ". No output written.")
        print("WARNING:", msg)
        if checks["seven_analysis_grids_9dp_and_labels"]["matches"]:
            print("All analysis values still match to 9 decimal places and labels match exactly.")
        else:
            print("WARNING: Analysis data differ from the reference. Check before use.")
    else:
        print(f"PASS: {len(checks)}/{len(checks)} reference checks and inversion tests.")

    p4, p7, p8 = (out / sub for sub in ("fig4", "fig7", "fig8"))
    small = p8 / "analysis_128"
    for directory in (p4, p7, p8, small):
        directory.mkdir(parents=True, exist_ok=True)
    top = list(fig4_sources())
    for name, rgb in zip(("trapping", "shifting"), top):
        Image.fromarray(rgb).save(p4 / (name + ".png"))

    np.savez_compressed(p7 / "source_128.npz", **source)
    top.append(VIRIDIS[rows(source["level_xy"])])
    Image.fromarray(top[-1]).save(p7 / "source_128.png")
    for name, d in pair.items():
        k = rows(d["level_xy"])
        np.savetxt(p7 / f"Fig7_levels_{name}.csv", k, delimiter=",", fmt="%d")
        top.append(VIRIDIS[k])
        save_experiment(p7 / ("pattern_" + name), d, top[-1], d["category_xy"])

    fields, maps = [], []
    for key, stem, _ in MODELS:
        d = models[key]
        colors = {"b": YLGNBU, "e": JET_PERIODIC}.get(key, JET)
        bins, _ = levels16(d["field_xy"])
        rgb = colors[rows(bins)]
        fields.append(rgb)
        maps.append(save_experiment(p8 / stem, d, rgb, d["category_full_xy"]))
        Image.fromarray(colors[rows(bins[::2, ::2])]).save(small / (stem + ".png"))
        Image.fromarray(STATES[rows(d["category_xy"]) - 1]).save(small / (stem + "_categories.png"))

    overview(top, fields, maps).save(out / "HRT_Synthetic_Overview.png")
    (out / "README.txt").write_text(README, encoding="utf-8")
    report = dict(python=platform.python_version(), numpy=np.__version__, pillow=PIL.__version__,
                  seed=SEED, models={k: stem for k, stem, _ in MODELS},
                  reference_checks=checks, all_checks_passed=not failed)
    (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Wrote 7 experimental images, 2 illustrations, source grids and category maps.")
    print("Output directory:", out.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce the HRT synthetic image inputs.")
    parser.add_argument("--out", type=Path, default=Path("hrt_synthetic"),
                        help="Output directory (default: hrt_synthetic)")
    parser.add_argument("--strict", action="store_true",
                        help="Stop before writing if a reference checksum differs.")
    args = parser.parse_args()
    generate(args.out, args.strict)
