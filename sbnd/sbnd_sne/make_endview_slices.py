#!/usr/bin/env python3
"""
make_endview_slices.py -- map-only end-view (x-y) slices of the SBND SCE
forward-displacement dualmap at a fixed z.

Reads ONLY the TH3 map (no reco / no zip), exactly like make_transverse_profiles.py.
Produces 15_endview_slices.png: Delta x / Delta y / Delta z heatmaps in the x-y
plane at z = Z_SLICE, East (x<0) and West (x>0) halves stitched at the cathode.

    source <your sce env>
    python make_endview_slices.py
    # optional: Z_SLICE=10  SCE_MAP_FILE=/path/map.root  python make_endview_slices.py
"""
import os
import numpy as np
import ROOT
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

MAP_FILE = os.environ.get(
    "SCE_MAP_FILE",
    "/cvmfs/sbnd.opensciencegrid.org/products/sbnd/sbnd_data/v01_42_00/"
    "SCEoffsets/SCEoffsets_SBND_E500_dualmap_CV_voxelTH3.root",
)
Z_SLICE = float(os.environ.get("Z_SLICE", "255"))   # cm; ~0 or ~500 to see Delta z
OUTDIR  = os.environ.get("SCE_PLOT_OUT", "validation_plots")
OUTNAME = "15_endview_slices.png"
# Z_OWN_SCALE=1 -> Delta z gets its own color scale (reveals small mid-z structure);
# default 0 -> Delta z shares Delta y's scale (reads as "negligible at mid-z").
Z_OWN_SCALE = os.environ.get("Z_OWN_SCALE", "0").lower() in ("1", "true", "yes", "on")

# x-y sampling grid (cm)
NX, NY = 240, 240
XLO, XHI = -200.0, 200.0
YLO, YHI = -200.0, 200.0

# ----------------------------------------------------------------------------
if not os.path.exists(MAP_FILE):
    raise SystemExit(f"[fatal] SCE map not found:\n  {MAP_FILE}\n  set SCE_MAP_FILE.")
f = ROOT.TFile.Open(MAP_FILE)
if not f or f.IsZombie():
    raise SystemExit(f"[fatal] cannot open {MAP_FILE}")

# forward displacement: Delta = reco - true
H = {(c, t): f.Get(f"TrueFwd_Displacement_{c}_{t}")
     for c in ("X", "Y", "Z") for t in ("E", "W")}
for (c, t), h in H.items():
    if not h:
        raise SystemExit(f"[fatal] missing histogram TrueFwd_Displacement_{c}_{t}")

def clampax(a, v):
    lo = a.GetBinCenter(1); hi = a.GetBinCenter(a.GetNbins()); pad = 1e-3 * a.GetBinWidth(1)
    return lo + pad if v < lo + pad else (hi - pad if v > hi - pad else v)
def mapval(h, x, y, z):
    return h.Interpolate(clampax(h.GetXaxis(), x), clampax(h.GetYaxis(), y), clampax(h.GetZaxis(), z))

xs = np.linspace(XLO, XHI, NX)
ys = np.linspace(YLO, YHI, NY)
grids = {c: np.full((NY, NX), np.nan) for c in ("X", "Y", "Z")}
print(f"sampling {NX}x{NY} grid at z = {Z_SLICE:.0f} cm ...")
for ix, x in enumerate(xs):
    t = "E" if x < 0 else "W"          # pick the TPC's dualmap half
    for iy, y in enumerate(ys):
        for c in ("X", "Y", "Z"):
            grids[c][iy, ix] = mapval(H[(c, t)], x, y, Z_SLICE)

# Delta x on its own scale; Delta y / Delta z share a scale so Delta z reads as
# "negligible at mid-z" (matches the technote end-view convention).
mX = np.nanmax(np.abs(grids["X"])) or 1.0
mY = np.nanmax(np.abs(grids["Y"])) or 1.0
mZ = np.nanmax(np.abs(grids["Z"])) or 1.0
mYZ = max(mY, mZ)
SCALE = {"X": mX, "Y": mYZ, "Z": (mZ if Z_OWN_SCALE else mYZ)}
print(f"z = {Z_SLICE:.0f} cm:  max|dx| = {mX:.3f}   max|dy| = {mY:.3f}   "
      f"max|dz| = {mZ:.4f}  [cm]   (scan z to find where each peaks)")
print(f"Delta z color scale: {'own (±%.3g cm)' % mZ if Z_OWN_SCALE else 'shared with Delta y'}")

os.makedirs(OUTDIR, exist_ok=True)
fig, axes = plt.subplots(1, 3, figsize=(18, 5.4))
fig.suptitle(f"SBND SCE dualmap — end-view forward displacements at z = {Z_SLICE:.0f} cm",
             fontsize=13)
for ax, c, lab in zip(axes, ("X", "Y", "Z"), ("x", "y", "z")):
    m = SCALE[c]
    im = ax.imshow(grids[c], origin="lower", extent=[XLO, XHI, YLO, YHI],
                   cmap="RdBu_r", vmin=-m, vmax=m, aspect="auto")
    fig.colorbar(im, ax=ax, pad=0.02, label=rf"$\Delta {lab}$ [cm]")
    ax.axvline(0, color="0.4", ls=":", lw=0.8)
    ax.text(4, YLO + 8, "Cathode", rotation=90, va="bottom", ha="left",
            color="0.4", fontsize=8)
    ax.set_xlabel("x [cm]"); ax.set_ylabel("y [cm]")
    ax.set_title(rf"SCE forward $\Delta {lab}$")
    ax.text(0.97, 0.97, f"z = {Z_SLICE:.0f} cm", transform=ax.transAxes,
            ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7"))
    ax.text(0.03, 0.04, "SBND Simulation\nPreliminary", transform=ax.transAxes,
            ha="left", va="bottom", color="0.55", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = os.path.join(OUTDIR, OUTNAME)
fig.savefig(out, dpi=140)
print("[ok] wrote", out)
