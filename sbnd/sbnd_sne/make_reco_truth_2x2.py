#!/usr/bin/env python3
"""
make_reco_truth_2x2.py -- reco vs truth  x  distorted vs SCE-corrected.

                     | distorted (SCE present)      | physical (SCE removed)
   ------------------+------------------------------+---------------------------
   RECO   (top row)  | (1) img   x_t0               | (2) sce3d  x_sce
   TRUTH  (bottom)   | (4) truth + forward SCE      | (3) truth (physical)

Each COLUMN should agree:
   (2) reco+correction  ~=  (3) truth          -> the correction recovers truth
   (4) truth distorted  ~=  (1) raw reco       -> distorting truth reproduces reco

Env:
   TRUTH_FILE   per-event truth JSON from extract_truth_gallery.py
   EVENT        "" = all events pooled; else a single event index (e.g. "5")
   VIEW         "xy" (default) or "yz"  (Y-Z avoids the cosmic drift-T0 x-scramble)
"""
import zipfile, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ROOT

SCE_TOP = os.environ["SCE_TOP"]
ZIP = os.path.join(SCE_TOP, "sce_test", "mabc-all-apa.zip")
OUT = os.path.join(SCE_TOP, "sce_test", "validation_plots"); os.makedirs(OUT, exist_ok=True)
TRUTH_FILE = os.environ.get("TRUTH_FILE", os.path.join(SCE_TOP, "sce_test", "truth_points.json"))
EVENT = os.environ.get("EVENT", "")       # single event index, e.g. "5"
N     = int(os.environ.get("N", "0"))     # first N events (1..N); 0 = all
VIEW  = os.environ.get("VIEW", "xy").lower()
MAP = ("/cvmfs/sbnd.opensciencegrid.org/products/sbnd/sbnd_data/v01_42_00/"
       "SCEoffsets/SCEoffsets_SBND_E500_dualmap_CV_voxelTH3.root")

# forward map: reco = true + fwd  -> used to distort truth into reco space
f = ROOT.TFile.Open(MAP)
Hf = {(c, t): f.Get(f"TrueFwd_Displacement_{c}_{t}") for c in ("X", "Y", "Z") for t in ("E", "W")}
def _clamp(a, v):
    lo = a.GetBinCenter(1); hi = a.GetBinCenter(a.GetNbins()); pad = 1e-3 * a.GetBinWidth(1)
    return lo + pad if v < lo + pad else (hi - pad if v > hi - pad else v)
def _fwd(c, t, x, y, z):
    h = Hf[(c, t)]
    return h.Interpolate(_clamp(h.GetXaxis(), x), _clamp(h.GetYaxis(), y), _clamp(h.GetZaxis(), z))

z = zipfile.ZipFile(ZIP)
allev = sorted({n.split("/")[1] for n in z.namelist() if n.startswith("data/")}, key=int)
if EVENT:
    evs = [EVENT]
elif N:
    evs = allev[:N]        # first N events (1st..Nth)
else:
    evs = allev

def load_reco(key):
    X, Y, Z = [], [], []
    for e in evs:
        try:
            d = json.load(z.open("data/%s/%s-%s-global.json" % (e, e, key)))
        except KeyError:
            continue
        X += d["x"]; Y += d["y"]; Z += d["z"]
    return np.array(X), np.array(Y), np.array(Z)

img = load_reco("img")            # (1) reco, no SCE correction
sce = load_reco("sce3d")          # (2) reco, SCE-corrected

truth_all = json.load(open(TRUTH_FILE)) if os.path.exists(TRUTH_FILE) else {}
tx, ty, tz = [], [], []
for e in evs:
    d = truth_all.get(str(e))
    if d:
        tx += d["x"]; ty += d["y"]; tz += d["z"]
tx, ty, tz = np.array(tx), np.array(ty), np.array(tz)
tru = (tx, ty, tz)                # (3) truth, physical

# (4) truth distorted into reco space via forward map
if tx.size:
    dx = np.empty_like(tx); dy = np.empty_like(ty); dz = np.empty_like(tz)
    for i in range(tx.size):
        t = "E" if tx[i] < 0 else "W"
        dx[i] = tx[i] + _fwd("X", t, tx[i], ty[i], tz[i])
        dy[i] = ty[i] + _fwd("Y", t, tx[i], ty[i], tz[i])
        dz[i] = tz[i] + _fwd("Z", t, tx[i], ty[i], tz[i])
    trud = (dx, dy, dz)
else:
    trud = (tx, ty, tz)
print("pts: img %d  sce3d %d  truth %d" % (img[0].size, sce[0].size, tx.size))

def axes(P):                      # pick the two plotted axes for the chosen view
    X, Y, Z = P
    return (Z, Y) if VIEW == "yz" else (X, Y)
xlabel = "Z [cm]" if VIEW == "yz" else "X [cm]"
xlim = (0, 500) if VIEW == "yz" else (-200, 200)

# grid: columns = distorted | physical ; rows = reco | truth
panels = [[(img,  "#1f77b4", "(1) RECO  no SCE correction  [img]"),
           (sce,  "#2ca02c", "(2) RECO + SCE correction  [sce3d]")],
          [(trud, "#d62728", "(4) TRUTH + forward SCE   (compare to 1)"),
           (tru,  "#9467bd", "(3) TRUTH physical        (compare to 2)")]]

fig, axs = plt.subplots(2, 2, figsize=(13, 12), sharex=True, sharey=True)
for r in range(2):
    for c in range(2):
        P, col, title = panels[r][c]
        a, b = axes(P)
        if len(a):
            axs[r, c].scatter(a, b, s=1, c=col, alpha=0.25, lw=0)
        axs[r, c].set_title(title, fontsize=10)
        axs[r, c].set_xlim(*xlim); axs[r, c].set_ylim(-200, 200)
        axs[r, c].set_xlabel(xlabel); axs[r, c].set_ylabel("Y [cm]")
        if VIEW != "yz":
            axs[r, c].axvline(0, color="0.7", ls=":", lw=0.8)
sub = ("event %s" % EVENT) if EVENT else ("%d events" % len(evs))
fig.suptitle("reco vs truth  x  distorted vs corrected   (%s view, %s)  "
             "-- columns should match" % (VIEW.upper(), sub), fontsize=13)
fig.tight_layout()
fig.savefig(OUT + "/18_reco_truth_2x2.png", dpi=120); plt.close(fig)
print("wrote", OUT + "/18_reco_truth_2x2.png")
