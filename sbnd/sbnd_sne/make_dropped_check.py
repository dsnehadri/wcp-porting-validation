#!/usr/bin/env python3
"""
make_dropped_check.py -- which imaged points get NO SCE correction?

img and sce3d are the same clustering node; sce3d only keeps points the
SCECorrection could place. Pair img<->sce3d by charge q (SCE-invariant); an
img point whose q is absent from sce3d was DROPPED (not corrected). Plot kept
vs dropped in Y-Z and Y-X, and quantify how edge/out-of-FV the dropped ones are.

    export SCE_TOP=~/repos/wcp-porting-validation/sbnd/sbnd_abhat
    EVENT=5 python make_dropped_check.py
"""
import zipfile, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCE_TOP = os.environ["SCE_TOP"]
ZIP = os.path.join(SCE_TOP, "sce_test", "mabc-all-apa.zip")
OUT = os.path.join(SCE_TOP, "sce_test", "validation_plots"); os.makedirs(OUT, exist_ok=True)
EVENT = os.environ.get("EVENT", "5")

z = zipfile.ZipFile(ZIP)
img = json.load(z.open("data/%s/%s-img-global.json" % (EVENT, EVENT)))
sce = json.load(z.open("data/%s/%s-sce3d-global.json" % (EVENT, EVENT)))

ix = np.array(img["x"]); iy = np.array(img["y"]); iz = np.array(img["z"])
sceq = set(sce["q"])
kept = np.array([q in sceq for q in img["q"]])
drop = ~kept
nd = int(drop.sum()); nt = drop.size
print("event %s: img %d  sce3d %d  dropped %d (%.1f%%)"
      % (EVENT, nt, len(sce["q"]), nd, 100.0 * nd / max(nt, 1)))

# FV bounds from clus.jsonnet (with the ~2-3 cm margins)
FVx, FVy, FVz = 202.5, 200.312, (4.05, 505.35)
if nd:
    dx, dy, dz = ix[drop], iy[drop], iz[drop]
    edge = ((np.abs(dx) > FVx - 5) | (np.abs(dy) > FVy - 5)
            | (dz < FVz[0] + 5) | (dz > FVz[1] - 5))
    print("  dropped near an FV edge (within 5 cm): %.1f%%" % (100.0 * edge.mean()))
    print("  dropped |x| range [%.1f,%.1f]  |y| max %.1f  z [%.1f,%.1f]"
          % (np.abs(dx).min(), np.abs(dx).max(), np.abs(dy).max(), dz.min(), dz.max()))
    # cathode-vs-anode test: are dropped points enriched near the cathode (x=0)?
    axk, axd = np.abs(ix[kept]), np.abs(dx)
    print("  |x| (dist from cathode):  kept median %.1f cm   dropped median %.1f cm"
          % (np.median(axk), np.median(axd)))
    for nm, lo, hi in [("near cathode |x|<20", 0, 20), ("mid 20-180", 20, 180),
                       ("near anode |x|>180", 180, 1e9)]:
        print("    %-22s kept %4.1f%%   dropped %4.1f%%"
              % (nm, 100*np.mean((axk >= lo) & (axk < hi)),
                     100*np.mean((axd >= lo) & (axd < hi))))
    print("  dropped points: East(x<0) %d   West(x>0) %d   (both sides -> cathode-crossers)"
          % (int((dx < 0).sum()), int((dx > 0).sum())))

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(19, 6))
for ax, A, B, xl, yl, xlim in [(a1, iz, iy, "Z [cm]", "Y [cm]", (0, 510)),
                               (a2, ix, iy, "X [cm]", "Y [cm]", (-205, 205))]:
    ax.scatter(A[kept], B[kept], s=2, c="0.75", lw=0, label="kept (corrected in sce3d)")
    ax.scatter(A[drop], B[drop], s=4, c="red", lw=0, label="dropped (no SCE correction)")
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_xlim(*xlim); ax.set_ylim(-205, 205)
    ax.legend(loc="upper right", fontsize=8, markerscale=3)
a2.axvline(0, color="0.6", ls=":", lw=0.8)
# |x| distribution: does 'dropped' pile up at the cathode (x->0)?
a3.hist(np.abs(ix[kept]), bins=40, range=(0, 205), histtype="step", lw=1.7,
        color="0.5", density=True, label="kept")
a3.hist(np.abs(ix[drop]), bins=40, range=(0, 205), histtype="step", lw=1.7,
        color="red", density=True, label="dropped")
a3.set_xlabel("|x| = distance from cathode [cm]"); a3.set_ylabel("normalized")
a3.set_title("cathode (0)  <-->  anode (200)"); a3.legend(fontsize=9)
fig.suptitle("event %s: imaged points kept vs dropped by SCE correction" % EVENT, fontsize=12)
fig.tight_layout()
fig.savefig(OUT + "/19_dropped_by_sce.png", dpi=120); plt.close(fig)
print("wrote", OUT + "/19_dropped_by_sce.png")
