#!/usr/bin/env python3
"""
extract_truth_gallery.py -- read TRUE SimEnergyDeposit positions from the G4 art
file via gallery + PyROOT (no larcv), dump to JSON for the 2x2 diagnostic.

SimEnergyDeposits are the true G4 deposits in LArSoft detector coordinates --
the SAME frame as the BEE reco points (cathode x=0, x in [-200,200], z in [0,500]),
so no coordinate remap should be needed (we print ranges to confirm).

SBND g4 typically has several SED collections; 'ionandscint:priorSCE' is the
pre-SCE (undistorted, true) one. Producer/instance are configurable.

Usage (in the container, larsoft/gallery set up):
    export SCE_TOP=~/repos/wcp-porting-validation/sbnd/sbnd_abhat
    MAX_EVENTS=2 STRIDE=20 python extract_truth_gallery.py ~/repos/sbnd/cosmic_sim/cosmic_sim_g4.root
    # knobs: SED_LABEL=ionandscint  SED_INSTANCE=priorSCE  STRIDE=1  MAX_EVENTS=0(all)
Writes: $SCE_TOP/sce_test/truth_points.json   {x:[],y:[],z:[]}
Then:   TRUTH_FILE=$SCE_TOP/sce_test/truth_points.json python make_reco_truth_2x2.py
"""
import os, sys, json
import ROOT

INFILE = sys.argv[1] if len(sys.argv) > 1 else \
    os.path.expanduser("~/repos/sbnd/cosmic_sim/cosmic_sim_g4.root")
LABEL    = os.environ.get("SED_LABEL", "ionandscint")
INSTANCE = os.environ.get("SED_INSTANCE", "priorSCE")   # "" for no instance
MAXEV    = int(os.environ.get("MAX_EVENTS", "0"))       # 0 = all
STRIDE   = int(os.environ.get("STRIDE", "1"))           # subsample deposits
OUT = os.path.join(os.environ["SCE_TOP"], "sce_test", "truth_points.json")

# gallery + the SimEnergyDeposit dictionary. The dict usually auto-loads via
# rootmaps in a larsoft env; load explicitly too, ignoring failure.
ROOT.gSystem.Load("libgallery")
for lib in ("liblardataobj_Simulation", "liblardataobj_Simulation_dict"):
    ROOT.gSystem.Load(lib)   # harmless if already loaded / not found

from ROOT import gallery, art, std

tag = art.InputTag(LABEL, INSTANCE) if INSTANCE else art.InputTag(LABEL)
files = std.vector(std.string)()
files.push_back(INFILE)
ev = gallery.Event(files)

SEDVEC = ROOT.std.vector("sim::SimEnergyDeposit")
print(f"file: {INFILE}\nreading SimEnergyDeposit '{LABEL}:{INSTANCE}'  stride={STRIDE}")

EVDATA = {}            # per-event: {"0": {x,y,z}, "1": {...}, ...}  (matches zip event idx)
X, Y, Z = [], [], []   # pooled, only for the range printout
ne = 0
while not ev.atEnd():
    if MAXEV and ne >= MAXEV:
        break
    h = ev.getValidHandle[SEDVEC](tag)     # gallery templated getter (cppyy: [] for template)
    seds = h.product()
    xs, ys, zs = [], [], []
    for i in range(0, seds.size(), STRIDE):
        s = seds[i]
        xs.append(s.MidPointX()); ys.append(s.MidPointY()); zs.append(s.MidPointZ())
    EVDATA[str(ne)] = {"x": xs, "y": ys, "z": zs}
    X += xs; Y += ys; Z += zs
    ne += 1
    ev.next()

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(EVDATA, open(OUT, "w"))
print("events", ne, " npts", len(X))
if X:
    print("ranges  x:[%.1f,%.1f] y:[%.1f,%.1f] z:[%.1f,%.1f]  cm" %
          (min(X), max(X), min(Y), max(Y), min(Z), max(Z)))
    print("  <-- compare to BEE reco frame x,y in [-200,200], z in [0,500]")
print("wrote", OUT)
