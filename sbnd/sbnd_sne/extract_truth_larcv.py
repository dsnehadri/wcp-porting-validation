#!/usr/bin/env python3
"""
extract_truth_larcv.py -- Route B: pull TRUE 3D deposit positions out of the
reco1 file's Supera output (larcv) into a JSON the 2x2 diagnostic can overlay.

reco1 ran Supera, which voxelized the true SimEnergyDeposits into larcv
cluster3d/sparse3d products (e.g. 'cluster3d_sed_tree'). We read those voxels,
convert voxel id -> (x,y,z) in cm via the Voxel3DMeta, and dump them.

IMPORTANT: Supera stores voxels in ITS OWN coordinate frame, which may be
offset from the BEE reco frame (x in [-200,200], y in [-200,200], z in [0,500]).
This script PRINTS the meta ranges on entry 0 so we can compare and, if needed,
apply TRUTH_DX/DY/DZ offsets to line it up.

Usage (in the container with larcv2 set up):
    export SCE_TOP=~/repos/wcp-porting-validation/sbnd/sbnd_abhat
    python extract_truth_larcv.py ~/repos/sbnd/cosmic_sim/cosmic_reco1_dnnsp.root
    # knobs:
    #   TRUTH_DTYPE=cluster3d TRUTH_PRODUCER=sed   (defaults)
    #   TRUTH_DX=-200 TRUTH_DY=0 TRUTH_DZ=0        (offsets, cm; after we see meta)
    #   MAX_EVENTS=10                              (limit for a quick test)
Writes: $SCE_TOP/sce_test/truth_points.json  {x:[],y:[],z:[]}
Then:   TRUTH_FILE=$SCE_TOP/sce_test/truth_points.json python make_reco_truth_2x2.py
"""
import os, sys, json

INFILE = sys.argv[1] if len(sys.argv) > 1 else \
    os.path.expanduser("~/repos/sbnd/cosmic_sim/cosmic_reco1_dnnsp.root")
DTYPE    = os.environ.get("TRUTH_DTYPE", "cluster3d")     # or "sparse3d"
PRODUCER = os.environ.get("TRUTH_PRODUCER", "sed")        # larcv producer name
DX = float(os.environ.get("TRUTH_DX", "0"))
DY = float(os.environ.get("TRUTH_DY", "0"))
DZ = float(os.environ.get("TRUTH_DZ", "0"))
MAXEV = int(os.environ.get("MAX_EVENTS", "0"))            # 0 = all
OUT = os.path.join(os.environ["SCE_TOP"], "sce_test", "truth_points.json")

# This larcv2 build ships liblarcv.so but NO python package, so the usual
# `from larcv import larcv` fails. That package is just a wrapper around the
# shared lib, so load it directly via PyROOT and use the ROOT.larcv namespace.
import ROOT
if ROOT.gSystem.Load("liblarcv") < 0:
    raise SystemExit("[fatal] could not load liblarcv.so -- is larcv2 set up (ups) "
                     "so its lib dir is on LD_LIBRARY_PATH?")
larcv = ROOT.larcv

io = larcv.IOManager(larcv.IOManager.kREAD)
io.add_in_file(INFILE)
io.initialize()
n = io.get_n_entries()
if MAXEV: n = min(n, MAXEV)
print(f"file: {INFILE}\nentries: {n}   reading {DTYPE} '{PRODUCER}'   offset=({DX},{DY},{DZ})")

X, Y, Z = [], [], []
for e in range(n):
    io.read_entry(e)
    ev = io.get_data(DTYPE, PRODUCER)
    meta = ev.meta()
    if e == 0:
        print("meta  x:[%.1f, %.1f]  y:[%.1f, %.1f]  z:[%.1f, %.1f]  cm" % (
            meta.min_x(), meta.max_x(), meta.min_y(), meta.max_y(),
            meta.min_z(), meta.max_z()))
        print("      <-- compare to BEE reco frame x,y in [-200,200], z in [0,500]")
    if DTYPE == "cluster3d":
        arr = ev.as_vector()
        for c in range(arr.size()):
            vv = arr[c].as_vector()
            for i in range(vv.size()):
                vid = vv[i].id()
                X.append(meta.pos_x(vid) + DX)
                Y.append(meta.pos_y(vid) + DY)
                Z.append(meta.pos_z(vid) + DZ)
    else:  # sparse3d
        vv = ev.as_vector()
        for i in range(vv.size()):
            vid = vv[i].id()
            X.append(meta.pos_x(vid) + DX)
            Y.append(meta.pos_y(vid) + DY)
            Z.append(meta.pos_z(vid) + DZ)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump({"x": X, "y": Y, "z": Z}, open(OUT, "w"))
if X:
    print("point ranges  x:[%.1f,%.1f] y:[%.1f,%.1f] z:[%.1f,%.1f]" % (
        min(X), max(X), min(Y), max(Y), min(Z), max(Z)))
print("wrote", OUT, " npts", len(X))
