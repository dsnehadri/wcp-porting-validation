# sbnd_sne — SCE validation plots (CORSIKA-cosmic cross-check)

Plot-making + config for cross-checking the SBND SCE `SCECorrection` migration
(from `sbnd_abhat`) against a **CORSIKA cosmic-muon** sample, complementing
Avinay's cathode-crossing-muon validation.

## Pipeline

```
cosmic detsim (already DNN-SP'd: simtpc2d:dnnsp)
  → lar -c wcls-img-clus.fcl   (WCT imaging + all_apa clustering, SCECorrection)
  → mabc-all-apa.zip           (BEE sets: img, sce3d, ...)
  → the plot scripts below
```

Set `SCE_TOP` so `$SCE_TOP/sce_test/mabc-all-apa.zip` is the clustering output;
plots land in `$SCE_TOP/sce_test/validation_plots/`.

## Config (required to produce the zip)

- `clus.jsonnet`         — all_apa clustering; emits `img` + `sce3d` BEE sets (from sbnd_abhat).
- `wcls-img-clus.jsonnet`— WCT graph (per-anode img → per_apa clus → all_apa merge).
- `wcls-img-clus.fcl`    — art driver (reads `simtpc2d:dnnsp`).
- `sbnd-charge-error.json.bz2` — charge-error stand-in the img config loads at
  parse time (a MicroBooNE map renamed; irrelevant to the SCE closure).

## Plot / analysis scripts

- `make_validation_3d.py`   — pairs `img`↔`sce3d` by q; reco-vs-map closure:
  09 X residual, 10 Y/Z residual, 11 transverse profiles, 12/13 Δx-vs-drift,
  14 boundary closure, 16 profile+W/E ratio, 17 binned medians (per-APA map).
- `make_endview_slices.py`  — 15: map-only x-y slices of the forward map at a z
  (`Z_SLICE`, `Z_OWN_SCALE=1` to reveal small Δz).
- `make_reco_truth_2x2.py`  — 18: reco vs truth × distorted vs SCE-corrected
  (`EVENT=`/`N=`/`VIEW=yz`). Truth from `extract_truth_gallery.py`.
- `extract_truth_gallery.py`— true SimEnergyDeposit positions from the g4 file
  via gallery+PyROOT → per-event `truth_points.json`.
- `extract_truth_larcv.py`  — (Route B, unused) larcv extraction; the deployed
  larcv2 build lacks its python package, so gallery is used instead.
- `make_dropped_check.py`   — 19: which imaged points get no SCE correction
  (finding: ~23% dropped, concentrated at the drift boundaries — cathode-crossing
  clusters the per-APA correction can't span + near/beyond-anode cosmic-T0 points).

## Note (cosmic-specific)

Reco `x` uses a fixed trigger T0, so off-trigger cosmic tracks are misplaced in x;
Y–Z comparisons (and the per-point closure) are robust to this, x-overlays are not.
