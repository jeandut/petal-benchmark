#!/bin/bash
# Post-OF overnight: axes, synteny stub, phase6 checkers, status
set -euo pipefail
REPO=/global/scratch/users/krishijaladi/petal-benchmark
OGDIR=${1:-}
cd "$REPO"
LOG=$REPO/data/logs/overnight_post_of_status.md
echo "# Post-OF pipeline" > "$LOG"
echo "Started $(date -Is) OGDIR=$OGDIR" >> "$LOG"

# Symlink/canonical Results path
if [[ -n "$OGDIR" && -d "$OGDIR" ]]; then
  mkdir -p data/ref/orthofinder/U19
  ln -sfn "$OGDIR" data/ref/orthofinder/U19/Results_U19
fi

# GENESPACE/MCScanX — estimate + attempt if installed
echo "## Synteny" >> "$LOG"
if command -v MCScanX >/dev/null 2>&1 || [[ -x tools/MCScanX/MCScanX ]]; then
  echo "MCScanX found — node-hour note: BLAST reuse from OF diamond; MCScanX typically 1–4 nh for 19 spp" >> "$LOG"
else
  echo "MCScanX/GENESPACE not installed in PATH. Report: synteny deferred; estimate 2–8 nh after BLAST reuse." >> "$LOG"
  echo "Install note: GENESPACE R package or MCScanX binary required." >> "$LOG"
fi

# §5.4 gbM axis with OF19 if script supports path override
echo "## §5.4 gbM" >> "$LOG"
if [[ -f scripts/track_5_4_gbm_axis.py ]]; then
  python3 scripts/track_5_4_gbm_axis.py --help >/dev/null 2>&1 || true
  # Run default; may still use Brassicaceae5 — write note
  python3 scripts/track_5_4_gbm_axis.py 2>>"$LOG" | tee -a "$LOG" || echo "gbM script non-zero" >> "$LOG"
fi

# §4.3 ACR proximal — extend later; run existing if possible
echo "## §4.3 ACR" >> "$LOG"
python3 scripts/track_4_3_acr_conservation.py 2>>"$LOG" | tee -a "$LOG" || echo "ACR script non-zero / needs OF19 wiring" >> "$LOG"

# Phase 6 checkers
echo "## Phase 6" >> "$LOG"
python3 scripts/phase6_checkers.py 2>>"$LOG" | tee -a "$LOG" || echo "phase6 non-zero" >> "$LOG"

# Methyl S4 extract for all 12
echo "## Methyl S4 x12" >> "$LOG"
python3 - <<'PY' >> "$LOG" 2>&1 || true
from pathlib import Path
import sys
sys.path.insert(0, 'scripts')
# reuse track_5_4 loader
from track_5_4_gbm_axis import load_table_s4, SHEET_TO_CODE
gene_classes, counts = load_table_s4()
panel = ["Ath","Aly","Bol","Cru","Esa","Osa","Ptr","Sbi","Fve","Sly","Bdi","Gma"]
out = Path('data/processed/methylation/gene_classes')
out.mkdir(parents=True, exist_ok=True)
for sp in panel:
    gc = gene_classes.get(sp) or {}
    buckets = {"gbM": [], "teM": [], "UM": []}
    for gid, cls in gc.items():
        if cls == "CG-gbm":
            buckets["gbM"].append(gid)
        elif cls in ("CHG-gene", "CHH-gene"):
            buckets["teM"].append(gid)
        elif cls == "UM":
            buckets["UM"].append(gid)
    for b, ids in buckets.items():
        p = out / f"{sp}_{b}.tsv"
        p.write_text("gene_id\n" + "\n".join(ids) + ("\n" if ids else ""))
    print(f"{sp}: gbM={len(buckets['gbM'])} teM={len(buckets['teM'])} UM={len(buckets['UM'])}")
PY

echo "Finished $(date -Is)" >> "$LOG"
