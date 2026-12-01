#!/bin/bash
# Stage-1b: constructive episodes (env stops at witness coverage 1.0; reward -k/n; stop head). Fixed-coverage traction rule.
set -u
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; R=/mnt/hdd/research/MLAG/pgagp/runs; E=/mnt/hdd/research/MLAG/pgagp/eval; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "== reference fixed-coverage evals $(date)"
$PY scripts/ce_eval.py --ckpt $R/smoke_L3_seed1234/best.pt 2>/dev/null > $E/ce_ref_smoke30.json; cat $E/ce_ref_smoke30.json
$PY scripts/ce_eval.py --ckpt $R/full_L3_seed1234/best.pt 2>/dev/null > $E/ce_ref_plain200.json; cat $E/ce_ref_plain200.json
echo "== CE+hops 20 epochs $(date)"
$PY -u -m pgagp.train.po_bt --epochs 20 --batch_size 32 --K 8 --level 3 --ce 1 --use_hops 1 --ckpt_tag ce_hops_seed1234 --seed 1234 --eval_every 2 > $R/ce_hops_seed1234.log 2>&1
$PY scripts/ce_eval.py --ckpt $R/ce_hops_seed1234/best.pt 2>/dev/null > $E/ce_hops_ep20.json; cat $E/ce_hops_ep20.json
VERDICT=$($PY - <<'EOF'
import json, sys
E = "/mnt/hdd/research/MLAG/pgagp/eval/"; ref = json.load(open(E + "ce_ref_smoke30.json")); d = json.load(open(E + "ce_hops_ep20.json"))
ok = d["env_guards_over_n"] <= 0.9 * ref["env_guards_over_n"] and d["env_reached"] >= ref["env_reached"] - 0.01
print(f"# CE+hops: guards/n to full witness coverage {d['env_guards_over_n']:.3f} (reached {d['env_reached']:.3f}) vs plain-30 {ref['env_guards_over_n']:.3f} ({ref['env_reached']:.3f}) -> {'PASS' if ok else 'FAIL'}", file=sys.stderr)
print("PASS" if ok else "FAIL")
EOF
)
echo "verdict: $VERDICT"
if [ "$VERDICT" == "PASS" ]; then
  echo "== continuing CE+hops to 200 epochs $(date)"
  $PY -u -m pgagp.train.po_bt --epochs 200 --batch_size 32 --K 8 --level 3 --ce 1 --use_hops 1 --ckpt_tag ce_hops_seed1234 --seed 1234 --eval_every 2 --resume $R/ce_hops_seed1234/last.pt >> $R/ce_hops_seed1234.log 2>&1 &
fi
echo "== waiting for the GPU (hops arm) before the attribution arm $(date)"
while pgrep -f 'ckpt_tag s1_pghops_seed1234' > /dev/null; do sleep 60; done
echo "== CE without hops, 20 epochs (attribution) $(date)"
$PY -u -m pgagp.train.po_bt --epochs 20 --batch_size 32 --K 8 --level 3 --ce 1 --use_hops 0 --ckpt_tag ce_nohops_seed1234 --seed 1234 --eval_every 2 > $R/ce_nohops_seed1234.log 2>&1
$PY scripts/ce_eval.py --ckpt $R/ce_nohops_seed1234/best.pt 2>/dev/null > $E/ce_nohops_ep20.json; cat $E/ce_nohops_ep20.json
$PY scripts/ce_eval.py --ckpt $R/s1_pghops_seed1234/best.pt 2>/dev/null > $E/ce_ref_pghops200.json; cat $E/ce_ref_pghops200.json
wait
if [ "$VERDICT" == "PASS" ]; then $PY scripts/ce_eval.py --ckpt $R/ce_hops_seed1234/best.pt 2>/dev/null > $E/ce_hops_final.json; cat $E/ce_hops_final.json; fi
echo "== DONE $(date)"
