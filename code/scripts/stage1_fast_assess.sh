#!/bin/bash
# Stage-1 fast assessment: two arms x 20 epochs -> redundancy diagnostic vs references -> continue passing arms to 200 -> exact eval.
set -u
cd ~/Radno/MLAG/code/PGAGP
PY=~/.conda/envs/MLAG/bin/python; R=/mnt/hdd/research/MLAG/pgagp/runs; E=/mnt/hdd/research/MLAG/pgagp/eval; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "== rebuild graph pickles (hops) $(date)"; $PY -c "import sys; sys.path.insert(0,'.'); from pgagp.data.graph_dataset import GraphDataset; [print(s, len(GraphDataset(s, level=3, rebuild=True)), flush=True) for s in ['dev','train','test','large']]"
echo "== proxy study $(date)"; $PY scripts/proxy_study.py > $E/proxy_study.json 2> $E/proxy_study.err; cat $E/proxy_study.json
echo "== reference diagnostics $(date)"
$PY scripts/redundancy_diag.py --ckpt $R/smoke_L3_seed1234/best.pt > $E/diag_ref_smoke30.json; $PY scripts/redundancy_diag.py --ckpt $R/full_L3_seed1234/best.pt > $E/diag_ref_plain200.json; cat $E/diag_ref_smoke30.json $E/diag_ref_plain200.json
echo "== 20-epoch arms $(date)"
$PY -u -m pgagp.train.po_bt --epochs 20 --batch_size 32 --K 8 --level 3 --pg_weight 1.0 --ckpt_tag s1_pg_seed1234 --seed 1234 --eval_every 2 > $R/s1_pg_seed1234.log 2>&1 &
$PY -u -m pgagp.train.po_bt --epochs 20 --batch_size 32 --K 8 --level 3 --pg_weight 1.0 --use_hops 1 --ckpt_tag s1_pghops_seed1234 --seed 1234 --eval_every 2 > $R/s1_pghops_seed1234.log 2>&1 &
wait
echo "== diagnostics at epoch 20 $(date)"
for arm in s1_pg_seed1234 s1_pghops_seed1234; do $PY scripts/redundancy_diag.py --ckpt $R/$arm/last.pt > $E/diag_${arm}_ep20.json; cat $E/diag_${arm}_ep20.json; done
# traction rule: continue an arm if its redundant fraction at epoch 20 is below 0.8 x the 30-epoch plain reference AND k/OPT not worse than the reference
PASS=$($PY - <<'EOF'
import json
ref = json.load(open("/mnt/hdd/research/MLAG/pgagp/eval/diag_ref_smoke30.json")); out = []
for arm in ["s1_pg_seed1234", "s1_pghops_seed1234"]:
    d = json.load(open(f"/mnt/hdd/research/MLAG/pgagp/eval/diag_{arm}_ep20.json"))
    ok = d["redundant_frac"] < 0.8 * ref["redundant_frac"] and d["k_over_opt"] <= ref["k_over_opt"] + 0.02
    print(f"# {arm}: redundant {d['redundant_frac']:.3f} vs ref {ref['redundant_frac']:.3f}; k/OPT {d['k_over_opt']:.3f} vs {ref['k_over_opt']:.3f}; cov {d['cache_cov']:.4f} -> {'PASS' if ok else 'FAIL'}", file=__import__('sys').stderr)
    if ok: out.append(arm)
print(" ".join(out))
EOF
)
echo "passing arms: [$PASS]"
for arm in $PASS; do
  HOPS=0; [[ $arm == *hops* ]] && HOPS=1
  echo "== continuing $arm to 200 epochs $(date)"
  $PY -u -m pgagp.train.po_bt --epochs 200 --batch_size 32 --K 8 --level 3 --pg_weight 1.0 --use_hops $HOPS --ckpt_tag $arm --seed 1234 --eval_every 2 --resume $R/$arm/last.pt >> $R/$arm.log 2>&1 &
done
wait
for arm in $PASS; do
  echo "== final eval $arm $(date)"
  $PY scripts/redundancy_diag.py --ckpt $R/$arm/best.pt > $E/diag_${arm}_final.json; cat $E/diag_${arm}_final.json
  $PY -u scripts/eval_policy.py --ckpt $R/$arm/best.pt --split test --K 16 --level 3 2>&1 | grep -v 'torch.load\|ck = torch' > $E/policy_${arm}_test.log
  grep -v '^[0-9]*/' $E/policy_${arm}_test.log | grep 'all \|position\|H2' | cut -c1-330
done
echo "== DONE $(date)"
