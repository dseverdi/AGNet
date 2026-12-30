"""Calibrated stop head (paper-1 probe, per step) on a FROZEN policy.
Rollouts: greedy order of the frozen policy with EOS disabled (ce=True), witness coverage tracked (vis), no environment stop.
Head: pol.stop (MLP on [q, max_t dyn, mean_t dyn]) trained by BCE to predict P(witness cov >= tau | state with j guards).
Saves a ce-style checkpoint usable by eval_policy.py --stop_thr and by scripts/stophead_sweep.py.
  python scripts/stophead_train.py --init runs/s1_pghops_seed1234/best.pt --tag stophead_seed1234 [--epochs 8] [--tau 0.99]"""
import sys, os, json, time, argparse, numpy as np, torch, torch.nn.functional as F; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pgagp.config import CACHE
from pgagp.data.graph_dataset import GraphDataset, collate
from pgagp.model.policy import PointGuardPolicy, arch_kwargs
from pgagp.train.po_bt import vis_batch, to_dev

def batches_of(ds, bs):
    order = sorted(range(len(ds)), key=lambda j: ds[j].T); out = []; cur = []
    for j in order:
        if cur and (len(cur) >= bs or (len(cur) + 1) * ds[j].T > 8000): out.append(cur); cur = []
        cur.append(j)
    if cur: out.append(cur)
    return out

def run_epoch(pol, ds, dev, bs, tau, frac, opt=None, collect=False):
    tot, cnt = 0.0, 0; rec = []
    for idxs in batches_of(ds, bs):
        gs = [ds[j] for j in idxs]; b = to_dev(collate(gs), dev); V, W = vis_batch(gs)
        ms = int(frac * max(g.T for g in gs)) + 2 + (max(g.holes for g in gs) // 3)
        with torch.set_grad_enabled(opt is not None):
            tris, poss, logp, k = pol.rollout(b, K=1, greedy=True, max_steps=ms, vis=V, wmask=W, env_tau=2.0)
            SL = pol.stop_logit                       # (B, L+1): logit at state with j guards, j = 0..L
            CT = pol.cov_trace                        # (B, L):   witness coverage after guard j+1
            L = CT.shape[1]; SL = SL[:, :L + 1]
            cov_at = torch.cat([torch.zeros(CT.shape[0], 1, device=CT.device), CT], 1)   # coverage at state with j guards
            placed = (tris >= 0).float()              # (B, L) guard j+1 actually placed
            valid = torch.cat([torch.ones_like(placed[:, :1]), placed], 1).bool()         # state j valid if j guards were placed
            y = (cov_at >= tau).float()
            loss = F.binary_cross_entropy_with_logits(SL[valid], y[valid], reduction="sum")
            if opt is not None: opt.zero_grad(); (loss / valid.sum().clamp(min=1)).backward(); opt.step()
        tot += float(loss); cnt += int(valid.sum())
        if collect:
            p = torch.sigmoid(SL).detach().cpu().numpy(); c = cov_at.detach().cpu().numpy(); v = valid.cpu().numpy()
            for bi, g in enumerate(gs): rec.append(dict(hash=g.hash, name=g.name, n=g.n, opt_pg=g.opt_pg, p=p[bi][v[bi]].round(4).tolist(), cov=c[bi][v[bi]].round(5).tolist()))
    return tot / max(1, cnt), rec

def sweep(rec, tau, thrs):
    """witness-coverage read-out: stop at first j>=1 with p_j > thr; oracle cut = first j with cov_j >= tau"""
    out = {}
    for thr in thrs:
        ks, gate, kk99 = [], [], []
        for r in rec:
            p = np.array(r["p"]); cov = np.array(r["cov"]); J = len(p)
            hit = np.where(p[1:] > thr)[0]; j = int(hit[0]) + 1 if len(hit) else J - 1
            o = np.where(cov >= tau)[0]; j99 = int(o[0]) if len(o) else J - 1
            ks.append(j); gate.append(float(cov[j] >= tau)); kk99.append(j99)
        ks, kk99 = np.array(ks), np.array(kk99)
        out[thr] = dict(gate=float(np.mean(gate)), k_over_k99=float(np.mean(ks / np.maximum(1, kk99))), k_over_n=float(np.mean(ks / np.array([r["n"] for r in rec]))))
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--init", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--tau", type=float, default=0.99); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--frac", type=float, default=0.34)
    ap.add_argument("--level", type=int, default=3); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--dev_limit", type=int, default=0)
    ap.add_argument("--stop_kind", default="mlp"); ap.add_argument("--seed", type=int, default=-1); a = ap.parse_args()   # stop_kind attn: stronger probe (AttnStop); seed >= 0 fixes the head's initialization
    if a.seed >= 0: torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; ck = torch.load(a.init, map_location=dev, weights_only=False)
    AK = {**arch_kwargs(ck), "stop_kind": a.stop_kind}; pol = PointGuardPolicy(P=ck["P"], **AK, use_hops=bool(ck.get("use_hops", False)), remove=bool(ck.get("remove", False)), cov_state=bool(ck.get("cov_state", False)), ce=True).to(dev)
    missing, unexpected = pol.load_state_dict(ck["model"], strict=False); print("[init] missing (should be stop.* only):", missing, "unexpected:", unexpected, flush=True)
    for n_, p_ in pol.named_parameters(): p_.requires_grad = n_.startswith("stop.")
    opt = torch.optim.Adam(pol.stop.parameters(), lr=a.lr)
    tr = GraphDataset("train", level=a.level, limit=a.limit); dv = GraphDataset("dev", level=a.level, limit=a.dev_limit)
    outdir = CACHE / "runs" / a.tag; outdir.mkdir(parents=True, exist_ok=True); best = 1e9; t0 = time.time(); thrs = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
    def save(name, ep): torch.save(dict(**AK, model=pol.state_dict(), P=ck["P"], use_hops=bool(ck.get("use_hops", False)), remove=bool(ck.get("remove", False)), cov_state=bool(ck.get("cov_state", False)), ce=True, epoch=ep, init=a.init, tau=a.tau, stophead=True), outdir / name)
    for ep in range(a.epochs):
        pol.train(); pol.stop.train()
        for m in pol.modules():
            if m is not pol.stop and not any(m is s for s in pol.stop.modules()): m.eval()   # frozen body in eval mode (no dropout/bn drift)
        trl, _ = run_epoch(pol, tr, dev, a.bs, a.tau, a.frac, opt=opt)
        pol.eval(); dvl, rec = run_epoch(pol, dv, dev, a.bs, a.tau, a.frac, collect=True); sw = sweep(rec, a.tau, thrs)
        line = dict(epoch=ep, train_bce=round(trl, 4), dev_bce=round(dvl, 4), secs=round(time.time() - t0), sweep={str(t): {k: round(v, 4) for k, v in d.items()} for t, d in sw.items()})
        print(json.dumps(line), flush=True); open(outdir / "log.jsonl", "a").write(json.dumps(line) + "\n")
        save("last.pt", ep)
        if dvl < best: best = dvl; save("best.pt", ep)
    print("done", outdir, flush=True)

if __name__ == "__main__": main()
