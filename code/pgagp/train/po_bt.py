"""Preference-optimisation (Bradley-Terry) trainer ported from VGAGP/po_agp.py:
per batch of B polygons draw K stochastic rollouts, rewards (B,K) from the cache, pref[b,i,j] = 1[r_i > r_j],
loss = -sum pref * logsigmoid(alpha * (logp_i - logp_j)) / n_pairs; Adam + grad clipping; dev eval with greedy rollouts.
"""
import os, time, json, math, numpy as np, torch, torch.nn.functional as F
from torch.utils.data import Sampler
from ..data.graph_dataset import GraphDataset, collate
from ..model.policy import PointGuardPolicy, n_params
from .reward import batch_rewards, batch_step_advantages

class BucketSampler(Sampler):
    """Batches of similar triangle count (shuffled buckets) to limit padding in the dense attention/decoder."""
    def __init__(self, lengths, batch_size, seed=0, bucket=20, budget=0):
        # budget > 0: size-adaptive batches with len(batch) * Tmax^2 <= budget (decoder memory ~ B*K*T*steps, steps ~ T)
        self.l, self.bs, self.rng, self.bucket, self.budget = np.asarray(lengths), batch_size, np.random.default_rng(seed), bucket, budget
        self._n = None
    def _batches(self):
        idx = np.argsort(self.l + self.rng.uniform(0, self.bucket, len(self.l)))
        if not self.budget: return [idx[i:i + self.bs].tolist() for i in range(0, len(idx), self.bs)]
        out, cur, tmax = [], [], 0
        for j in idx:
            t = max(tmax, int(self.l[j]))
            if cur and (len(cur) + 1 > self.bs or (len(cur) + 1) * t * t > self.budget): out.append(cur); cur, t = [], int(self.l[j])
            cur.append(int(j)); tmax = t
        if cur: out.append(cur)
        return out
    def __iter__(self):
        batches = self._batches(); self._n = len(batches); self.rng.shuffle(batches)
        return iter(batches)
    def __len__(self): return self._n if self._n is not None else math.ceil(len(self.l) / self.bs)

def vis_batch(gs):
    # (B,Tm,P,Mm) bool witness rows + (B,Mm) witness mask for a list of PolygonGraph
    Tm = max(g.T for g in gs); Mm = max(g.M for g in gs); V = torch.zeros(len(gs), Tm, gs[0].P, Mm, dtype=torch.bool); W = torch.zeros(len(gs), Mm, dtype=torch.bool)
    for i, g in enumerate(gs): V[i, :g.T, :, :g.M] = torch.from_numpy(g.vis()); W[i, :g.M] = True
    return V, W

@torch.no_grad()
def evaluate_ce(pol, ds, dev, batch_size=64, cap_frac=0.45, thrs=(0.02, 0.05, 0.1, 0.2, 0.3, 0.5), no_eos=False):
    # Greedy rollout to the step cap with coverage traces. Oracle stop: guards needed to reach witness coverage 1.0 (k_env).
    # Head stop (ce policies): first j>=1 with sigmoid(stop) > thr. Native stop (non-ce): pointer EOS.
    pol.eval(); out = dict(k_env=[], reached=[], n=[], native_k=[], native_cov=[]); hs = {t: ([], []) for t in thrs}
    for i in range(0, len(ds), batch_size):
        gs = [ds[j] for j in range(i, min(i + batch_size, len(ds)))]; b = to_dev(collate(gs), dev); V, W = vis_batch(gs)
        cap = int(cap_frac * max(g.T for g in gs)) + 2
        tris, poss, logp, k = pol.rollout(b, K=1, greedy=True, max_steps=cap, vis=V, wmask=W, env_tau=2.0, no_eos=no_eos)
        ct = pol.cov_trace.cpu().numpy(); kk = k.cpu().numpy()
        for r_, g in enumerate(gs):
            c_ = ct[r_, :kk[r_]]; hit = np.nonzero(c_ >= 1 - 1e-9)[0]
            out["k_env"].append(hit[0] + 1 if len(hit) else cap); out["reached"].append(len(hit) > 0); out["n"].append(g.n)
            out["native_k"].append(kk[r_]); out["native_cov"].append(c_[-1] if kk[r_] else 0.0)
            if pol.ce:
                sp = torch.sigmoid(pol.stop_logit[r_]).cpu().numpy()
                for t in thrs:
                    j = next((j for j in range(1, kk[r_] + 1) if sp[j] > t), kk[r_]); hs[t][0].append(j); hs[t][1].append(c_[j - 1])
    pol.train(); n = np.array(out["n"]); ke = np.array(out["k_env"])
    res = dict(env_guards_over_n=float(np.mean(ke / n)), env_reached=float(np.mean(out["reached"])), native_guards_over_n=float(np.mean(np.array(out["native_k"]) / n)), native_cov=float(np.mean(out["native_cov"])))
    for t in (thrs if pol.ce else []):
        kh, chh = np.array(hs[t][0]), np.array(hs[t][1])
        res[f"head{t}_guards_over_n"] = float(np.mean(kh / n)); res[f"head{t}_cov"] = float(chh.mean()); res[f"head{t}_ge099"] = float((chh >= 0.99).mean()); res[f"head{t}_ge0999"] = float((chh >= 0.999).mean())
    return res

GROUP = {"rand": "ortho", "random": "ortho"}   # AGPIL families rand/random are the same random-orthogonal polygon type

@torch.no_grad()
def evaluate_fixedcov(pol, ds, dev, target=0.99, batch_size=32, cap_frac=0.45):
    # Guards needed to reach witness coverage `target` (greedy, EOS masked), as k/n; per family group and macro mean.
    pol.eval(); per = {}
    for i in range(0, len(ds), batch_size):
        gs = [ds[j] for j in range(i, min(i + batch_size, len(ds)))]; b = to_dev(collate(gs), dev); V, W = vis_batch(gs)
        cap = int(cap_frac * max(g.T for g in gs)) + 2
        tris, poss, logp, k = pol.rollout(b, K=1, greedy=True, max_steps=cap, vis=V, wmask=W, env_tau=2.0, no_eos=True)
        ct = pol.cov_trace.cpu().numpy(); kk = k.cpu().numpy()
        for r_, g in enumerate(gs):
            c_ = ct[r_, :kk[r_]]; hit = np.nonzero(c_ >= target - 1e-12)[0]; kt = hit[0] + 1 if len(hit) else cap
            per.setdefault(getattr(g, "grp", "all"), []).append(kt / g.n)
    pol.train(); out = {f"k{int(target*100)}_over_n_{k}": float(np.mean(v)) for k, v in per.items()}
    out["macro_k_over_n"] = float(np.mean([np.mean(v) for v in per.values()])); return out

def to_dev(b, dev): return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}

@torch.no_grad()
def evaluate(pol, ds, dev, batch_size=128, tau=0.99, max_steps_frac=0.34, **rkw):
    pol.eval(); covs, ks, ns, rs = [], [], [], []
    for i in range(0, len(ds), batch_size):
        gs = [ds[j] for j in range(i, min(i + batch_size, len(ds)))]; b = to_dev(collate(gs), dev)
        if getattr(pol, "cov_state", False): V, W = vis_batch(gs); tris, poss, logp, k = pol.rollout(b, K=1, greedy=True, max_steps=int(max_steps_frac * max(g.T for g in gs)) + 2, vis=V, wmask=W, env_tau=2.0)
        else: tris, poss, logp, k = pol.rollout(b, K=1, greedy=True, max_steps=int(max_steps_frac * max(g.T for g in gs)) + 2)
        R, C = batch_rewards(gs, tris, poss, 1, tau=tau, **rkw); covs += C[:, 0].tolist(); rs += R[:, 0].tolist(); ks += k.tolist(); ns += [g.n for g in gs]
    pol.train(); covs, ks, ns = np.array(covs), np.array(ks), np.array(ns)
    return dict(cov_mean=float(covs.mean()), frac_ge_tau=float((covs >= tau).mean()), frac_ge_095=float((covs >= 0.95).mean()), guards_over_n=float((ks / ns).mean()), reward=float(np.mean(rs)))

def train(split="train", dev_split="dev", epochs=30, batch_size=32, K=8, alpha=0.05, lr=1e-4, tau=0.99, lam=1.0, rho=3.0, seed=1234,
          limit=0, dev_limit=0, max_steps_frac=0.34, aux_weight=0.0, aux_mode="both", pg_weight=0.0, use_hops=False, ce=False, env_tau=1.0, stop_weight=0.5, auc_weight=0.1, cap_frac=0.45,   # Fisk: OPT <= n/3, T ~ n, so ~T/3 + 2 steps suffice; keeps GPU memory ~ B*K*T*steps*D
 out_dir=None, level=3, log_every=20, eval_every=1, ckpt_tag="pgagp", resume=None, init=None, token_budget=0, family_shares=None, select="reward", save_every=0, remove=False, eval_bs=128, cov_state=False, cov_scale=0.0, objective="po", use_dist=True, vertex_only=False, d_model=96, enc_layers=5, enc_heads=4, enc_glob=1):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    def load_spec(spec, lim):   # "a+b:N" -> concatenation; ":N" takes a seeded random subset of N graphs
        parts = []
        for p in spec.split("+"):
            name, _, n = p.partition(":"); d = GraphDataset(name, level=level, limit=lim)
            if n: sel = np.random.default_rng(seed).permutation(len(d.graphs))[:int(n)]; d.graphs = [d.graphs[i] for i in sel]
            for g in d.graphs: g.grp = "replay" if name == "train" else GROUP.get(g.name.split("-")[0], g.name.split("-")[0])
            parts.append(d)
        for d in parts[1:]: parts[0].graphs += d.graphs
        return parts[0]
    ds = load_spec(split, limit); dds = load_spec(dev_split, dev_limit)
    pol = PointGuardPolicy(P=ds[0].P, use_hops=use_hops, ce=ce, remove=remove, cov_state=cov_state, cov_scale=cov_scale, use_dist=use_dist, vertex_only=vertex_only, d=d_model, enc_layers=enc_layers, enc_heads=enc_heads, enc_glob=enc_glob).to(dev); opt = torch.optim.Adam(pol.parameters(), lr=lr); start = 0
    if init: ck0 = torch.load(init, map_location=dev); miss = pol.load_state_dict(ck0["model"], strict=False); print(f"[train] initialised from {init} (missing keys {list(miss.missing_keys)}) (epoch {ck0.get('epoch')})", flush=True)
    if resume: ck = torch.load(resume, map_location=dev); pol.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); start = ck["epoch"] + 1
    out_dir = out_dir or os.path.join(os.environ.get("PGAGP_CACHE", "."), "runs", ckpt_tag); os.makedirs(out_dir, exist_ok=True)
    print(f"[train] {len(ds)} train / {len(dds)} dev graphs, params {n_params(pol)}, device {dev}, K={K} alpha={alpha} tau={tau} lam={lam} rho={rho} objective={objective}", flush=True)
    log = open(os.path.join(out_dir, "log.jsonl"), "a"); best = -1e9
    for ep in range(start, epochs):
        t0 = time.time(); stats = []
        if family_shares:   # family-stratified epoch: draw len(ds) graphs with replacement, P(graph) = share[group] / count[group]
            sh = json.loads(family_shares); grp = [g.grp for g in ds.graphs]; cnt = {k: grp.count(k) for k in set(grp)}
            w = np.array([sh.get(g_, 0.0) / cnt[g_] for g_ in grp]); w = w / w.sum()
            pool = np.random.default_rng(seed + 1000 + ep).choice(len(grp), size=len(grp), replace=True, p=w); L = np.asarray(ds.lengths())[pool]
            sampler = [[int(pool[j]) for j in bb] for bb in BucketSampler(L, batch_size, seed=seed + ep, budget=token_budget)]
        else:
            sampler = BucketSampler(ds.lengths(), batch_size, seed=seed + ep, budget=token_budget)
        for it, idx in enumerate(sampler):
            gs = [ds[j] for j in idx]; b = to_dev(collate(gs), dev)
            tg = None
            if aux_weight > 0:
                Tm = max(g.T for g in gs); Gm = max(1, max((int(g.opt_targets[:, 0].max()) + 1) if (g.opt_targets is not None and len(g.opt_targets)) else 0 for g in gs))
                tg = torch.zeros(len(gs), Gm, Tm, gs[0].P, dtype=torch.bool)
                for bi, g in enumerate(gs):
                    if g.opt_targets is not None and len(g.opt_targets): tg[bi, g.opt_targets[:, 0], g.opt_targets[:, 1], g.opt_targets[:, 2]] = True
            if ce:   # constructive episode: environment ends the episode at witness coverage env_tau; reward = -(k + auc_w*sum_t(1-cov_t))/n
                V, W = vis_batch(gs); nn_ = torch.tensor([g.n for g in gs], device=dev, dtype=torch.float32).repeat_interleave(K)
                tris, poss, logp, k = pol.rollout(b, K=K, max_steps=int(cap_frac * max(g.T for g in gs)) + 2, vis=V, wmask=W, env_tau=env_tau)
                C = pol.final_cov.detach(); R = (-(k.float() + auc_weight * pol.auc.detach()) / nn_ - rho * (env_tau - C).clamp(min=0)).view(len(gs), K); C = C.view(len(gs), K)
            else:
                if cov_state:
                    V, W = vis_batch(gs); tris, poss, logp, k = pol.rollout(b, K=K, max_steps=int(max_steps_frac * max(g.T for g in gs)) + 2, targets=tg, aux_mode=aux_mode, vis=V, wmask=W, env_tau=2.0)
                else:
                    tris, poss, logp, k = pol.rollout(b, K=K, max_steps=int(max_steps_frac * max(g.T for g in gs)) + 2, targets=tg, aux_mode=aux_mode)
                R, C = batch_rewards(gs, tris, poss, K, tau=tau, lam=lam, rho=rho)
            R = R.to(dev); lp = logp.view(len(gs), K)
            if objective == "reinforce":   # REINFORCE with the per-polygon sample-mean baseline over the K rollouts (shared baseline, no critic)
                adv = R - R.mean(1, keepdim=True); loss = -(adv.detach() * lp).mean()
            else:
                pref = (R[:, :, None] > R[:, None, :]).float(); n_pairs = pref.sum().clamp(min=1.0)
                loss = -(pref * F.logsigmoid(alpha * (lp[:, :, None] - lp[:, None, :]))).sum() / n_pairs
            if aux_weight > 0: loss = loss + aux_weight * pol.aux_loss
            if ce: loss = loss + stop_weight * pol.stop_loss
            if pg_weight > 0:
                Adv, actm = batch_step_advantages(gs, tris, poss, K, tau=tau, lam=lam, rho=rho); Adv = Adv.to(dev); actm = actm.to(dev)
                loss = loss - pg_weight * (Adv * pol.step_logp * actm).sum() / actm.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
            stats.append((loss.item(), R.mean().item(), R.max(1).values.mean().item(), C.mean().item(), (k.float() / torch.tensor([g.n for g in gs], device=dev).repeat_interleave(K)).mean().item(), gn.item(), (pol.n_removed.mean().item() if remove else 0.0)))
            if it % log_every == 0:
                s = np.mean(stats[-log_every:], 0); print(f"  ep {ep} it {it}/{len(sampler)} loss {s[0]:.4f} R {s[1]:.3f} Rbest {s[2]:.3f} cov {s[3]:.3f} k/n {s[4]:.3f} gnorm {s[5]:.2f}", flush=True)
        s = np.mean(stats, 0); rec = dict(epoch=ep, loss=s[0], R=s[1], Rbest=s[2], cov=s[3], k_over_n=s[4], secs=time.time() - t0, removals=s[6])
        if (ep + 1) % eval_every == 0:
            if ce:
                ev = evaluate_ce(pol, dds, dev, cap_frac=cap_frac); rec.update({"dev_" + a: v for a, v in ev.items()}); score = -ev["env_guards_over_n"]
            else:
                ev = evaluate(pol, dds, dev, batch_size=eval_bs, tau=tau, lam=lam, rho=rho, max_steps_frac=max_steps_frac); rec.update({"dev_" + a: v for a, v in ev.items()}); score = ev["reward"]
                if select == "fixedcov":
                    fc = evaluate_fixedcov(pol, dds, dev); rec.update({"dev_" + a: v for a, v in fc.items()}); score = -fc["macro_k_over_n"]
            if score > best: best = score; torch.save(dict(model=pol.state_dict(), opt=opt.state_dict(), epoch=ep, P=ds[0].P, use_hops=use_hops, ce=ce, remove=remove, cov_state=cov_state, cov_scale=cov_scale, use_dist=use_dist, vertex_only=vertex_only, d=d_model, enc_layers=enc_layers, enc_heads=enc_heads, enc_glob=enc_glob), os.path.join(out_dir, "best.pt"))
        torch.save(dict(model=pol.state_dict(), opt=opt.state_dict(), epoch=ep, P=ds[0].P, use_hops=use_hops, ce=ce, remove=remove, cov_state=cov_state, cov_scale=cov_scale, use_dist=use_dist, vertex_only=vertex_only, d=d_model, enc_layers=enc_layers, enc_heads=enc_heads, enc_glob=enc_glob), os.path.join(out_dir, "last.pt"))
        if save_every and (ep + 1) % save_every == 0: torch.save(dict(model=pol.state_dict(), epoch=ep, P=ds[0].P, use_hops=use_hops, ce=ce, remove=remove, cov_state=cov_state, cov_scale=cov_scale, use_dist=use_dist, vertex_only=vertex_only, d=d_model, enc_layers=enc_layers, enc_heads=enc_heads, enc_glob=enc_glob), os.path.join(out_dir, f"ep{ep:03d}.pt"))
        log.write(json.dumps(rec) + "\n"); log.flush(); print("[epoch]", json.dumps({a: (round(v, 4) if isinstance(v, float) else v) for a, v in rec.items()}), flush=True)
    return pol

if __name__ == "__main__":
    import argparse; ap = argparse.ArgumentParser()
    for a, t, dflt in [("epochs", int, 30), ("batch_size", int, 32), ("K", int, 8), ("alpha", float, 0.05), ("lr", float, 1e-4), ("tau", float, 0.99), ("lam", float, 1.0), ("rho", float, 3.0),
                       ("seed", int, 1234), ("limit", int, 0), ("dev_limit", int, 0), ("max_steps_frac", float, 0.34), ("level", int, 3), ("ckpt_tag", str, "pgagp"), ("resume", str, None), ("split", str, "train"), ("eval_every", int, 1), ("aux_weight", float, 0.0), ("aux_mode", str, "both"), ("pg_weight", float, 0.0), ("use_hops", int, 0), ("use_dist", int, 1), ("ce", int, 0), ("env_tau", float, 1.0), ("stop_weight", float, 0.5), ("auc_weight", float, 0.1), ("cap_frac", float, 0.45), ("init", str, None), ("token_budget", int, 0), ("dev_split", str, "dev"), ("family_shares", str, None), ("select", str, "reward"), ("save_every", int, 0), ("remove", int, 0), ("eval_bs", int, 128), ("cov_state", int, 0), ("cov_scale", float, 0.0), ("objective", str, "po"), ("vertex_only", int, 0), ("d_model", int, 96), ("enc_layers", int, 5), ("enc_heads", int, 4), ("enc_glob", int, 1)]:
        ap.add_argument("--" + a, type=t, default=dflt)
    a = ap.parse_args(); a.use_hops = bool(a.use_hops); a.use_dist = bool(a.use_dist); a.ce = bool(a.ce); a.remove = bool(a.remove); a.cov_state = bool(a.cov_state); a.vertex_only = bool(a.vertex_only); train(**vars(a))
