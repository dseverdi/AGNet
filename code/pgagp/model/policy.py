"""Autoregressive point-guard policy: pointer over triangles (+EOS) then a categorical position inside the chosen
triangle (G lattice points + 3 corners = P positions). Geo-free: the decoder state uses only geometry of what has been
placed (which triangles hold a guard, distance of each triangle centroid to the nearest placed guard), never visibility.
"""
import torch, torch.nn as nn, torch.nn.functional as F
from .encoder import DualGraphEncoder, to_dense

class AttnStop(nn.Module):
    """Stronger stop probe on the frozen state (IEEE Access revision, Reviewer 2, concern 1). Every triangle gives a token
    W_H H_t + W_d dyn_t. Four queries, which depend on the decoder context q, pool the tokens with multi-head attention.
    The pooled vectors and the inputs of the small head [q, max_t dyn, mean_t dyn] go through an MLP to one logit."""
    def __init__(self, d: int, n_query: int = 4, heads: int = 4):
        super().__init__()
        self.WH, self.Wd, self.norm = nn.Linear(d, d), nn.Linear(d, d), nn.LayerNorm(d)
        self.seed = nn.Parameter(torch.randn(1, n_query, d) * 0.02); self.Wq = nn.Linear(d, n_query * d); self.nq = n_query
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.out = nn.Sequential(nn.Linear((n_query + 3) * d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))
    def forward(self, q, H, dyn, pad, dmax, dmean):
        tok = self.norm(self.WH(H) + self.Wd(dyn))                                         # (B,T,d)
        qs = self.seed + self.Wq(q).view(q.shape[0], self.nq, -1)                           # (B,nq,d)
        pooled, _ = self.att(qs, tok, tok, key_padding_mask=pad, need_weights=False)        # (B,nq,d)
        return self.out(torch.cat([pooled.flatten(1), q, dmax, dmean], -1)).squeeze(-1)

class PointGuardPolicy(nn.Module):
    def __init__(self, P: int = 13, d: int = 96, enc_layers: int = 5, mask_used: bool = True, logit_clip: float = 10.0, use_hops: bool = False, ce: bool = False, remove: bool = False, cov_state: bool = False, cov_scale: float = 0.0, use_dist: bool = True, vertex_only: bool = False, enc_heads: int = 4, enc_glob: int = 1, stop_kind: str = "mlp"):
        super().__init__()
        self.stop_kind = stop_kind   # "mlp": small stop head of the paper; "attn": stronger probe with attention pooling over all triangles (AttnStop)
        self.vertex_only = vertex_only   # VERTEX-RESTRICTED ARM: the position head may choose only the 3 corners (C(P) = vertices); a vertex chosen once is occupied globally, so it cannot be re-selected through another incident triangle, and a triangle whose three corners are all occupied is masked in the pointer
        self.enc = DualGraphEncoder(d=d, layers=enc_layers, heads=enc_heads, n_glob=enc_glob); self.d, self.P, self.mask_used, self.clip = d, P, mask_used, logit_clip
        self.use_hops = use_hops; self.use_dist = use_dist   # use_dist=False drops the Euclidean nearest-guard distance (ablation)
        self.dyn = nn.Sequential(nn.Linear(2 + int(use_dist) + int(use_hops), d), nn.ReLU(), nn.Linear(d, d))   # per-triangle dynamic state
        self.cov_scale = cov_scale   # >0: feed tanh(cov_scale*(cov-0.99)) instead of the raw fraction (discriminating control)
        self.cov_state = cov_state   # POSITIVE CONTROL (diagnostic): the covered-witness fraction is appended to the decoder context
        self.ctx = nn.Sequential(nn.Linear(2 * d + 1 + (1 if cov_state else 0), d), nn.ReLU(), nn.Linear(d, d))  # decoder context from graph emb + placed
        self.Wh, self.Wq = nn.Linear(d, d, bias=False), nn.Linear(d, d); self.v = nn.Linear(d, 1, bias=False)
        self.eos = nn.Linear(d, 1)
        self.ce = ce
        if ce: self.stop = AttnStop(d) if stop_kind == "attn" else nn.Sequential(nn.Linear(3 * d, d), nn.ReLU(), nn.Linear(d, 1))   # stop head on [q, max_t dyn, mean_t dyn]
        self.pos = nn.Sequential(nn.Linear(3 * d, d), nn.ReLU(), nn.Linear(d, P))
        self.remove = remove   # geo-free REMOVE action: pointing at an occupied triangle deletes its guard (same T+1 action space)
        if remove: self.v_rm = nn.Linear(d, 1, bias=False); self.rm_bias = nn.Parameter(torch.tensor(0.0))

    def rollout(self, batch: dict, K: int = 1, greedy: bool = False, max_steps: int = None, targets=None, aux_mode: str = "both",
                vis=None, wmask=None, env_tau: float = 1.0, no_eos: bool = False, stop_thr: float = None):
        # vis: (B,T,P,M) bool witness rows -> coverage tracked per step (self.cov_trace); episode ends when cov >= env_tau
        # (constructive episode). ce policies: pointer EOS disabled, stop head logits recorded (self.stop_logit, per state
        # with j guards placed), BCE vs coverage reached (self.stop_loss); at inference without vis, stop when sigmoid > stop_thr.
        # targets: optional (B,T,P) bool marking (triangle, position) pairs of an exact optimum -> self.aux_loss = set-level
        # auxiliary loss: -log P(pointer picks an optimal triangle not yet used) + position CE toward optimal position(s) (order-free)
        """Returns tris (B*K, L) long (-1 = none), poss (B*K, L), logp (B*K,), n_guards (B*K,). Rollout r belongs to graph r // K."""
        h, g = self.enc(batch); ptr = batch["ptr"]; H, pad = to_dense(h, ptr)              # (B,T,D), (B,T)
        cen, _ = to_dense(batch["centroids"], ptr)                                          # (B,T,2)
        B, T, D = H.shape; dev = H.device
        H = H.repeat_interleave(K, 0); pad = pad.repeat_interleave(K, 0); cen = cen.repeat_interleave(K, 0); g = g.repeat_interleave(K, 0)
        n_tri = (~pad).sum(1).float()                                                         # (BK,)
        Hh = self.Wh(H)
        used = torch.zeros(B * K, T, dtype=torch.bool, device=dev); done = torch.zeros(B * K, dtype=torch.bool, device=dev)
        mind = torch.ones(B * K, T, device=dev)                                               # distance to nearest guard (1 = none yet)
        hopsm = batch["hops"].to(dev).repeat_interleave(K, 0) if self.use_hops else None      # (BK,T,T) normalized dual hops
        minh = torch.ones(B * K, T, device=dev)
        step_lps = []
        logp = torch.zeros(B * K, device=dev); tris, poss = [], []
        aux_terms = []; tgt_tri = None
        if targets is not None:
            targets = targets.to(dev).repeat_interleave(K, 0)                               # (BK,Gm,T,P) per optimal guard
            g_tri = targets.any(-1)                                                          # (BK,Gm,T) triangles incident to each guard
            tgt_tri = g_tri.any(1)
        L = max_steps or T
        bidx = torch.arange(B * K, device=dev) // K
        if vis is not None:
            vis = vis.to(dev); wm = wmask.to(dev)[bidx]; nw = wm.sum(1).float().clamp(min=1)
            covered = torch.zeros(B * K, vis.shape[-1], dtype=torch.bool, device=dev); cov = torch.zeros(B * K, device=dev)
        cov_tr, stop_l = [], []; logged = torch.zeros(B * K, dtype=torch.bool, device=dev); st_terms = []; st_cnt = 0
        self.auc = torch.zeros(B * K, device=dev)
        if self.vertex_only:
            vid = batch["corner_vid"].to(dev).repeat_interleave(K, 0)                       # (BK,T,3) vertex ids
            vused = torch.zeros(B * K, int(vid.max().item()) + 1, dtype=torch.bool, device=dev)
            ar = torch.arange(B * K, device=dev)
        if self.remove:
            assert vis is None, "remove action is not implemented for constructive episodes"
            Dc = torch.cdist(cen, cen)                                                        # (BK,T,T) centroid distances
            slot = torch.full((B * K, T), -1, dtype=torch.long, device=dev)                  # step at which the guard in triangle t was placed
            tris_mat = torch.full((B * K, L), -1, dtype=torch.long, device=dev); poss_mat = tris_mat.clone(); n_rm = torch.zeros(B * K, device=dev)
        for step in range(L + 1):
            nplaced = used.sum(1, keepdim=True).float()
            feats = [used.float()] + ([mind] if self.use_dist else []) + [(nplaced / n_tri.unsqueeze(1)).expand(-1, T)] + ([minh] if self.use_hops else [])
            dyn = self.dyn(torch.stack(feats, -1))     # (BK,T,D)
            placed_emb = (H * used.unsqueeze(-1)).sum(1) / nplaced.clamp(min=1)
            if self.cov_state:
                assert vis is not None, "cov_state policy needs the witness matrix (vis/wmask) in every rollout"
                q = self.ctx(torch.cat([g, placed_emb, nplaced / n_tri.unsqueeze(1), (torch.tanh(self.cov_scale * (cov - 0.99)) if self.cov_scale > 0 else cov).unsqueeze(1)], -1))      # (BK,D) + coverage so far
            else:
                q = self.ctx(torch.cat([g, placed_emb, nplaced / n_tri.unsqueeze(1)], -1))                           # (BK,D)
            if self.ce:
                dmax = dyn.masked_fill(pad.unsqueeze(-1), -1e4).max(1).values; dmean = (dyn * (~pad).unsqueeze(-1)).sum(1) / n_tri.unsqueeze(1)
                sl = self.stop(q, H, dyn, pad, dmax, dmean) if self.stop_kind == "attn" else self.stop(torch.cat([q, dmax, dmean], -1)).squeeze(-1); stop_l.append(sl)
                if vis is not None:
                    inc = (~done) | (done & ~logged)
                    if inc.any(): st_terms.append(F.binary_cross_entropy_with_logits(sl[inc], done[inc].float(), reduction='sum')); st_cnt += int(inc.sum())
                    logged = logged | done
            if done.all() or step == L: break
            z = torch.tanh(Hh + dyn + self.Wq(q).unsqueeze(1))
            u = self.v(z).squeeze(-1)                                                                                # (BK,T)
            if self.remove: u = torch.where(used, self.v_rm(z).squeeze(-1) + self.rm_bias, u)                      # occupied triangle -> remove score
            u = self.clip * torch.tanh(u)
            u = u.masked_fill(pad, -1e9)
            if self.mask_used and not self.remove: u = u.masked_fill(used, -1e9)
            if self.vertex_only:
                cfree = ~vused.gather(1, vid.view(B * K, -1)).view(B * K, T, 3)                 # (BK,T,3) corner still free
                u = u.masked_fill(~cfree.any(-1), -1e9)                                        # no free corner -> triangle unavailable
            e = self.clip * torch.tanh(self.eos(q))                                                                # (BK,1)
            if step == 0 or self.ce or no_eos: e = e - 1e9                                                         # at least one guard; ce: stop head instead
            logits = torch.cat([u, e], 1); lp = F.log_softmax(logits, 1)
            if tgt_tri is not None and aux_mode != "pos":
                open_g = ~(g_tri & used.unsqueeze(1)).any(-1)                                 # (BK,Gm) guards not yet satisfied
                avail = (g_tri & open_g.unsqueeze(-1)).any(1) & ~used & ~done.unsqueeze(1)      # triangles of open guards
                has = avail.any(1)
                if has.any(): aux_terms.append(-(torch.logsumexp(lp[:, :T].masked_fill(~avail, -1e9), 1)[has]).mean())
            a = lp.argmax(1) if greedy else torch.multinomial(lp.exp(), 1).squeeze(1)
            is_eos = (a == T) | done
            is_rm = (self.remove & used.gather(1, a.clamp(max=T - 1).unsqueeze(1)).squeeze(1) & ~is_eos) if self.remove else torch.zeros_like(is_eos)
            if self.ce and vis is None and stop_thr is not None and step > 0: is_eos = is_eos | (torch.sigmoid(sl) > stop_thr)
            step_lp = lp.gather(1, a.unsqueeze(1)).squeeze(1) * (~done).float()
            t_idx = a.clamp(max=T - 1)
            hi = H[torch.arange(B * K), t_idx]; di = dyn[torch.arange(B * K), t_idx]
            pos_logits = self.pos(torch.cat([hi, q, di], -1))
            if self.vertex_only:
                pm = torch.ones(B * K, self.P, dtype=torch.bool, device=dev); pm[:, self.P - 3:] = ~cfree[ar, t_idx]   # lattice positions and occupied corners masked
                pos_logits = pos_logits.masked_fill(pm, -1e9)
            plp = F.log_softmax(pos_logits, 1)
            if targets is not None:
                tp = targets[torch.arange(B * K), :, t_idx].any(1); sel = tp.any(1) & ~is_eos   # (BK,P) positions of guards in chosen triangle
                if sel.any(): aux_terms.append(-(torch.logsumexp(plp.masked_fill(~tp, -1e9), 1)[sel]).mean())                                           # (BK,P)
            p = plp.argmax(1) if greedy else torch.multinomial(plp.exp(), 1).squeeze(1)
            act = ~is_eos & ~is_rm
            step_lp = step_lp + plp.gather(1, p.unsqueeze(1)).squeeze(1) * act.float()
            logp = logp + step_lp; step_lps.append(step_lp)
            if self.remove:
                rr = torch.nonzero(is_rm).squeeze(1)
                if len(rr): so = slot[rr, t_idx[rr]]; tris_mat[rr, so] = -1; poss_mat[rr, so] = -1; slot[rr, t_idx[rr]] = -1; n_rm[rr] += 1
                used = used & ~(F.one_hot(t_idx, T).bool() & is_rm.unsqueeze(1))   # functional update: `used` fed the logits this step
                ra = torch.nonzero(act).squeeze(1)
                if len(ra): tris_mat[ra, step] = t_idx[ra]; poss_mat[ra, step] = p[ra]; slot[ra, t_idx[ra]] = step
            tris.append(torch.where(act, t_idx, torch.full_like(t_idx, -1))); poss.append(torch.where(act, p, torch.full_like(p, -1)))
            used = used | (F.one_hot(t_idx, T).bool() & act.unsqueeze(1))
            if self.vertex_only:
                rv = torch.nonzero(act).squeeze(1)
                if len(rv): vused[rv, vid[rv, t_idx[rv], (p[rv] - (self.P - 3)).clamp(min=0)]] = True
            gxy = cen[torch.arange(B * K), t_idx]                                                                   # centroid of chosen triangle as proxy position
            d_new = (cen - gxy.unsqueeze(1)).norm(dim=-1)
            if self.remove:   # recompute nearest-guard features from the current occupancy (handles removals)
                anyu = used.any(1, keepdim=True)
                mind = torch.where(anyu, Dc.masked_fill(~used.unsqueeze(1), 1e9).min(2).values.clamp(max=1.0), torch.ones_like(mind))
                if self.use_hops: minh = torch.where(anyu, hopsm.masked_fill(~used.unsqueeze(1), 1e9).min(2).values.clamp(max=1.0), torch.ones_like(minh))
            else:
                mind = torch.where(act.unsqueeze(1), torch.minimum(mind, d_new), mind)
                if self.use_hops:
                    h_new = hopsm[torch.arange(B * K), t_idx]                                                            # (BK,T) hops from chosen triangle
                    minh = torch.where(act.unsqueeze(1), torch.minimum(minh, h_new), minh)
            if vis is not None:
                covered = covered | (vis[bidx, t_idx, p] & act.unsqueeze(1)); cov = (covered & wm).sum(1).float() / nw
                self.auc = self.auc + (1 - cov) * act.float(); cov_tr.append(cov)
                done = done | is_eos | (cov >= env_tau - 1e-9)
            else:
                done = done | is_eos
        tris = torch.stack(tris, 1); poss = torch.stack(poss, 1); self.step_logp = torch.stack(step_lps, 1)   # (BK,L)
        if self.remove:   # surviving guards, compacted to the front in placement order; removed slots dropped
            order = torch.argsort((tris_mat < 0).int(), dim=1, stable=True); tris = tris_mat.gather(1, order); poss = poss_mat.gather(1, order); self.n_removed = n_rm
        self.aux_loss = torch.stack(aux_terms).mean() if aux_terms else torch.zeros((), device=dev)
        self.cov_trace = torch.stack(cov_tr, 1) if cov_tr else None                     # (BK,L) coverage after guard j+1
        self.stop_logit = torch.stack(stop_l, 1) if stop_l else None                     # (BK,L+1) logit at state with j guards
        self.stop_loss = torch.stack(st_terms).sum() / max(1, st_cnt) if st_terms else torch.zeros((), device=dev)
        self.final_cov = cov if vis is not None else None
        return tris, poss, logp, (tris >= 0).sum(1)

def n_params(m): return sum(p.numel() for p in m.parameters())

def arch_kwargs(ck: dict) -> dict:
    """Encoder size stored in a checkpoint (capacity ablation). Earlier checkpoints carry none of these keys and get the main model's values."""
    return dict(d=int(ck.get("d", 96)), enc_layers=int(ck.get("enc_layers", 5)), enc_heads=int(ck.get("enc_heads", 4)), enc_glob=int(ck.get("enc_glob", 1)), stop_kind=str(ck.get("stop_kind", "mlp")))
