"""Paper-1 reward from the cached (triangle, position) visibility rows.
r = min(cov, tau) - lam * k / n - rho * max(0, tau - cov)   (cov = witness coverage fraction; k = guards; n = polygon vertices)
Defaults from the lstm_bt checkpoint: tau 0.99, lam 1.0, rho 3.0 (cap at tau)."""
import numpy as np, torch

def coverage_from_cache(graph, tris: np.ndarray, poss: np.ndarray) -> np.ndarray:
    """tris/poss: (K, L) with -1 padding -> witness coverage (K,)."""
    V = graph.vis(); K = tris.shape[0]; cov = np.zeros(K)
    for k in range(K):
        m = tris[k] >= 0
        if m.any(): cov[k] = V[tris[k][m], poss[k][m]].any(axis=0).mean()
    return cov

def reward(cov: np.ndarray, k: np.ndarray, n: int, tau: float = 0.99, lam: float = 1.0, rho: float = 3.0) -> np.ndarray:
    return np.minimum(cov, tau) - lam * k / max(1, n) - rho * np.maximum(0.0, tau - cov)

def batch_rewards(graphs, tris: torch.Tensor, poss: torch.Tensor, K: int, **kw):
    """graphs: list of B PolygonGraph; tris/poss: (B*K, L). Returns rewards (B, K) and coverage (B, K) as tensors."""
    tri = tris.cpu().numpy(); pos = poss.cpu().numpy(); R = np.zeros((len(graphs), K)); C = np.zeros((len(graphs), K))
    for b, g in enumerate(graphs):
        t, p = tri[b * K:(b + 1) * K], pos[b * K:(b + 1) * K]; cov = coverage_from_cache(g, t, p); kk = (t >= 0).sum(1)
        C[b] = cov; R[b] = reward(cov, kk, g.n, **kw)
    return torch.tensor(R, dtype=torch.float32), torch.tensor(C, dtype=torch.float32)


def step_gains(graph, tris: np.ndarray, poss: np.ndarray) -> np.ndarray:
    """(K, L) marginal witness-coverage gain of each placed guard in placement order (0 for padding/EOS steps)."""
    V = graph.vis(); K, L = tris.shape; out = np.zeros((K, L))
    for k in range(K):
        covered = np.zeros(graph.M, dtype=bool)
        for t in range(L):
            if tris[k, t] < 0: break
            row = V[tris[k, t], poss[k, t]]; out[k, t] = (row & ~covered).mean(); covered |= row
    return out

def batch_step_advantages(graphs, tris: torch.Tensor, poss: torch.Tensor, K: int, tau=0.99, lam=1.0, rho=3.0):
    """Per-step REINFORCE advantages with a K-rollout baseline: r_t = gain_t - lam/n for placed guards, terminal
    penalty -rho*max(0, tau-cov) on the last placed guard; G_t = reward-to-go; A = G - mean_K(G) per step index.
    Returns advantages (B*K, L) float32 and an active mask (B*K, L)."""
    tri = tris.cpu().numpy(); pos = poss.cpu().numpy(); BK, L = tri.shape; A = np.zeros((BK, L), np.float32); act = tri >= 0
    for b, g in enumerate(graphs):
        sl = slice(b * K, (b + 1) * K); gains = step_gains(g, tri[sl], pos[sl]); kk = act[sl].sum(1)
        r = np.where(act[sl], gains - lam / max(1, g.n), 0.0)
        cov = gains.sum(1)
        for k in range(K):
            if kk[k] > 0: r[k, kk[k] - 1] -= rho * max(0.0, tau - cov[k])
        G = np.cumsum(r[:, ::-1], axis=1)[:, ::-1]                 # reward-to-go
        m = act[sl].astype(float); base = (G * m).sum(0) / np.maximum(m.sum(0), 1)   # per-step-index mean over active rollouts
        A[sl] = (G - base[None, :]) * m
    return torch.tensor(A), torch.tensor(act)
