"""Dual-graph encoder over the triangulation (triangles = nodes, shared diagonals = edges). Plain PyTorch (no PyG).

Node input: the 10 rigid-motion-invariant TriGraph features. Edge input: normalized centroid distance (invariant).
Architecture: Linear embed -> L residual message-passing blocks (edge-conditioned, sum aggregation, LayerNorm)
-> one global multi-head self-attention block per graph (padded dense attention) -> node embeddings h (N, D) and a
graph embedding g (B, D) by mean pooling. 365k parameters at D=96, L=5 (default; 420k at D=112, L=4).
"""
import torch, torch.nn as nn, torch.nn.functional as F

class MPBlock(nn.Module):
    def __init__(self, d: int, d_edge: int = 1):
        super().__init__()
        self.msg = nn.Sequential(nn.Linear(2 * d + d_edge, d), nn.ReLU(), nn.Linear(d, d))
        self.upd = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)
    def forward(self, h, edge_index, e):
        src, dst = edge_index                                    # messages flow src -> dst
        m = self.msg(torch.cat([h[dst], h[src], e], dim=-1))
        agg = torch.zeros_like(h).index_add_(0, dst, m)
        return self.norm(h + self.upd(torch.cat([h, agg], dim=-1)))

class GlobalAttention(nn.Module):
    def __init__(self, d: int, heads: int = 4):
        super().__init__(); self.attn = nn.MultiheadAttention(d, heads, batch_first=True); self.norm1 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d)); self.norm2 = nn.LayerNorm(d)
    def forward(self, h, ptr):
        H, mask = to_dense(h, ptr)                               # (B, Tmax, D), (B, Tmax) True = padding
        a, _ = self.attn(H, H, H, key_padding_mask=mask)
        H = self.norm1(H + a); H = self.norm2(H + self.ff(H))
        return H[~mask]                                          # back to (N, D) in original order

def to_dense(h, ptr):
    B = len(ptr) - 1; n = ptr[1:] - ptr[:-1]; Tmax = int(n.max())
    H = h.new_zeros(B, Tmax, h.shape[-1]); mask = torch.ones(B, Tmax, dtype=torch.bool, device=h.device)
    for b in range(B):
        H[b, : n[b]] = h[ptr[b] : ptr[b + 1]]; mask[b, : n[b]] = False
    return H, mask

class DualGraphEncoder(nn.Module):
    def __init__(self, d_in: int = 10, d: int = 96, layers: int = 5, heads: int = 4, use_global: bool = True, n_glob: int = 1):   # 365k params (= lstm_bt budget)
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(d_in, d), nn.ReLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([MPBlock(d) for _ in range(layers)])
        self.glob = GlobalAttention(d, heads) if (use_global and n_glob >= 1) else None
        self.glob_extra = nn.ModuleList([GlobalAttention(d, heads) for _ in range(max(0, n_glob - 1))] if use_global else [])   # capacity ablation: blocks beyond the first; empty by default
        self.d = d
    def forward(self, batch: dict):
        x, ei, ptr, cen = batch["x"], batch["edge_index"], batch["ptr"], batch["centroids"]
        e = (cen[ei[0]] - cen[ei[1]]).norm(dim=-1, keepdim=True)   # invariant edge feature
        h = self.embed(x)
        for blk in self.blocks: h = blk(h, ei, e)
        if self.glob is not None: h = self.glob(h, ptr)
        for blk in self.glob_extra: h = blk(h, ptr)
        g = torch.zeros(len(ptr) - 1, self.d, device=h.device).index_add_(0, batch["batch"], h) / (ptr[1:] - ptr[:-1]).unsqueeze(1).to(h.dtype)
        return h, g

def n_params(m): return sum(p.numel() for p in m.parameters())
