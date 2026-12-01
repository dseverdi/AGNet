"""Shared helpers for the paper-2 figure set (TMLR, single column, 6.75 in full width).
Run after loading the figure-style skill (apply_figure_style, panel_letter available)."""
import os, json, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from decimal import Decimal, ROUND_HALF_UP
apply_figure_style(sizes=(8, 7, 6))
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["font.family"] = "DejaVu Sans"
DATA = "data"
CORE = ["rand", "random", "randsimple", "simple", "min"]
FULLW, HALFW = 6.75, 5.5
# one colour per entity, threaded across all six figures
COL = dict(policy="#1f4e9c",      # main policy, 400 epochs (focal)
           policy200="#6fa3d8",   # same policy at 200 epochs
           plain="#b7cde6",       # policy without the hop feature
           hopfps="#e6700a", eucfps="#f0a860", reflex="#f7cf9a",
           random="#8e63b5", untrained="#8c8c8c", fisk="#5c5c5c",
           wgreedy="#1b9e77",     # greedy with visibility (full-information reference)
           tau="#b03a8c", remove="#b03a8c", covstate="#c9a227",
           stophead="#1f4e9c", oracle="black", stage5="black", opt="black",
           zero="#6fa3d8", ft="#1f4e9c")
OPT_LS = dict(color="black", lw=0.8, ls="--", zorder=0)

def rhu(v, nd=2):
    """Round-half-up to nd decimals (matches the tables; Python's format() rounds half-even on the binary value)."""
    return str(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))

def fam_of(f):
    return os.path.basename(str(f)).split("-")[0]

def load_traindev_hashes():
    sp = pd.read_csv(f"{DATA}/splits.csv")
    return set(sp.loc[sp.split.isin(["train", "dev"]), "hash"])

def clean_core(df, traindev, filecol="file"):
    """Clean core (1,819): opt_pg > 0, core family (file name before '-'), hash not in train/dev."""
    d = df.copy(); d["fam"] = d[filecol].map(fam_of)
    d = d[(d.opt_pg > 0) & (d.fam.isin(CORE)) & (~d.hash.isin(traindev))]
    assert len(d) == 1819, len(d)
    return d

def core370(df):
    d = df[(df.opt_pg > 0) & (df.fam.isin(CORE))]
    assert len(d) == 370, len(d)
    return d

def savefig(fig, stem):
    fig.savefig(stem + ".png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem + ".pdf", bbox_inches="tight", pad_inches=0.02)

def bbox_check(fig):
    """figure-style §9.1: pairs of visible text boxes that overlap, and text boxes outside the figure."""
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    texts = [(t, t.get_window_extent(r)) for t in fig.findobj(mpl.text.Text) if t.get_text().strip() and t.get_visible()]
    bad = [(a.get_text(), b.get_text()) for i, (a, ba) in enumerate(texts) for b, bb in texts[i + 1:] if ba.overlaps(bb)]
    return bad

def write_data(rows, path):
    cols = ["figure", "panel", "series", "x", "value", "n", "stat", "source_file", "source_column", "note"]
    df = pd.DataFrame(rows)
    for c in cols:
        if c not in df: df[c] = ""
    df[cols].to_csv(path, index=False)
    return df
