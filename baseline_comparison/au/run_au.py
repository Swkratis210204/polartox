"""A Posteriori Unimodality (AU, Pavlopoulos & Likas 2024) on the polarized DICES texts, against the Polarized Trees.

AU rule: a polarized text (nDFU > 0) is explained by a dimension when every group the dimension creates is
unimodal (nDFU = 0). It is a yes/no test per text and per dimension.

Three variants, because exact zero is an edge case in real annotations:
  strict    nDFU of every group == 0
  relaxed   nDFU of every group < 0.10 (theta_stop of the trees, our own relaxation, not part of AU)
  min size  as the trees: a dimension with a group below the minimum group size is not testable
All variants are reported with the same minimum group size as the trees (the 'raw' columns drop it).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import *  # noqa

OUT = Path(__file__).resolve().parent
RELAX = 0.10
rows = []     # one row per (dataset, text, dimension)
for ds in DATASETS:
    _, _, texts = polarized_texts(ds)
    for t, g, ms in texts:
        r = g.rating.to_numpy(int)
        r0 = ndfu(r)
        for d in DIMS:
            codes = pd.factorize(g[d], sort=True)[0]
            k = codes.max() + 1
            sizes = np.bincount(codes, minlength=k)
            nds = np.array([ndfu(r[codes == j]) for j in range(k)])
            testable = k >= 2 and (sizes >= ms).all()
            w = (sizes * nds).sum() / len(g)
            rows.append(dict(ds=ds, text=t, dim=d, n=len(g), root_ndfu=r0, groups=k, testable=testable,
                             max_group_ndfu=nds.max(), explained_share=1 - w / r0,
                             au_strict_raw=k >= 2 and (nds == 0).all(), au_relaxed_raw=k >= 2 and (nds < RELAX).all(),
                             au_strict=testable and (nds == 0).all(), au_relaxed=testable and (nds < RELAX).all()))
au = pd.DataFrame(rows)
au.to_csv(OUT / "au_per_text_dimension.csv", index=False)

# trees
tree_rows = []
for ds in DATASETS:
    for name, v in FORMS:
        for t, tr in trees(ds, v).items():
            root = tr.get_root()
            used = sorted({dim for _, dim, _, _, _ in tr.internal_nodes()})
            tree_rows.append(dict(ds=ds, text=t, form=name, split=not root["is_leaf"],
                                  first=root["split_dim"] if not root["is_leaf"] else None, dims=used))
tr = pd.DataFrame(tree_rows)

best = (au[au.testable].sort_values("explained_share", ascending=False)
        .groupby(["ds", "text"]).first()[["dim", "explained_share"]]
        .rename(columns={"dim": "best_dim", "explained_share": "best_share"}).reset_index())

per_text = au.groupby(["ds", "text"]).agg(
    au_strict_dims=("au_strict", "sum"), au_relaxed_dims=("au_relaxed", "sum"),
    au_strict_raw_dims=("au_strict_raw", "sum"), au_relaxed_raw_dims=("au_relaxed_raw", "sum"),
    testable_dims=("testable", "sum")).reset_index().merge(best, on=["ds", "text"], how="left")
per_text.to_csv(OUT / "au_per_text.csv", index=False)

lines = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); lines.append(s)

for lab, sel in [("DICES-350", ["dices_350"]), ("DICES-990", ["dices_990"]), ("Pooled", DATASETS)]:
    a = au[au.ds.isin(sel)]; pt = per_text[per_text.ds.isin(sel)]
    n = len(pt)
    P(f"\n=== {lab}: {n} polarized texts ===")
    P("texts with >=1 testable dimension:", int((pt.testable_dims > 0).sum()))
    for v in ["au_strict_raw_dims", "au_strict_dims", "au_relaxed_raw_dims", "au_relaxed_dims"]:
        P(f"{v:22s} texts explained by >=1 dim: {(pt[v] > 0).sum():4d} ({(pt[v] > 0).mean()*100:4.1f}%)   by >=2 dims: {(pt[v] > 1).sum():3d}")
    P("per dimension, texts explained (strict raw / strict / relaxed):")
    for d in DIMS:
        s = a[a.dim == d]
        P(f"  {d:10s} {int(s.au_strict_raw.sum()):3d} / {int(s.au_strict.sum()):3d} / {int(s.au_relaxed.sum()):3d}   (testable in {int(s.testable.sum())} texts, mean max group nDFU {s.max_group_ndfu.mean():.2f})")
    P("mean explained share of the dimension AU flags (relaxed) vs best single dimension:")
    fl = a[a.au_relaxed]
    P(f"  flagged (text,dim) pairs: {len(fl)}; their mean explained share {fl.explained_share.mean()*100:.1f}%;"
      f" best single dimension over all texts {pt.best_share.mean()*100:.1f}%")
    # agreement with the trees
    P("agreement with the trees (relaxed AU):")
    for name, _ in FORMS:
        t_ = tr[tr.ds.isin(sel) & (tr.form == name)].merge(pt[["ds", "text", "au_relaxed_dims", "best_dim"]], on=["ds", "text"])
        m = t_.merge(a[a.au_relaxed][["ds", "text", "dim"]].groupby(["ds", "text"]).dim.apply(list).rename("au_dims").reset_index(),
                     on=["ds", "text"], how="left")
        m["au_dims"] = m.au_dims.apply(lambda x: x if isinstance(x, list) else [])
        sp = m.split
        both = (sp & (m.au_relaxed_dims > 0)).sum(); only_tree = (sp & (m.au_relaxed_dims == 0)).sum()
        only_au = (~sp & (m.au_relaxed_dims > 0)).sum(); neither = (~sp & (m.au_relaxed_dims == 0)).sum()
        first_in = np.mean([f in d for f, d, s in zip(m["first"], m.au_dims, sp) if s and d]) if (sp & (m.au_relaxed_dims > 0)).any() else float("nan")
        multi = (m.dims.apply(len) > 1).sum()
        P(f"  {name:5s} tree splits & AU flags: {both:3d} | tree splits, AU nothing: {only_tree:3d} | AU flags, tree unsplit: {only_au:3d} | neither: {neither:3d}"
          f" | first split among AU dims: {first_in*100:.0f}% | trees with >1 dimension: {multi}")

open(OUT / "au_results.txt", "w", encoding="utf8").write("\n".join(lines))

# How far is AU from firing? For each text, the lowest over dimensions of the highest group nDFU:
# AU with tolerance tau fires on a text exactly when this number is below tau.
P("\n=== AU tolerance sweep (pooled, min group size as the trees) ===")
need = au[au.testable].groupby(["ds", "text"]).max_group_ndfu.min()
P("lowest over dimensions of the highest group nDFU, per text: min %.2f, quartiles %s, max %.2f" % (
    need.min(), np.round(need.quantile([.25, .5, .75]).values, 2).tolist(), need.max()))
for tau in [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60]:
    P(f"  tolerance {tau:.2f}: AU explains {(need < tau).sum():3d} of {len(need)} texts ({(need < tau).mean()*100:4.1f}%)")
open(OUT / "au_results.txt", "w", encoding="utf8").write("\n".join(lines))
