"""apunim (Tsirmpas & Pavlopoulos 2026), reimplemented from the paper, on the polarized DICES texts, against the Polarized Trees.

The official library needs Python >= 3.12 and could not be installed here (3.11), so this follows Section 3 and
Algorithm 1 of the paper. It is the same quantity, but treat it as a reimplementation.

For every dimension and group theta:
  filter       items with nDFU > alpha (alpha = 0.30, the paper's theta_filter) and more than one group in the dimension;
               an item only counts for theta when theta has at least the trees' minimum group size
  observed     P_obs(theta) = mean over items of nDFU(annotations of theta)
  apriori      P_apr(theta) = mean over items and t random partitions of nDFU(random block with theta's size)
  apunim       (P_apr - P_obs) / (1 - P_apr)
  p-value      one-sample Student t-test of the t pseudo-apunim values (one per random partition) against the observed one

Sign: the paper's Eq. 4 prints (P_obs - P_apr)/(1 - P_apr), but its reading (apunim > 0 when the group is calmer than
chance, so the polarization sits between groups) matches the opposite sign. We use the reading: positive = polarization
attributed to the group. Eq. 4 literally is minus this number.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import *  # noqa
from scipy import stats

OUT = Path(__file__).resolve().parent
T = 100
rng = np.random.default_rng(0)
lines = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); lines.append(s)

res = []
for ds in DATASETS:
    _, _, texts = polarized_texts(ds)
    for d in DIMS:
        items = []                 # (ratings, codes, sizes) of items with > 1 group
        for t, g, ms in texts:
            codes = pd.factorize(g[d], sort=True)[0]; k = codes.max() + 1
            if k > 1:
                items.append((g.rating.to_numpy(int), codes, np.bincount(codes, minlength=k), ms, pd.factorize(g[d], sort=True)[1]))
        values = sorted({v for it in items for v in it[4]})
        for v in values:
            obs, apr, rnd = [], [], []
            for r, codes, sizes, ms, uniq in items:
                if v not in set(uniq):
                    continue
                j = list(uniq).index(v)
                if sizes[j] < ms:
                    continue
                obs.append(ndfu(r[codes == j]))
                draws = [ndfu(rng.choice(r, size=sizes[j], replace=False)) for _ in range(T)]
                apr.append(np.mean(draws)); rnd.append(draws)
            if len(obs) < 3:
                continue
            Pobs, Papr = np.mean(obs), np.mean(apr)
            rnd = np.array(rnd)                        # items x T
            pseudo = (Papr - rnd.mean(axis=0)) / (1 - Papr)   # one pseudo-apunim per random partition
            ap = (Papr - Pobs) / (1 - Papr)
            p = stats.ttest_1samp(pseudo, ap).pvalue
            res.append(dict(ds=ds, dim=d, group=v, items=len(obs), P_obs=Pobs, P_apr=Papr, apunim=ap, p=p))
res = pd.DataFrame(res)
res["sig_05"] = res.p < 0.05
res["sig_bonf"] = res.p < 0.05 / res.groupby("ds").p.transform("size")
res.to_csv(OUT / "apunim_groups.csv", index=False)

# tree side: how often a group appears on a path of a tree, and how often a dimension is split on / is first
rows = []
for ds in DATASETS:
    for name, v in FORMS:
        trs = trees(ds, v)
        for t, tr in trs.items():
            root = tr.get_root()
            seen = set()
            for l in tr.get_leaves():
                for dim, val in l["path"]:
                    seen.add((dim, val))
            used = {dim for _, dim, _, _, _ in tr.internal_nodes()}
            for d in DIMS:
                rows.append(dict(ds=ds, form=name, text=t, dim=d, used=d in used,
                                 first=(not root["is_leaf"]) and root["split_dim"] == d))
            for dim, val in seen:
                rows.append(dict(ds=ds, form=name, text=t, dim=dim, group=val, in_tree=True))
tr = pd.DataFrame(rows)
tr.to_csv(OUT / "tree_usage.csv", index=False)

dimu = (tr[tr.used.notna()].groupby(["ds", "form", "dim"]).agg(used=("used", "mean"), first=("first", "mean")).reset_index())
grp = (tr[tr.group.notna()].groupby(["ds", "form", "dim", "group"]).size().rename("trees_with_group").reset_index())
ntexts = {ds: len(polarized_texts(ds)[2]) for ds in DATASETS}

for ds in DATASETS:
    P(f"\n=== {ds}: {ntexts[ds]} polarized texts ===")
    r = res[res.ds == ds]
    P(f"groups tested: {len(r)}; significant at 0.05: {int(r.sig_05.sum())}; Bonferroni: {int(r.sig_bonf.sum())}; "
      f"positive and significant: {int(((r.apunim > 0) & r.sig_05).sum())}")
    P("per dimension: mean apunim over its groups, #groups significant (+ / -), share of trees (PEGmin, PEGharm) splitting on it, as first split (PEGharm)")
    for d in DIMS:
        s = r[r.dim == d]; u = dimu[(dimu.ds == ds) & (dimu.dim == d)].set_index("form")
        P(f"  {d:10s} apunim {s.apunim.mean():+.3f} | sig +{int(((s.apunim>0)&s.sig_05).sum())} -{int(((s.apunim<0)&s.sig_05).sum())} of {len(s)} |"
          f" used {u.loc['min','used']*100:3.0f}% / {u.loc['harm','used']*100:3.0f}% | first {u.loc['harm','first']*100:3.0f}%")
    P("top groups by apunim (significant):")
    for _, x in r[r.sig_05].sort_values("apunim", ascending=False).head(6).iterrows():
        P(f"  {x.dim}={x.group}: apunim {x.apunim:+.3f} p={x.p:.3g} over {x['items']} items")
    P("rank agreement between apunim of a group and how often the trees put that group on a path (Spearman):")
    m = r.merge(grp, on=["ds", "dim", "group"], how="left").fillna({"trees_with_group": 0})
    for name, _ in FORMS:
        mm = m[m.form == name]
        if len(mm) > 3:
            rho, pv = stats.spearmanr(mm.apunim, mm.trees_with_group)
            P(f"  PEG{name:5s} rho {rho:+.2f} (p={pv:.2g}, {len(mm)} groups)")
    P("groups that are significant in apunim but rare in the trees (PEGharm, < 10% of texts) and the reverse:")
    mm = m[m.form == "harm"]
    a = mm[mm.sig_05 & (mm.apunim > 0) & (mm.trees_with_group < 0.10 * ntexts[ds])]
    b = mm[(~mm.sig_05 | (mm.apunim <= 0)) & (mm.trees_with_group >= 0.50 * ntexts[ds])]
    P("  apunim yes, tree rare:", [f"{x.dim}={x.group}" for _, x in a.iterrows()])
    P("  tree common (>=50% of texts), apunim no/neg:", [f"{x.dim}={x.group}" for _, x in b.iterrows()])

open(OUT / "apunim_results.txt", "w", encoding="utf8").write("\n".join(lines))
