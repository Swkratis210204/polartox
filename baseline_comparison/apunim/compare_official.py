"""Official apunim output (apunim_official.csv) against how the trees use the same dimensions and groups (tree_usage.csv).
Only reads files; the apunim numbers are the library's."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
H = Path(__file__).resolve().parent
ap = pd.read_csv(H / "apunim_official.csv"); ap = ap[ap.scope == "polarized"]
tr = pd.read_csv(H / "tree_usage.csv")
N = {"dices_350": 28, "dices_990": 105}
lines = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); lines.append(s)
grp = tr[tr.group.notna()].groupby(["ds", "form", "dim", "group"]).size().rename("n").reset_index()
dim = tr[tr["used"].notna()].groupby(["ds", "form", "dim"]).agg(used=("used", "mean"), first=("first", "mean")).reset_index()
for ds in N:
    a = ap[ap.ds == ds]
    P(f"\n=== {ds}: official apunim on the {N[ds]} polarized texts ===")
    P(f"groups {len(a)}; significant (FDR 0.05) {int(a.sig.sum())}; positive & significant {int(((a.apunim>0)&a.sig).sum())}; negative & significant {int(((a.apunim<0)&a.sig).sum())}")
    P("dimension: mean |apunim| over groups | # significant groups | share of trees splitting on it (PEGmin / PEGharm) | PEGharm first split")
    for d in ["gender", "race", "age", "education"]:
        s = a[a["dim"] == d]; u = dim[(dim.ds == ds) & (dim["dim"] == d)].set_index("form")
        P(f"  {d:10s} {s.apunim.abs().mean():.3f} | {int(s.sig.sum())} of {len(s)} | {u.loc['min','used']*100:3.0f}% / {u.loc['harm','used']*100:3.0f}% | {u.loc['harm','first']*100:3.0f}%")
    P("groups by apunim (library):")
    for _, x in a.sort_values("apunim", ascending=False).iterrows():
        g = grp[(grp.ds == ds) & (grp.form == "harm") & (grp["dim"] == x["dim"]) & (grp.group == x.group)]
        n = int(g.n.iloc[0]) if len(g) else 0
        P(f"  {x['dim']}={x.group:20s} apunim {x.apunim:+.3f} p_fdr {x.p_fdr:.4f} {'*' if x.sig else ' '} | PEGharm trees with the group on a path: {n}/{N[ds]}")
    P("Spearman of apunim with the number of trees whose paths contain the group:")
    for f in ["min", "mean", "max", "wavg", "harm"]:
        m = a.merge(grp[(grp.ds == ds) & (grp.form == f)], left_on=["dim", "group"], right_on=["dim", "group"], how="left").fillna({"n": 0})
        rho = stats.spearmanr(m.apunim, m.n)
        P(f"  PEG{f:5s} rho {rho.statistic:+.2f} (p={rho.pvalue:.2f}, {len(m)} groups)" if m.n.nunique() > 1 else f"  PEG{f:5s} undefined (every group appears in the same number of trees)")
al = ap.copy()
P("\nSign agreement between datasets for the same group (library, polarized texts):")
w = al.pivot_table(index=["dim", "group"], columns="ds", values="apunim")
w["same_sign"] = np.sign(w.dices_350) == np.sign(w.dices_990)
P(w.round(3).to_string()); P("same sign for", int(w.same_sign.sum()), "of", len(w), "groups")
open(H / "apunim_official_comparison.txt", "w", encoding="utf8").write("\n".join(lines))
