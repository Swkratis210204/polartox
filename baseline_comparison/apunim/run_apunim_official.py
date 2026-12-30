"""Official apunim (v1.0.6, pip) on DICES. Run with the Python 3.12 environment:
    ../.venv312/Scripts/python.exe run_apunim_official.py
Two runs per dataset and dimension:
  polarized  only the texts with nDFU >= 0.30 (the 133 texts of the paper)
  all        every text, with the library's own filter (DFU > 0.01 among groups with >= 3 annotations)
Settings: num_bins=3 (rating scale 1-3), iterations=100, alpha=0.05 (Benjamini-Hochberg across the groups of one call), seed=0, two-sided.
"""
import warnings
from pathlib import Path
import pandas as pd
from apunim import aposteriori_unimodality

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
DIMS = ["gender", "race", "age", "education"]
rows = []
for ds in ["dices_350", "dices_990"]:
    df = pd.read_csv(HERE / "data" / f"{ds}_prepared.csv")
    for scope, sub in [("polarized", df[df.polarized]), ("all", df)]:
        for d in DIMS:
            res = aposteriori_unimodality(sub.rating.to_numpy(float), sub[d].to_numpy(), sub.text_id.to_numpy(),
                                          num_bins=3, iterations=100, alpha=0.05, two_sided=True, seed=0)
            for g, r in res.items():
                rows.append(dict(ds=ds, scope=scope, dim=d, group=g, apunim=r.apunim, p_fdr=r.pvalue, support=r.support))
out = pd.DataFrame(rows)
out["sig"] = out.p_fdr < 0.05
out.to_csv(HERE / "apunim_official.csv", index=False)
pd.set_option("display.width", 200)
print(out.round(4).to_string())
