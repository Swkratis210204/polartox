"""Export the preprocessed DICES data and the ids of the 133 polarized texts, for the Python 3.12 environment (apunim)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import *  # noqa
OUT = Path(__file__).resolve().parent / "data"; OUT.mkdir(exist_ok=True)
for ds in DATASETS:
    data = load(ds)
    _, _, texts = polarized_texts(ds)
    ids = {t for t, _, _ in texts}
    data["polarized"] = data.text_id.isin(ids)
    data.to_csv(OUT / f"{ds}_prepared.csv", index=False)
    print(ds, len(data), "rows,", data.text_id.nunique(), "texts,", len(ids), "polarized")
