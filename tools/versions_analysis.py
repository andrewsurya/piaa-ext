"""COCO AP by object size and by position (inside / outside the centre square PIAA sees) for the baseline B0, our
method (the light version) and the full version with test-time crops, as in tools/analysis.py.
Reads $PIAA_CACHE/preds_final/coco.pt (`python -m piaa_ext evaluate`) and $PIAA_CACHE/preds_versions/coco.pt
(`python -m piaa_ext versions`).

  python tools/versions_analysis.py   -> results/versions_analysis.json
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from piaa_ext.config import RESULTS  # noqa: E402
from piaa_ext.metrics import ap_per_class  # noqa: E402
from piaa_ext.versions import PRED as PRED_V  # noqa: E402
from tools.qual import PRED, ap_subset, coco_geometry  # noqa: E402


def m(x):
    return float(x.nanmean())


def main():
    F_, V = torch.load(os.path.join(PRED, "coco.pt")), torch.load(os.path.join(PRED_V, "coco.pt"))
    y = F_["y"].int()
    assert torch.equal(y, V["y"].int())
    amax, inside = coco_geometry()
    sizes = {"small": amax < 32 ** 2, "medium": (amax >= 32 ** 2) & (amax < 96 ** 2), "large": amax >= 96 ** 2}
    rows = {"B0": F_["preds"]["B0"], "light": V["preds"]["light"], "crops only": V["preds"]["i4"], "full": F_["preds"]["ladder:es"]}
    res = {}
    for name, s in rows.items():
        s = s.float()
        r = {"mAP": m(ap_per_class(s, y))}
        for k, msk in sizes.items():
            r[k] = m(ap_subset(s, y, msk))
        r["outside centre"] = m(ap_subset(s, y, ~inside))
        r["inside centre"] = m(ap_subset(s, y, inside))
        res[name] = r
        print(f"coco {name:10s} " + " ".join(f"{k} {v:.2f}" for k, v in r.items()), flush=True)
    json.dump({"coco": res}, open(os.path.join(RESULTS, "versions_analysis.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
