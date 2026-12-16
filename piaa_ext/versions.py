"""The light version (our method) and each improvement on its own, with the same data, search and protocol as
`evaluate`: every choice made on training labels, test evaluated once, 95% paired-bootstrap CIs.

Improvement groups (evaluate.GROUPS):
  1 which patches        bank
  2 whole-image score    text, ens, head               (SigLIP2 global view only)
  3 the other images     xi, es
  C test-time crops      views, full, local            (optional extension: the full version)
Variants, each selected from the baseline B0 like evaluate's "alone" rows:
  i1, i2, i3, i4   one group on its own (i4 = the crops)
  light            1 + 2 + 3, no crops anywhere (no grid crops, no local [CLS], no local SigLIP2 views)
  light_sig        light with the [CLS] ensemble fixed to SigLIP2 alone          (ours: one configuration, 1.4x PIAA)
  i2_sig           improvement 2 alone with the ensemble fixed to SigLIP2 alone
  light_all3       light with the [CLS] ensemble fixed to B/16, CLIP-L/14, EVA02-L and SigLIP2 equally
                   (light chooses its ensemble weights on train: SigLIP2 alone on VOC/COCO, all equally on NUS-WIDE)
Compared with B0 and with the full version (the ladder's last row, $PIAA_CACHE/preds_final/<ds>.pt from `evaluate`).
The light version only uses view 0 of the crop cache, i.e. PIAA's single 224 px centre view.
"full" is recomputed from the saved fp16 predictions (and used for the paired CIs); "full_report" is the fp32 value in
results/final_report.json (they differ by at most 0.05 mAP).

  python -m piaa_ext versions --dataset voc07 voc12 coco nus [--variants light_sig light_all3]
      -> results/versions.json, $PIAA_CACHE/preds_versions/<ds>.pt
"""
import json
import os

import torch

from . import evaluate as ev
from .config import CACHE, RESULTS
from .metrics import mAP

PRED = os.path.join(CACHE, "preds_versions")
LIGHT = {"text", "bank", "ens", "head", "xi", "es"}
VARIANTS = {"i1": ({"bank"}, True), "i2": ({"text", "ens", "head"}, True), "i3": ({"xi", "es"}, True),
            "i4": ({"views", "full", "local"}, False), "light": (LIGHT, True)}
FIXED = {"light_sig": (LIGHT, True, (0, 0, 0, 1)), "light_all3": (LIGHT, True, (0.25, 0.25, 0.25, 0.25)),
         "i2_sig": ({"text", "ens", "head"}, True, (0, 0, 0, 1))}


def search_fixed(D, unl, start, w4):
    """Search with the [CLS] ensemble forced on and its weights (B/16, L/14, EVA02, SigLIP2) fixed to w4."""
    w0, ax = ev.W4, ev.axis_options

    def forced(D_, unlocked):
        o = ax(D_, unlocked)
        o["ens"] = [True]
        return o
    ev.W4, ev.axis_options = [w4], forced
    try:
        return ev.Search(D).run(unl, start)
    finally:
        ev.W4, ev.axis_options = w0, ax


@torch.no_grad()
def run(ds, names=None):
    D = ev.Data(ds)
    y = D.Y["test"]
    nb = 1000 if y.shape[0] < 10000 else 200
    b0c = {a: v[0] for a, v in ev.axis_options(D, set()).items()}
    Zb0, _, _ = ev.Search(D).run(set(), b0c)
    Zf = torch.load(os.path.join(ev.PRED, f"{ds}.pt"))["preds"]["ladder:es"].cuda().float()
    res = dict(B0=mAP(Zb0["test"], y), full=mAP(Zf, y))
    rep = os.path.join(RESULTS, "final_report.json")
    if os.path.exists(rep):
        res["full_report"] = json.load(open(rep))[ds]["ladder"]["es"]["test"]
    preds = {}
    print(f"{ds} B0 {res['B0']:.2f} full {res['full']:.2f}", flush=True)
    todo = {n: v + (None,) for n, v in VARIANTS.items()}
    todo.update(FIXED)
    for name, (unl, no_crops, w4) in todo.items():
        if names is not None and name not in names or names is None and name in FIXED:
            continue
        sv = ev.SV_NAMES
        if no_crops:
            ev.SV_NAMES = ("cached",)  # SigLIP2 global view only
        # fresh memo per variant: the SigLIP2 grid differs
        Z, cfg, _ = ev.Search(D).run(unl, b0c) if w4 is None else search_fixed(D, unl, b0c, w4)
        ev.SV_NAMES = sv
        assert cfg["views"] == "v0" or not no_crops, cfg
        t = mAP(Z["test"], y)
        preds[name] = Z["test"].half().cpu()
        lo0, hi0 = ev.boot(Z["test"], Zb0["test"], y, nb)
        lof, hif = ev.boot(Z["test"], Zf, y, nb)
        res[name] = dict(groups=sorted(unl), no_crops=no_crops, train=mAP(Z["train"], D.Y["train"]), test=t,
                         d_b0=t - res["B0"], lo_b0=lo0, hi_b0=hi0, d_full=t - res["full"], lo_full=lof, hi_full=hif,
                         cfg={k: str(v) for k, v in cfg.items()})
        print(f"{ds} {name:5s} test {t:.2f}  vs B0 {t - res['B0']:+.2f} [{lo0:+.2f},{hi0:+.2f}]  vs full "
              f"{t - res['full']:+.2f} [{lof:+.2f},{hif:+.2f}]  {cfg}", flush=True)
    os.makedirs(PRED, exist_ok=True)
    f = os.path.join(PRED, f"{ds}.pt")
    if names is not None and os.path.exists(f):
        preds = dict(torch.load(f)["preds"], **preds)
    torch.save(dict(preds=preds, y=y.cpu()), f)
    return res


def versions(datasets, out=None, names=None):
    out = out or os.path.join(RESULTS, "versions.json")
    for ds in datasets:
        allr = json.load(open(out)) if os.path.exists(out) else {}
        r = run(ds, names)
        allr[ds] = dict(allr.get(ds, {}), **r) if names is not None else r
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w") as f:
            json.dump(allr, f, indent=1)
        torch.cuda.empty_cache()
