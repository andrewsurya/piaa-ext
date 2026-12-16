"""Command line: python -m piaa_ext {extract,crops,evaluate,versions,all} --dataset voc07 [voc12 coco nus]

  extract   single-scale SC-CLIP features, B/16 [CLS], CLIP-L/14 / EVA02-L/14 / SigLIP2 embeddings, text embeddings
  crops     the 60-crop pass with every patch head ($PIAA_CACHE/msf_final)
  evaluate  train-label selection, ladder / alone / leave-one-out of the full version -> results/final_report.json
  versions  our method (the light version, no crops) and each improvement alone -> results/versions.json
            (needs evaluate first: it compares with the full version)
  all       all of them in order
"""
import argparse

from .config import DATASETS


def main():
    ap = argparse.ArgumentParser(prog="python -m piaa_ext", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["extract", "crops", "evaluate", "versions", "all"])
    ap.add_argument("--dataset", nargs="+", required=True, choices=DATASETS)
    ap.add_argument("--variants", nargs="+", help="versions: run only these (e.g. light_sig light_all3)")
    ap.add_argument("--out", help="result file (default results/final_report.json or results/versions.json)")
    a = ap.parse_args()
    for ds in a.dataset:
        if a.stage in ("extract", "all"):
            from .extract import global_embeddings, single_scale
            single_scale(ds)
            global_embeddings(ds)
        if a.stage in ("crops", "all"):
            from .crops import crop_pass
            crop_pass(ds)
    if a.stage in ("evaluate", "all"):
        from .evaluate import evaluate
        evaluate(a.dataset, a.out if a.stage == "evaluate" else None)
    if a.stage in ("versions", "all"):
        from .versions import versions
        versions(a.dataset, a.out if a.stage == "versions" else None, a.variants)


if __name__ == "__main__":
    main()
