"""End-to-end cost of PIAA, the light version (no crops) and the full version (60 crops), timed the same way.

Real COCO test images, from JPEG on disk to class scores: DataLoader decode + resize (6 workers), encoders, GDA patch
head, [CLS] fusion and, where used, the k-NN search against the training pool. Weights of the GDA head and the
training-pool embeddings are random tensors of the right shape (their values do not change the cost).
  PIAA        SC-CLIP B/16 on one 224 centre view (+ its [CLS] from the same pass) + GDA head
  light       PIAA + SigLIP2 (own squash preprocessing) + k-NN over 82k training embeddings      (COCO / VOC config)
  light_all3  light + CLIP-L/14 + EVA02-L/14 on the 224 view                                  (NUS-WIDE config)
  full        60 crops (30 centre + 30 squash) through SC-CLIP + GDA head + EVA02-L/14 + 5 SigLIP2 passes
              (global + 4 local views) + k-NN                                                      (COCO config)

  python tools/bench_e2e.py   -> results/bench_e2e.json
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import open_clip  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

from piaa_ext.config import PREPROCESS, RESULTS  # noqa: E402
from piaa_ext.crops import NV, SETS, grid_crops  # noqa: E402
from piaa_ext.data import ImageList  # noqa: E402
from piaa_ext.encoders import PRETRAINED, enable_shared_cls, load_clip, load_scclip, patch_features, shared_cls  # noqa: E402

OUT = os.path.join(RESULTS, "bench_e2e.json")
N_IMG, C, N_TRAIN, WORKERS = 2000, 80, 82081, 6


class Multi:
    """One image -> the tensors a configuration needs."""

    def __init__(self, tfs):
        self.tfs = tfs

    def __call__(self, im):
        return [t(im) for t in self.tfs]


@torch.no_grad()
def main():
    assert NV == 30
    sc = enable_shared_cls(load_scclip())
    l14 = load_clip("ViT-L/14")
    eva = open_clip.create_model("EVA02-L-14", pretrained=PRETRAINED["EVA02-L-14"], device="cuda").eval().half()
    sig, _, sig_pre = open_clip.create_model_and_transforms("ViT-SO400M-14-SigLIP2", pretrained=PRETRAINED["ViT-SO400M-14-SigLIP2"], device="cuda")
    sig = sig.eval().half()
    W, b = torch.randn(512, C, device="cuda").half(), torch.randn(C, device="cuda").half()
    Wc = torch.randn(512, C, device="cuda").half()
    Etr = F.normalize(torch.randn(N_TRAIN, 1152, device="cuda"), dim=-1).half()
    Str = torch.rand(N_TRAIN, C, device="cuda").half()
    Rs, Rl = torch.randn(1152, C, device="cuda"), torch.randn(768, C, device="cuda")

    def patch_scores(x):  # [n,3,224,224] -> per-view class scores (max over patches) and [CLS] logits
        f = patch_features(sc, x.to(sc.dtype)).half()
        p = F.softmax((f @ W + b).float() / 500, -1).amax(1)
        q = F.normalize(shared_cls(sc).float(), dim=-1).half() @ Wc
        return p, q

    def knn(e):
        s = F.normalize(e.float(), dim=-1).half() @ Etr.T
        v, i = s.topk(20, dim=1)
        return (F.softmax(v.float(), 1).half().unsqueeze(-1) * Str[i]).sum(1)

    def piaa(xs):
        p, q = patch_scores(xs[0])
        return 0.9 * F.softmax(p, -1) + 0.1 * F.softmax(q.float(), -1)

    def light(xs, all3=False):
        p, q = patch_scores(xs[0])
        e = sig.encode_image(xs[1].half())  # SigLIP2 global view: a [CLS] member and the k-NN embedding
        qs = q.float() + e.float() @ Rs
        if all3:
            qs = qs + l14.encode_image(xs[0].to(l14.dtype)).float() @ Rl + eva.encode_image(xs[0].half()).float() @ Rl
        s = 0.9 * F.softmax(p, -1) + 0.1 * F.softmax(qs, -1)
        return 0.7 * s + 0.3 * knn(e)

    def full(xs):
        B = xs[0].shape[0]
        crops = torch.cat([grid_crops(xs[0]), grid_crops(xs[1])])  # [2*B*30,3,224,224]
        p, q = patch_scores(crops)
        p = p.view(2, B, NV, C).amax(2).amax(0)
        q = q.view(2, B, NV, C).float().mean((0, 2))
        crop0 = crops[: B * NV].view(B, NV, 3, 224, 224)[:, 0]  # the 1x1 centre view, for EVA02
        qe = eva.encode_image(crop0.half()).float() @ Rl
        e = sig.encode_image(torch.cat([xs[2]] * 5).half()).view(5, B, -1)  # 5 SigLIP2 passes (global + 4 local)
        s = 0.9 * F.softmax(p, -1) + 0.1 * F.softmax(q + qe + e.float().mean(0) @ Rs, -1)
        return 0.7 * s + 0.3 * knn(e[0])

    cfgs = {"PIAA": (Multi([PREPROCESS]), piaa, 64), "light": (Multi([PREPROCESS, sig_pre]), light, 64),
            "light_all3": (Multi([PREPROCESS, sig_pre]), lambda xs: light(xs, True), 64),
            "full": (Multi([SETS["centre"], SETS["squash"], sig_pre]), full, 8)}
    res = {}
    for name, (tf, fn, bs) in cfgs.items():
        ds = Subset(ImageList("coco_test", tf), range(N_IMG))
        dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=WORKERS, pin_memory=True)
        n = 0
        for k, (xs, _) in enumerate(dl):  # warm-up on the first batches, then time the rest
            if k == 3:
                torch.cuda.synchronize()
                t0, n = time.time(), 0
            fn([x.cuda(non_blocking=True) for x in xs])
            n += xs[0].shape[0]
        torch.cuda.synchronize()
        res[name] = n / (time.time() - t0)
        print(f"{name:10s} {res[name]:7.1f} img/s", flush=True)
    out = dict(img_s=res, x_piaa={k: res["PIAA"] / v for k, v in res.items()}, n_images=N_IMG, workers=WORKERS,
               gpu=torch.cuda.get_device_name(0), dataset="coco_test")
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
