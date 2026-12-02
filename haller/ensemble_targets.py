"""
Output maps of an ensemble of detectors on the pages of training shards, written once per shard for the distillation
of the ensemble into a single detector (haller.train_detector --teacher-maps).

    python -m haller.ensemble_targets OUT_DIR SHARD.npz... --members A.npz B.npz ... [--batch 32]

Members: float weights of trained detectors (batch normalization folded, `layers` array of their architecture).
Ensemble: mean of the probabilities (sigmoid) of every logit channel, mean of the height channel (the rule of the
ensemble mode of the SeedSigner engine). Computed in float32 on the page as stored in the shard (no augmentation).

Output OUT_DIR/<shard name>.teach.npz: `t` (N, 192, 144, 11) uint8 in the channel order of the outputs; logit
channels: 128 + round(10 x logit of the mean probability), clipped to 0-255 (logit -12.8 to 12.7, step 0.1); height channel: round(8 x HEIGHT_SCALE x height), clipped to 0-255 (the encoding
of the height target in the shards); `members`: sha256 of the member files; not compressed (about 300 MB per shard
of 1000 pages). Existing outputs are kept.
"""
import argparse
import hashlib
import os

import numpy as np
import torch

from .detector import HEIGHT, HEIGHT_SCALE, folded_forward, model_layers


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@torch.no_grad()
def ensemble_maps(members, x, device, batch=32):
    """members: list of (weights as tensors on the device, layers); x (N, 384, 288) uint8 -> (N, 192, 144, 11) uint8."""
    out = []
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(x[i:i + batch]).to(device).float().unsqueeze(1) / 255
        p = h = None
        for w, layers in members:
            o = folded_forward(w, xb, layers=layers)
            s = torch.sigmoid(o)
            p = s if p is None else p + s
            h = o[:, HEIGHT] if h is None else h + o[:, HEIGHT]
        p, h = p / len(members), h / len(members)
        p = p.clamp(1e-7, 1 - 1e-7)
        q = (128 + torch.round(10 * (torch.log(p) - torch.log1p(-p)))).clamp(0, 255)
        q[:, HEIGHT] = torch.round(h * 8 * HEIGHT_SCALE).clamp(0, 255)
        out.append(q.permute(0, 2, 3, 1).to(torch.uint8).cpu().numpy())
    return np.concatenate(out)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("out_dir")
    a.add_argument("shards", nargs="+")
    a.add_argument("--members", nargs="+", required=True)
    a.add_argument("--batch", type=int, default=32)
    a = a.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    members, sums = [], []
    for m in a.members:
        d = dict(np.load(m))
        members.append(({k: torch.from_numpy(v).to(device) for k, v in d.items() if k != "layers"}, model_layers(d)))
        sums.append(sha256(m))
    os.makedirs(a.out_dir, exist_ok=True)
    for s in a.shards:
        dest = os.path.join(a.out_dir, os.path.basename(s).replace(".npz", ".teach.npz"))
        if os.path.exists(dest):
            continue
        x = np.load(s)["x"]
        t = ensemble_maps(members, x, device, a.batch)
        tmp = dest + ".tmp.npz"
        np.savez(tmp, t=t, members=np.array(sums))   # uncompressed: zlib on 300 MB per shard is the bottleneck, here and when training reads them
        os.replace(tmp, dest)
        print(dest, len(t), flush=True)


if __name__ == "__main__":
    main()
