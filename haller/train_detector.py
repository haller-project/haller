"""
Trains the word detector (haller.detector) on shards of photos with target maps
(x: N x 384 x 288 uint8, y: N x 192 x 144 x 12 uint8, see haller.detector and
the page generator), and writes the float weights (batch normalization folded).

    python -m haller.train_detector OUT.npz SHARD.npz... --val VAL.npz... [--epochs 12]

Shards are read a few at a time (each holds about 360 MB uncompressed).

--channels reassigned (detector with reassigned channels, haller.detector.REASSIGNED): the shards also hold `yc`
(the private benches CANAUX_YC: word kernels without the fingerprint pieces, fingerprint line, check code
line, text outside the list, crossed-out word, height on all text kernels); channels 3-6 learn the fingerprint
line, the check code, the text outside the list and the crossed-out words instead of the card corners, channel 0
the words of the seed only, channel 7 the height of every text kernel. Shards without `yc` (GNHK windows) keep
their word and height targets and leave channels 3-6 out of the loss.

Target channels: 0 word kernel, 1 number kernel, 2 card, 3-6 card corners (0-255),
7 box height x 8 in output pixels, 8 card kernel, 9 link, 10 partial word,
11 ignored area (255). Shards of 9 channels (no card kernel, link nor partial
word, ignored area in 8) are read as well: their missing channels are left out
of the loss.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from .detector import CARD, CARD_KERNEL, CORNERS, HEIGHT, HEIGHT_SCALE, LINK, NUMBER, PARTIAL, REASSIGNED, WORD, DetNet

SHARDS_IN_MEMORY = 2



CHANNELS_MODE = "original"   # or "reassigned" (--channels)
LOSS_PACK = False            # --loss-pack
HEIGHT_LOG = False           # --height-log


def load(path):
    """x, y of a shard; y always has 12 channels, those of a 9-channel shard being filled with UNKNOWN in 8-10.
    Reassigned channels: y rebuilt from y and yc (module docstring)."""
    d = np.load(path)
    x, y = d["x"], d["y"]
    if y.shape[-1] == 9:
        pad = np.full(y.shape[:-1] + (3,), UNKNOWN, np.uint8)
        y = np.concatenate([y[..., :8], pad, y[..., 8:9]], -1)
    if CHANNELS_MODE == "reassigned":
        y = y.copy()
        if "yc" in d.files:
            yc = d["yc"]
            y[..., WORD] = yc[..., 0]
            y[..., list(REASSIGNED)] = yc[..., 1:5]
            y[..., HEIGHT] = yc[..., 5]
        else:
            y[..., list(REASSIGNED)] = UNKNOWN
    return x, y


def shard_size(path):
    """Pages of a shard, read in the header of x (shards of the cache have no meta)."""
    import zipfile
    with zipfile.ZipFile(path) as z, z.open("x.npy") as f:
        version = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape = read(f)[0]
    return int(shape[0])


UNKNOWN = 1   # value of a target channel absent from a shard (an actual target is 0 or 255)



def focal(logit, t, gamma=2.0):
    """Focal binary cross entropy (per pixel)."""
    p = torch.sigmoid(logit)
    bce = F.binary_cross_entropy_with_logits(logit, t, reduction="none")
    pt = p * t + (1 - p) * (1 - t)
    return bce * (1 - pt) ** gamma


def dice(p, t, keep):
    inter = (p * t * keep).sum()
    return 1 - (2 * inter + 1) / ((p * keep).sum() + (t * keep).sum() + 1)


def losses(out, y):
    """Per-term losses of a batch: out (B, 11, H, W) logits/values, y (B, H, W, 12) uint8 on the device."""
    y = y.permute(0, 3, 1, 2).float()
    keep = (y[:, 11] < 128).float()
    if LOSS_PACK:
        return losses_pack(out, y, keep)
    terms = {}
    for name, c in (("word", WORD), ("number", NUMBER)):
        t = (y[:, c] > 127).float()
        p = torch.sigmoid(out[:, c])
        bce = F.binary_cross_entropy_with_logits(out[:, c], t, reduction="none")
        bce = (bce * keep).sum() / keep.sum().clamp(min=1)
        inter = (p * t * keep).sum()
        dice = 1 - (2 * inter + 1) / ((p * keep).sum() + (t * keep).sum() + 1)
        terms[name] = bce * 5 + dice
    terms["card"] = F.binary_cross_entropy_with_logits(out[:, CARD], (y[:, CARD] > 127).float())
    known = (y[:, CARD_KERNEL, :1, :1] != UNKNOWN).float()   # per image
    for name, c, weight in (("kernel", CARD_KERNEL, 1.0), ("link", LINK, 3.0), ("partial", PARTIAL, 3.0)):
        t = (y[:, c] > 127).float()
        bce = F.binary_cross_entropy_with_logits(out[:, c], t, reduction="none") * (1 + weight * t)
        terms[name] = (bce * known).sum() / (known.sum() * t.shape[1] * t.shape[2]).clamp(min=1)
    if CHANNELS_MODE == "reassigned":
        for name, c in zip(("fingerprint", "code", "outside", "crossed"), REASSIGNED):
            kn = (y[:, c, :1, :1] != UNKNOWN).float()
            t = (y[:, c] > 127).float()
            bce = F.binary_cross_entropy_with_logits(out[:, c], t, reduction="none") * (1 + 3.0 * t) * keep
            terms[name] = (bce * kn).sum() / (kn.sum() * t.shape[1] * t.shape[2]).clamp(min=1)
        on = (y[:, HEIGHT] > 0).float() * keep
        terms["height"] = height_loss(out, y, on)
        return terms
    tc = y[:, list(CORNERS)] / 255
    w = 1 + 30 * tc
    terms["corners"] = (F.binary_cross_entropy_with_logits(out[:, list(CORNERS)], tc, reduction="none") * w).mean() * 4
    on = ((y[:, WORD] > 127) | (y[:, NUMBER] > 127)).float()
    terms["height"] = height_loss(out, y, on)
    return terms



def losses_pack(out, y, keep):
    """--loss-pack : focal (gamma 2) + Dice on the word, number and card
    kernel maps ; card area with online hard example mining (all positive pixels and the 3 x as many hardest
    negatives) ; with reassigned channels, a cross penalty on word probability over the fingerprint and outside-the-list
    targets. Other terms as in losses()."""
    terms = {}
    for name, c in (("word", WORD), ("number", NUMBER)):
        t = (y[:, c] > 127).float()
        fl = (focal(out[:, c], t) * keep).sum() / keep.sum().clamp(min=1)
        terms[name] = fl * 20 + dice(torch.sigmoid(out[:, c]), t, keep)
    t = (y[:, CARD] > 127).float()
    bce = F.binary_cross_entropy_with_logits(out[:, CARD], t, reduction="none")
    pos = t > 0.5
    npos = int(pos.sum())
    neg = bce[~pos]
    k = min(neg.numel(), max(3 * npos, 1024))
    hard = torch.topk(neg, k).values if k else neg
    terms["card"] = (bce[pos].sum() + hard.sum()) / max(1, npos + k)
    known = (y[:, CARD_KERNEL, :1, :1] != UNKNOWN).float()
    t = (y[:, CARD_KERNEL] > 127).float()
    terms["kernel"] = ((focal(out[:, CARD_KERNEL], t) * known).sum() / (known.sum() * t.shape[1] * t.shape[2]).clamp(min=1)
                       * 20 + dice(torch.sigmoid(out[:, CARD_KERNEL]), t, known.expand_as(t)))
    for name, c, weight in (("link", LINK, 3.0), ("partial", PARTIAL, 3.0)):
        t = (y[:, c] > 127).float()
        b = F.binary_cross_entropy_with_logits(out[:, c], t, reduction="none") * (1 + weight * t)
        terms[name] = (b * known).sum() / (known.sum() * t.shape[1] * t.shape[2]).clamp(min=1)
    if CHANNELS_MODE == "reassigned":
        pw = torch.sigmoid(out[:, WORD])
        for name, c in zip(("fingerprint", "code", "outside", "crossed"), REASSIGNED):
            kn = (y[:, c, :1, :1] != UNKNOWN).float()
            t = (y[:, c] > 127).float()
            b = F.binary_cross_entropy_with_logits(out[:, c], t, reduction="none") * (1 + 3.0 * t) * keep
            terms[name] = (b * kn).sum() / (kn.sum() * t.shape[1] * t.shape[2]).clamp(min=1)
            if name in ("fingerprint", "outside"):   # the word map must stay off these lines
                terms["cross_" + name] = (pw * t * kn * keep).sum() / (t * kn).sum().clamp(min=1)
        on = (y[:, HEIGHT] > 0).float() * keep
    else:
        tc = y[:, list(CORNERS)] / 255
        terms["corners"] = (F.binary_cross_entropy_with_logits(out[:, list(CORNERS)], tc, reduction="none")
                            * (1 + 30 * tc)).mean() * 4
        on = ((y[:, WORD] > 127) | (y[:, NUMBER] > 127)).float()
    terms["height"] = height_loss(out, y, on)
    return terms


def height_loss(out, y, on):
    """L1 on the height map (output pixels / 8), or with --height-log Smooth-L1 on the log of the height, which weighs
    the relative error the same for small and large words."""
    target = y[:, HEIGHT] / (8 * HEIGHT_SCALE)
    if HEIGHT_LOG:
        e = F.smooth_l1_loss(torch.log(out[:, HEIGHT].clamp(min=1e-3)), torch.log(target.clamp(min=1e-3)),
                             reduction="none", beta=0.1)
        return (e * on).sum() / on.sum().clamp(min=1)
    return (torch.abs(out[:, HEIGHT] - target) * on).sum() / on.sum().clamp(min=1)


class Ema:
    """--ema : exponential moving average of the parameters (not of the normalization statistics)."""

    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: p.detach().clone() for k, p in model.named_parameters()}

    @torch.no_grad()
    def update(self, model):
        for k, p in model.named_parameters():
            self.shadow[k].mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)

    @torch.no_grad()
    def export(self, model):
        saved = {k: p.detach().clone() for k, p in model.named_parameters()}
        for k, p in model.named_parameters():
            p.copy_(self.shadow[k])
        w = model.export()
        for k, p in model.named_parameters():
            p.copy_(saved[k])
        return w


def augment(x, rng):
    """Contrast, brightness and noise per image (x float 0-1, (B, 1, H, W))."""
    b = x.shape[0]
    c = torch.tensor(rng.uniform(0.6, 1.3, b), dtype=x.dtype, device=x.device).view(b, 1, 1, 1)
    m = torch.tensor(rng.uniform(-0.15, 0.15, b), dtype=x.dtype, device=x.device).view(b, 1, 1, 1)
    x = (x - 0.5) * c + 0.5 + m
    x = x + torch.randn_like(x) * torch.tensor(rng.uniform(0, 0.03, b), dtype=x.dtype, device=x.device).view(b, 1, 1, 1)
    return x.clamp(0, 1)


def augment_device(x, gen):
    """Same augmentation as augment(), random draws made on the device (no host round trip per batch)."""
    b = x.shape[0]
    u = torch.rand((3, b, 1, 1, 1), device=x.device, generator=gen, dtype=x.dtype)
    x = (x - 0.5) * (0.6 + 0.7 * u[0]) + 0.5 + (u[1] * 0.3 - 0.15)
    x = x + torch.randn(x.shape, device=x.device, generator=gen, dtype=x.dtype) * (u[2] * 0.03)
    return x.clamp(0, 1)



def evaluate(model, sets, device):
    """Pixel precision and recall of the word and number kernels, corner peak hit rate, per set."""
    model.eval()
    res = {}
    with torch.no_grad():
        for name, (x, y) in sets.items():
            tp = fp = fn = 0
            ntp = nfp = nfn = 0
            for i in range(0, len(x), 32):
                xb = torch.from_numpy(x[i:i + 32]).to(device).float().unsqueeze(1) / 255
                yb = torch.from_numpy(y[i:i + 32]).to(device)
                out = model(xb)
                keep = yb[..., 11] < 128
                for c, acc in ((WORD, "w"), (NUMBER, "n")):
                    p = (out[:, c] > 0) & keep
                    t = (yb[..., c] > 127) & keep
                    a, b_, c_ = int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())
                    if acc == "w":
                        tp, fp, fn = tp + a, fp + b_, fn + c_
                    else:
                        ntp, nfp, nfn = ntp + a, nfp + b_, nfn + c_
            res[name] = dict(word_p=tp / max(1, tp + fp), word_r=tp / max(1, tp + fn),
                             num_p=ntp / max(1, ntp + nfp), num_r=ntp / max(1, ntp + nfn))
            if CHANNELS_MODE == "reassigned":   # pixel F1 of the reassigned channels, on the pages that have them
                for c, nm in zip(REASSIGNED, ("fingerprint", "code", "outside", "crossed")):
                    a_ = b_ = c_ = 0
                    for i in range(0, len(x), 32):
                        xb = torch.from_numpy(x[i:i + 32]).to(device).float().unsqueeze(1) / 255
                        yb = torch.from_numpy(y[i:i + 32]).to(device)
                        known = (yb[:, :1, :1, c] != UNKNOWN).view(-1, 1, 1)
                        p = (model(xb)[:, c] > 0) & known
                        t = (yb[..., c] > 127) & known
                        a_, b_, c_ = a_ + int((p & t).sum()), b_ + int((p & ~t).sum()), c_ + int((~p & t).sum())
                    res[name][nm + "_f1"] = 2 * a_ / max(1, 2 * a_ + b_ + c_)
    model.train()
    return res



@torch.no_grad()
def initialize(model, weights: dict, x: torch.Tensor):
    """
        Starts from exported weights, where each batch normalization is folded
        into its convolution: the convolutions take the folded weights, and
        each normalization is set, layer by layer, so that on the batch `x` it
        gives back the folded bias (identity in training mode on that batch).
    """
    for name, block in model.blocks.items():
        block[0].weight.copy_(torch.from_numpy(weights[name + ".weight"]))
    model.head.weight.copy_(torch.from_numpy(weights["head.weight"]))
    model.head.bias.copy_(torch.from_numpy(weights["head.bias"]))
    model.train()
    for name, block in model.blocks.items():
        conv, bn = block[0], block[1]
        seen = {}
        hook = conv.register_forward_hook(lambda m, i, o: seen.setdefault("o", o))
        model(x)
        hook.remove()
        o = seen["o"].double()
        mean, var = o.mean((0, 2, 3)), o.var((0, 2, 3), unbiased=False)
        bn.weight.copy_(torch.sqrt(var + bn.eps).float())
        bn.bias.copy_((mean + torch.from_numpy(weights[name + ".bias"]).to(o.device).double()).float())
        bn.running_mean.copy_(mean.float())
        bn.running_var.copy_(var.float())



def main():
    a = argparse.ArgumentParser()
    a.add_argument("out")
    a.add_argument("shards", nargs="+")
    a.add_argument("--val", nargs="*", default=[])
    a.add_argument("--epochs", type=int, default=12)
    a.add_argument("--batch", type=int, default=24)
    a.add_argument("--lr", type=float, default=3e-3)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--shards-in-memory", type=int, default=SHARDS_IN_MEMORY)
    a.add_argument("--init", help="exported weights (.npz) to start from")
    a.add_argument("--arch", default="base", help="network variant (haller.detector.ARCHS)")
    a.add_argument("--channels", default="original", choices=("original", "reassigned"),
                   help="original: outputs of Haller-1; reassigned: channels 3-6 learn the fingerprint line, the "
                        "check code, the text outside the list and the crossed-out words (module docstring)")
    a.add_argument("--ema", type=float, default=0.0,
                   help="exponential moving average of the parameters (decay, e.g. 0.999); the averaged weights are "
                        "exported, batch normalization statistics taken from the model")
    a.add_argument("--loss-pack", action="store_true", help="focal + Dice, OHEM on the card area, cross penalty (losses_pack)")
    a.add_argument("--height-log", action="store_true", help="Smooth-L1 on the log of the height")
    a.add_argument("--fast", action="store_true",
                   help="GPU-fed loop: shards decompressed ahead by 2 threads, each shard moved once to the device, "
                        "batches and augmentation drawn on the device, losses summed on the device")
    a = a.parse_args()
    global CHANNELS_MODE, LOSS_PACK, HEIGHT_LOG
    CHANNELS_MODE = a.channels
    LOSS_PACK, HEIGHT_LOG = a.loss_pack, a.height_log
    if a.fast:
        return main_fast(a)

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DetNet(a.arch).to(device)
    ema = None
    print("parameters", sum(p.numel() for p in model.parameters()), flush=True)
    if a.init:
        x, _ = load(a.shards[0])
        initialize(model, dict(np.load(a.init)), torch.from_numpy(x[:96]).to(device).float().unsqueeze(1) / 255)
        del x
    val = {}
    for v in a.val:
        x, y = load(v)
        val[v.split("/")[-1]] = (x[:600], y[:600])
    sizes = [shard_size(s) for s in a.shards]
    steps = a.epochs * sum(sizes) // a.batch
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps + 10, pct_start=0.05)
    best = None
    t0 = time.time()
    for epoch in range(1, a.epochs + 1):
        order = rng.permutation(len(a.shards))
        sums, n = {}, 0
        for g in range(0, len(order), a.shards_in_memory):
            parts = [load(a.shards[k]) for k in order[g:g + a.shards_in_memory]]
            x = np.concatenate([p[0] for p in parts])
            y = np.concatenate([p[1] for p in parts])
            del parts
            perm = rng.permutation(len(x))
            for i in range(0, len(perm) - a.batch + 1, a.batch):
                idx = np.sort(perm[i:i + a.batch])
                xb = torch.from_numpy(x[idx]).to(device).float().unsqueeze(1) / 255
                yb = torch.from_numpy(y[idx]).to(device)
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                    out = model(augment(xb, rng))
                terms = losses(out.float(), yb)
                loss = sum(terms.values())
                opt.zero_grad()
                loss.backward()
                opt.step()
                if a.ema:
                    ema = ema or Ema(model, a.ema)
                    ema.update(model)
                sched.step()
                for k, v in terms.items():
                    sums[k] = sums.get(k, 0) + float(v.detach())
                n += 1
            del x, y
        res = evaluate(model, val, device)
        print(f"epoch {epoch}/{a.epochs} " + " ".join(f"{k} {v / n:.4f}" for k, v in sums.items())
              + f" {time.time() - t0:.0f} s " + json.dumps({k: {m: round(u, 4) for m, u in r.items()}
                                                             for k, r in res.items()}), flush=True)
        weights = ema.export(model) if ema else model.export()
        np.savez(a.out.replace(".npz", f"_e{epoch}.npz"), **weights)
        np.savez(a.out, **weights)



def main_fast(a):
    """Same model, losses, optimizer and schedule as main(); only the feeding of the GPU changes."""
    from concurrent.futures import ThreadPoolExecutor
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=device)
    gen.manual_seed(a.seed)
    model = DetNet(a.arch).to(device)
    ema = None
    print("parameters", sum(p.numel() for p in model.parameters()), flush=True)
    if a.init:
        x, _ = load(a.shards[0])
        initialize(model, dict(np.load(a.init)), torch.from_numpy(x[:96]).to(device).float().unsqueeze(1) / 255)
        del x
    val = {}
    for v in a.val:
        x, y = load(v)
        val[v.split("/")[-1]] = (x[:600], y[:600])
    sizes = [shard_size(s) for s in a.shards]
    steps = a.epochs * sum(sizes) // a.batch
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps + 10, pct_start=0.05)
    t0 = time.time()
    pool = ThreadPoolExecutor(2)
    for epoch in range(1, a.epochs + 1):
        order = rng.permutation(len(a.shards))
        futs = [pool.submit(load, a.shards[k]) for k in order[:2]]
        sums, n = {}, 0
        for j in range(len(order)):
            x, y = futs[j].result()
            if j + 2 < len(order):
                futs.append(pool.submit(load, a.shards[order[j + 2]]))
            futs[j] = None
            xg = torch.from_numpy(x).to(device, non_blocking=True)
            yg = torch.from_numpy(y).to(device, non_blocking=True)
            del x, y
            perm = torch.randperm(len(xg), device=device, generator=gen)
            for i in range(0, len(perm) - a.batch + 1, a.batch):
                idx = perm[i:i + a.batch]
                xb = xg[idx].float().unsqueeze(1) / 255
                yb = yg[idx]
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                    out = model(augment_device(xb, gen))
                terms = losses(out.float(), yb)
                loss = sum(terms.values())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if a.ema:
                    ema = ema or Ema(model, a.ema)
                    ema.update(model)
                sched.step()
                for k, v in terms.items():
                    sums[k] = sums.get(k, 0) + v.detach()
                n += 1
            del xg, yg
        res = evaluate(model, val, device)
        print(f"epoch {epoch}/{a.epochs} " + " ".join(f"{k} {float(v) / n:.4f}" for k, v in sums.items())
              + f" {time.time() - t0:.0f} s " + json.dumps({k: {m: round(u, 4) for m, u in r.items()}
                                                             for k, r in res.items()}), flush=True)
        weights = ema.export(model) if ema else model.export()
        np.savez(a.out.replace(".npz", f"_e{epoch}.npz"), **weights)
        np.savez(a.out, **weights)


if __name__ == "__main__":
    main()
