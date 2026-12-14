"""
Trains the word detector (haller.detector) on shards of photos with target maps
(x: N x 384 x 288 uint8, y: N x 192 x 144 x 12 uint8, see haller.detector and
the page generator), and writes the float weights (batch normalization folded).

    python -m haller.train_detector OUT.npz SHARD.npz... --val VAL.npz... [--epochs 12]

Shards are read a few at a time (each holds about 360 MB uncompressed).

--channels reassigned (detector with reassigned channels, haller.detector.REASSIGNED): the shards also hold `yc`
(pages.reassigned_targets of the page generator of recipes/haller-2-detector: word kernels without the fingerprint
pieces, fingerprint line, check code line, text outside the list, crossed-out word, height on all text kernels);
channels 3-6 learn the fingerprint line, the check code, the text outside the list and the crossed-out words instead of the card corners, channel 0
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

from .detector import (CARD, CARD_KERNEL, CORNERS, HEIGHT, HEIGHT_SCALE, LINK, NUMBER, PARTIAL, REASSIGNED, WORD, DetNet,
                       folded_forward)

SHARDS_IN_MEMORY = 2



CHANNELS_MODE = "original"   # or "reassigned" (--channels)
LOSS_PACK = False            # --loss-pack
CLASS_WEIGHTS = {"fingerprint": 3.0, "code": 3.0, "outside": 3.0, "crossed": 3.0}   # --class-weights (1 + w x cible)
HEIGHT_LOG = False           # --height-log
CROSS = 0.0                  # --cross-penalty
KERNEL_NEG = 0.0             # --kernel-neg
WORD_NEG = 0.0               # --word-neg
UNCERTAINTY = False          # --task-uncertainty
TASKS = ("word", "number", "card", "kernel", "link", "partial", "fingerprint", "code", "outside", "crossed", "height",
         "corners")
TASK_OF = {"cross_word": "word", "cross_number": "number"}
DROP = set()                 # --drop-outputs: loss terms left out (ablation of outputs; the channels stay in the network)
TEACHER = None               # --teacher: folded float weights (torch tensors on the device) of the teacher detector
DISTILL = 1.0                # --distill: weight of the distillation terms
GT_SHARDS = ()               # --gt-shards: substrings of the shard names whose word and height channels learn the targets
NEW_CLASS_DILATE = 1         # pixels around the fingerprint, code and outside-text targets where the word channel is 0
TEACH_DIR = None             # --teacher-maps: directory of the ensemble maps of the training shards (haller.ensemble_targets)
ENS_WEIGHT = 1.0             # --ens-weight: weight of the terms toward the ensemble maps
ENS_TRUTH_ONLY = (CARD, CARD_KERNEL)   # channels learnt on the targets only with --teacher-maps


def total_loss(terms, log_var):
    """Sum of the loss terms; with --task-uncertainty, homoscedastic uncertainty weighting (Kendall, Gal and Cipolla,
    2018): each task t (TASKS; the cross penalty terms belong to their channel's task) weighs exp(-s_t) x L_t + s_t,
    s_t = log sigma_t^2 learned with the network (not exported)."""
    terms = {k: v for k, v in terms.items() if k not in DROP}
    if log_var is None:
        return sum(terms.values())
    per = {}
    for k, v in terms.items():
        t = TASK_OF.get(k, k)
        per[t] = per.get(t, 0) + v
    return sum(torch.exp(-log_var[TASKS.index(t)]) * v + log_var[TASKS.index(t)] for t, v in per.items())


def cross_masks(y, keep):
    """--cross-penalty: per text channel (word, number, fingerprint,
    code, outside), the pixels of the other text classes (targets known on the page) that are not its own target,
    within the kept area: the negatives the channel confuses most (fingerprint and code fire on each other, on words
    and on outside text)."""
    names = ("word", "number", "fingerprint", "code", "outside")
    chans = (WORD, NUMBER) + tuple(REASSIGNED[:3])
    t, kn = {}, {}
    for n, c in zip(names, chans):
        t[n] = (y[:, c] > 127).float()
        kn[n] = (y[:, c, :1, :1] != UNKNOWN).float() if n not in ("word", "number") else torch.ones_like(y[:, c, :1, :1])
    out = {}
    for n in names:
        other = sum(t[m] * kn[m] for m in names if m != n).clamp(max=1)
        out[n] = other * (1 - t[n]) * keep
    return out


def _blocks(z, name, rows=64):
    """Blocks of `rows` pages of the array `name` of an open .npz (zipfile.ZipFile), read one after the other:
    a large array is never held whole in memory."""
    with z.open(name + ".npy") as f:
        version = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = read(f)
        if fortran or dtype.hasobject:
            raise ValueError(f"{name}: unsupported array layout")
        page = int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize
        for i in range(0, shape[0], rows):
            n = min(rows, shape[0] - i)
            yield i, np.frombuffer(f.read(n * page), dtype).reshape((n,) + tuple(shape[1:]))


def load(path, teach=False):
    """x, y of a shard; y always has 12 channels, those of a 9-channel shard being filled with UNKNOWN in 8-10.
    Reassigned channels: y rebuilt from y and yc (module docstring). With teach and --teacher-maps, the 11 channels
    of the ensemble maps of the shard (haller.ensemble_targets) are appended to y (channels 12-22).
    y, yc and the maps are read by blocks of pages straight into the final array: the host memory needed is about
    the size of the returned arrays."""
    import os
    import zipfile
    tpath = os.path.join(TEACH_DIR, os.path.basename(path).replace(".npz", ".teach.npz")) if teach and TEACH_DIR else None
    with zipfile.ZipFile(path) as z:
        names = [n[:-4] for n in z.namelist()]
        x = np.load(path)["x"]
        y = None
        for i, b in _blocks(z, "y"):
            if y is None:
                y = np.empty((len(x),) + b.shape[1:-1] + (12 + (11 if tpath else 0),), np.uint8)
            s = y[i:i + len(b)]
            if b.shape[-1] == 9:
                s[..., :8] = b[..., :8]
                s[..., 8:11] = UNKNOWN
                s[..., 11] = b[..., 8]
            else:
                s[..., :12] = b
        if CHANNELS_MODE == "reassigned":
            if "yc" in names:
                for i, b in _blocks(z, "yc"):
                    s = y[i:i + len(b)]
                    s[..., WORD] = b[..., 0]
                    s[..., list(REASSIGNED)] = b[..., 1:5]
                    s[..., HEIGHT] = b[..., 5]
            else:
                y[..., list(REASSIGNED)] = UNKNOWN
    if tpath:
        with zipfile.ZipFile(tpath) as z:
            n = 0
            for i, b in _blocks(z, "t"):
                if b.shape[1:3] != y.shape[1:3] or i + len(b) > len(y):
                    raise ValueError(f"ensemble maps of {path}: pages of shape {b.shape[1:]} for targets {y.shape}")
                y[i:i + len(b), ..., 12:] = b
                n = i + len(b)
            if n != len(y):
                raise ValueError(f"ensemble maps of {path}: {n} pages for {len(y)}")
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
    ens = y.shape[1] > 12
    for name, c in (("word", WORD), ("number", NUMBER)):
        t = (y[:, c] > 127).float()
        p = torch.sigmoid(out[:, c])
        bce = F.binary_cross_entropy_with_logits(out[:, c], t, reduction="none")
        bce = (bce * keep).sum() / keep.sum().clamp(min=1)
        inter = (p * t * keep).sum()
        dice = 1 - (2 * inter + 1) / ((p * keep).sum() + (t * keep).sum() + 1)
        terms[name] = bce * 5 + dice
        if ens:
            terms["e_" + name] = ENS_WEIGHT * 5 * (ens_kl(out, y, c) * keep).sum() / keep.sum().clamp(min=1)
    cm = cross_masks(y, keep) if CROSS and CHANNELS_MODE == "reassigned" else None
    if cm is not None:   # extra weight CROSS on the word / number negatives lying on another text class
        for name, c in (("word", WORD), ("number", NUMBER)):
            t = (y[:, c] > 127).float()
            b = F.binary_cross_entropy_with_logits(out[:, c], t, reduction="none") * cm[name]
            terms["cross_" + name] = CROSS * 5 * b.sum() / keep.sum().clamp(min=1)
    terms["card"] = F.binary_cross_entropy_with_logits(out[:, CARD], (y[:, CARD] > 127).float())
    known = (y[:, CARD_KERNEL, :1, :1] != UNKNOWN).float()   # per image
    for name, c, weight in (("kernel", CARD_KERNEL, 1.0), ("link", LINK, 3.0), ("partial", PARTIAL, 3.0)):
        t = (y[:, c] > 127).float()
        w = 1 + weight * t
        if name == "kernel" and KERNEL_NEG:   # extra weight on the card kernel of the images without any card
            nocard = ((y[:, CARD] > 127).flatten(1).any(1) == 0).float()[:, None, None]
            w = w + KERNEL_NEG * nocard
        bce = F.binary_cross_entropy_with_logits(out[:, c], t, reduction="none") * w
        terms[name] = (bce * known).sum() / (known.sum() * t.shape[1] * t.shape[2]).clamp(min=1)
        if ens and c not in ENS_TRUTH_ONLY:
            terms["e_" + name] = ENS_WEIGHT * (ens_kl(out, y, c) * w * known).sum() \
                / (known.sum() * t.shape[1] * t.shape[2]).clamp(min=1)
    if CHANNELS_MODE == "reassigned":
        for name, c in zip(("fingerprint", "code", "outside", "crossed"), REASSIGNED):
            kn = (y[:, c, :1, :1] != UNKNOWN).float()
            t = (y[:, c] > 127).float()
            w = 1 + CLASS_WEIGHTS[name] * t
            if cm is not None and name in cm:
                w = w + CROSS * cm[name]
            if WORD_NEG and name in ("fingerprint", "code"):   # seed word pixels: extra weight on these negatives
                w = w + WORD_NEG * (y[:, WORD] > 127).float() * (1 - t)
            bce = F.binary_cross_entropy_with_logits(out[:, c], t, reduction="none") * w * keep
            terms[name] = (bce * kn).sum() / (kn.sum() * t.shape[1] * t.shape[2]).clamp(min=1)
            if ens:
                terms["e_" + name] = ENS_WEIGHT * (ens_kl(out, y, c) * w * keep * kn).sum() \
                    / (kn.sum() * t.shape[1] * t.shape[2]).clamp(min=1)
        on = (y[:, HEIGHT] > 0).float() * keep
        terms["height"] = height_loss(out, y, on)
        if ens:
            th = y[:, 12 + HEIGHT] / (8 * HEIGHT_SCALE)
            terms["e_height"] = ENS_WEIGHT * (torch.abs(out[:, HEIGHT] - th) * on).sum() / on.sum().clamp(min=1)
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
            b = F.binary_cross_entropy_with_logits(out[:, c], t, reduction="none") * (1 + CLASS_WEIGHTS[name] * t) * keep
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


def ens_kl(out, y, c):
    """--teacher-maps: per-pixel KL divergence between the probability of output channel c and that of the ensemble
    (y channel 12 + c: 128 + 10 x logit of the ensemble probability, haller.ensemble_targets)."""
    tl = (y[:, 12 + c] - 128) / 10
    return soft_bce(out[:, c], torch.sigmoid(tl), tl)


def soft_bce(logit, target, teacher_logit):
    """Binary cross entropy against a soft target minus the entropy of that target (a per-pixel KL divergence:
    0 when the student logit equals the teacher's), per pixel."""
    b = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    return b - F.binary_cross_entropy_with_logits(teacher_logit, target, reduction="none")


def losses_distill(out, y, tout, gt_words=False):
    """--teacher: start from the weights of the teacher (Haller-1) and keep
    its outputs. Channels 1 (number), 2 (card area), 8 (card kernel) and 9 (link) learn the teacher's probabilities
    on every page; channel 0 (word) learns the teacher's probabilities except on the fingerprint, check code and
    outside-text targets (dilated by NEW_CLASS_DILATE pixels), where it learns 0; channel 7 (height) learns the
    teacher's height on the teacher's word and number kernels and the target height on the fingerprint, code and
    outside-text kernels. Channels 3-6 and 10 learn the targets of the generator (reassigned channels). On the shards
    of --gt-shards (letters in boxes, where Haller-1 is weak), the word and height channels learn the targets.
    out, tout (B, 11, H, W): student and teacher outputs on the same augmented input; y (B, H, W, 12) uint8."""
    y = y.permute(0, 3, 1, 2).float()
    keep = (y[:, 11] < 128).float()
    pt = torch.sigmoid(tout)
    terms = {}
    new = torch.zeros_like(keep)
    for c in REASSIGNED[:3]:   # fingerprint, code, outside text, where the page has them
        kn = (y[:, c, :1, :1] != UNKNOWN).float()
        new = torch.maximum(new, (y[:, c] > 127).float() * kn)
    if NEW_CLASS_DILATE:
        k = 2 * NEW_CLASS_DILATE + 1
        new = F.max_pool2d(new[:, None], k, 1, NEW_CLASS_DILATE)[:, 0]
    if gt_words:
        t = (y[:, WORD] > 127).float()
        p = torch.sigmoid(out[:, WORD])
        bce = (F.binary_cross_entropy_with_logits(out[:, WORD], t, reduction="none") * keep).sum() / keep.sum().clamp(min=1)
        terms["word"] = bce * 5 + dice(p, t, keep)
    else:
        target = pt[:, WORD] * (1 - new)
        w = (1 + 3 * new) * keep
        terms["d_word"] = DISTILL * 5 * (soft_bce(out[:, WORD], target, tout[:, WORD].masked_fill(new > 0, -30.0))
                                         * w).sum() / keep.sum().clamp(min=1)
    terms["d_number"] = DISTILL * 5 * (soft_bce(out[:, NUMBER], pt[:, NUMBER], tout[:, NUMBER]) * keep).sum() \
        / keep.sum().clamp(min=1)
    for name, c in (("d_card", CARD), ("d_kernel", CARD_KERNEL), ("d_link", LINK)):
        terms[name] = DISTILL * 5 * soft_bce(out[:, c], pt[:, c], tout[:, c]).mean()
    known = (y[:, CARD_KERNEL, :1, :1] != UNKNOWN).float()
    t = (y[:, PARTIAL] > 127).float()
    bce = F.binary_cross_entropy_with_logits(out[:, PARTIAL], t, reduction="none") * (1 + 3 * t)
    terms["partial"] = (bce * known).sum() / (known.sum() * t.shape[1] * t.shape[2]).clamp(min=1)
    for name, c in zip(("fingerprint", "code", "outside", "crossed"), REASSIGNED):
        kn = (y[:, c, :1, :1] != UNKNOWN).float()
        t = (y[:, c] > 127).float()
        bce = F.binary_cross_entropy_with_logits(out[:, c], t, reduction="none") * (1 + CLASS_WEIGHTS[name] * t) * keep
        terms[name] = (bce * kn).sum() / (kn.sum() * t.shape[1] * t.shape[2]).clamp(min=1)
    has_h = (y[:, HEIGHT] > 0).float() * keep
    if gt_words:
        terms["height"] = height_loss(out, y, has_h)
    else:
        terms["height"] = height_loss(out, y, has_h * new)
        tk = ((pt[:, WORD] > 0.5) | (pt[:, NUMBER] > 0.5)).float() * (1 - new) * keep
        terms["d_height"] = DISTILL * (torch.abs(out[:, HEIGHT] - tout[:, HEIGHT]) * tk).sum() / tk.sum().clamp(min=1)
    return terms


@torch.no_grad()
def teacher_out(xb):
    """Outputs of the teacher (float32, no autocast) on the batch xb (B, 1, H, W) in 0-1."""
    with torch.autocast(xb.device.type, enabled=False):
        return folded_forward(TEACHER, xb.float())


@torch.no_grad()
def teacher_agreement(model, sets, device):
    """Per validation set: share of pixels where the student and the teacher agree on the sign of the logit, for the
    distilled channels (word, number, card, card kernel, link); _pos: intersection over union of their positive
    pixels; height_mad: mean absolute height difference on the teacher's word and number kernels."""
    model.eval()
    res = {}
    names = (("word", WORD), ("number", NUMBER), ("card", CARD), ("kernel", CARD_KERNEL), ("link", LINK))
    for name, (x, _) in sets.items():
        agree = {}
        hd, hn = 0.0, 0
        for i in range(0, len(x), 32):
            xb = torch.from_numpy(x[i:i + 32]).to(device).float().unsqueeze(1) / 255
            s, t = model(xb), teacher_out(xb)
            for n, c in names:
                sp, tp = s[:, c] > 0, t[:, c] > 0
                a = agree.setdefault(n, [0, 0])
                a[0] += int((sp == tp).sum())
                a[1] += sp.numel()
                a = agree.setdefault(n + "_pos", [0, 0])
                a[0] += int((sp & tp).sum())
                a[1] += int((sp | tp).sum())
            tk = (t[:, WORD] > 0) | (t[:, NUMBER] > 0)
            hd += float((s[:, HEIGHT] - t[:, HEIGHT]).abs()[tk].sum())
            hn += int(tk.sum())
        res[name] = {k: round(a / max(1, b), 4) for k, (a, b) in agree.items()}
        res[name]["height_mad"] = round(hd / max(1, hn), 4)
    model.train()
    return res


def freeze_bn(model):
    """--freeze-bn: batch normalization in evaluation mode (running statistics set by initialize())."""
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()


def reset_heads(model, channels, bias=-4.0):
    """Head rows of the given output channels drawn again (default initialization of a convolution), bias set to a
    rare-class prior."""
    fresh = torch.nn.Conv2d(model.head.in_channels, model.head.out_channels, 3, padding=1).to(model.head.weight.device)
    with torch.no_grad():
        for c in channels:
            model.head.weight[c].copy_(fresh.weight[c])
            model.head.bias[c] = bias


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
    a.add_argument("--class-weights", default="",
                   help="weights w of the reassigned class losses, (1 + w x target): e.g. code=30,crossed=10,fingerprint=8 "
                        "(default 3 for all); the rarest classes (check code: 0.04 %% of the pixels) need more")
    a.add_argument("--cross-penalty", type=float, default=0.0,
                   help="reassigned channels: extra weight on the negatives of each text channel (word, number, "
                        "fingerprint, code, outside) that lie on another text class (cross_masks); 0: off")
    a.add_argument("--kernel-neg", type=float, default=0.0,
                   help="extra weight w on the card kernel loss of the images without any card (false card kernels "
                        "on plain lists); 0: off")
    a.add_argument("--word-neg", type=float, default=0.0,
                   help="reassigned channels: extra weight w on the fingerprint and code losses at the pixels of the "
                        "seed words (word kernel target), which are negatives of these channels: a fingerprint or code "
                        "line next to the first or last word must not cover it (loss weight 1 + w); 0: off")
    a.add_argument("--task-uncertainty", action="store_true",
                   help="weigh the tasks by learned homoscedastic uncertainty (total_loss, Kendall et al. 2018)")
    a.add_argument("--drop-outputs", default="",
                   help="loss terms left out, comma separated (e.g. crossed,partial): ablation of outputs that the "
                        "harness does not use; their channels stay in the network, untrained")
    a.add_argument("--teacher", help="float weights (.npz, batch normalization folded) of a teacher detector: channels "
                   "0, 1, 2, 7, 8, 9 are distilled to its outputs (losses_distill); needs --channels reassigned, --fast")
    a.add_argument("--distill", type=float, default=1.0, help="weight of the distillation terms")
    a.add_argument("--teacher-maps", help="directory of the ensemble maps of the training shards "
                   "(haller.ensemble_targets): every output channel but the card area and the card kernel learns, besides "
                   "its target loss, a term toward the ensemble (KL per pixel with the weights of the target loss; L1 on "
                   "the height kernels for the height); needs --channels reassigned")
    a.add_argument("--ens-weight", type=float, default=1.0, help="weight of the terms toward the ensemble maps; with 1 "
                   "the gradient of each logit is that of a cross entropy toward the mean of the target and of the "
                   "ensemble probability, with twice the weight")
    a.add_argument("--gt-shards", default="", help="comma separated substrings of shard names whose word and height "
                   "channels learn the targets instead of the teacher (e.g. cases_)")
    a.add_argument("--reset-heads", default="", help="comma separated output channels whose head rows are drawn "
                   "again after --init (e.g. 3,4,5,6,10)")
    a.add_argument("--freeze-bn", action="store_true",
                   help="batch normalization kept in evaluation mode during training (running statistics, those set by "
                        "--init): the network started from folded weights computes exactly the function of those "
                        "weights from the first step (fine-tuning)")
    a.add_argument("--prefetch", type=int, default=2,
                   help="--fast: shards decompressed ahead of the one being trained on (host memory: about one shard "
                        "each, its maps included; 1 fits a training with --teacher-maps in 6 GB). The order of the "
                        "shards and the result do not depend on it")
    a.add_argument("--fast", action="store_true",
                   help="GPU-fed loop: shards decompressed ahead by --prefetch threads, each shard moved once to the device, "
                        "batches and augmentation drawn on the device, losses summed on the device")
    a = a.parse_args()
    global CHANNELS_MODE, LOSS_PACK, HEIGHT_LOG, CROSS, UNCERTAINTY, KERNEL_NEG
    KERNEL_NEG = a.kernel_neg
    global WORD_NEG
    WORD_NEG = a.word_neg
    CHANNELS_MODE = a.channels
    CROSS, UNCERTAINTY = a.cross_penalty, a.task_uncertainty
    DROP.update(filter(None, a.drop_outputs.split(",")))
    LOSS_PACK, HEIGHT_LOG = a.loss_pack, a.height_log
    global TEACHER, DISTILL, GT_SHARDS, TEACH_DIR, ENS_WEIGHT
    DISTILL = a.distill
    TEACH_DIR, ENS_WEIGHT = a.teacher_maps, a.ens_weight
    if TEACH_DIR and (a.channels != "reassigned" or a.loss_pack or a.teacher):
        raise SystemExit("--teacher-maps needs --channels reassigned, without --loss-pack nor --teacher")
    GT_SHARDS = tuple(filter(None, a.gt_shards.split(",")))
    if a.teacher:
        if a.channels != "reassigned" or not a.fast:
            raise SystemExit("--teacher needs --channels reassigned and --fast")
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        TEACHER = {k: torch.from_numpy(v).to(dev) for k, v in np.load(a.teacher).items() if k != "layers"}
    for kv in filter(None, a.class_weights.split(",")):
        k, v = kv.split("=")
        CLASS_WEIGHTS[k] = float(v)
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
    log_var = torch.zeros(len(TASKS), device=device, requires_grad=True) if UNCERTAINTY else None
    groups = [{"params": list(model.parameters())}] + ([{"params": [log_var], "weight_decay": 0.0}] if UNCERTAINTY else [])
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps + 10, pct_start=0.05)
    best = None
    t0 = time.time()
    for epoch in range(1, a.epochs + 1):
        order = rng.permutation(len(a.shards))
        sums, n = {}, 0
        for g in range(0, len(order), a.shards_in_memory):
            parts = [load(a.shards[k], True) for k in order[g:g + a.shards_in_memory]]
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
                loss = total_loss(terms, log_var)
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
        if log_var is not None:
            print("task weights " + " ".join(f"{t} {float(torch.exp(-w)):.3f}" for t, w in zip(TASKS, log_var)), flush=True)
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
    if a.reset_heads:
        reset_heads(model, [int(c) for c in a.reset_heads.split(",")])
    if a.freeze_bn:
        freeze_bn(model)
    val = {}
    for v in a.val:
        x, y = load(v)
        val[v.split("/")[-1]] = (x[:600], y[:600])
    if TEACHER is not None and val:
        print("teacher agreement at start " + json.dumps(teacher_agreement(model, val, device)), flush=True)
        if a.freeze_bn:
            freeze_bn(model)
    sizes = [shard_size(s) for s in a.shards]
    steps = a.epochs * sum(sizes) // a.batch
    log_var = torch.zeros(len(TASKS), device=device, requires_grad=True) if UNCERTAINTY else None
    groups = [{"params": list(model.parameters())}] + ([{"params": [log_var], "weight_decay": 0.0}] if UNCERTAINTY else [])
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps + 10, pct_start=0.05)
    t0 = time.time()
    if a.prefetch < 1:
        raise SystemExit("--prefetch must be at least 1")
    pool = ThreadPoolExecutor(a.prefetch)
    for epoch in range(1, a.epochs + 1):
        order = rng.permutation(len(a.shards))
        futs = [pool.submit(load, a.shards[k], True) for k in order[:a.prefetch]]
        sums, n = {}, 0
        for j in range(len(order)):
            x, y = futs[j].result()
            futs[j] = None
            xg = torch.from_numpy(x).to(device, non_blocking=True)
            yg = torch.from_numpy(y).to(device, non_blocking=True)
            del x, y
            if j + a.prefetch < len(order):
                futs.append(pool.submit(load, a.shards[order[j + a.prefetch]], True))
            perm = torch.randperm(len(xg), device=device, generator=gen)
            gt_words = any(g in a.shards[order[j]].split("/")[-1] for g in GT_SHARDS)
            for i in range(0, len(perm) - a.batch + 1, a.batch):
                idx = perm[i:i + a.batch]
                xb = xg[idx].float().unsqueeze(1) / 255
                yb = yg[idx]
                xa = augment_device(xb, gen)
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                    out = model(xa)
                if TEACHER is not None:
                    terms = losses_distill(out.float(), yb, teacher_out(xa), gt_words)
                else:
                    terms = losses(out.float(), yb)
                loss = total_loss(terms, log_var)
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
        if a.freeze_bn:
            freeze_bn(model)
        print(f"epoch {epoch}/{a.epochs} " + " ".join(f"{k} {float(v) / n:.4f}" for k, v in sums.items())
              + f" {time.time() - t0:.0f} s " + json.dumps({k: {m: round(u, 4) for m, u in r.items()}
                                                             for k, r in res.items()}), flush=True)
        if TEACHER is not None and val:
            print(f"teacher agreement epoch {epoch} " + json.dumps(teacher_agreement(model, val, device)), flush=True)
            if a.freeze_bn:
                freeze_bn(model)
        if log_var is not None:
            print("task weights " + " ".join(f"{t} {float(torch.exp(-w)):.3f}" for t, w in zip(TASKS, log_var)), flush=True)
        weights = ema.export(model) if ema else model.export()
        np.savez(a.out.replace(".npz", f"_e{epoch}.npz"), **weights)
        np.savez(a.out, **weights)


if __name__ == "__main__":
    main()
