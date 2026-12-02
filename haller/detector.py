"""
Word detector (Haller-1-det prototype): a small fully convolutional network
that finds the handwritten words, the line numbers and the seed cards on a
photo reduced to 288 x 384 pixels (portrait, grayscale).

Outputs, at half the input resolution (144 x 192), one map per channel:
  0 word kernel: central band of every word box (40 % of its height, ends
    moved in by a quarter of the height), so that neighboring words stay apart;
  1 number kernel: the same for line numbers, handwritten or printed;
  2 card: light inner area of an official seed card;
  3-6 card corners: top left, top right, bottom right, bottom left of that
    area (Gaussian peaks), in the reading orientation of the card;
  7 height of the word or number box, on the kernels (output pixels / 8);
  8 card kernel: card area shrunk to 88 % around its center, so that cards
    side by side on a sheet stay apart;
  9 link: band from the center of a line number to the start of its word;
  10 partial word: kernel of a word cut by the frame or partly hidden (finger,
    pen, glare, hard shadow), also marked in channel 0.
Channels 0-6 and 8-10 are logits, channel 7 a value.

Layers: 3x3 convolutions with batch normalization folded at export, ReLU,
2x2 max pooling, nearest upsampling and channel concatenation, which are the
operations of SeedSigner's integer word network (16-bit weights, 12-bit
activations) plus upsampling and concatenation.
"""
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT_SIZE = (288, 384)   # width, height
OUTPUT_SIZE = (144, 192)
CHANNELS = 11
WORD, NUMBER, CARD, CORNERS, HEIGHT, CARD_KERNEL, LINK, PARTIAL = 0, 1, 2, (3, 4, 5, 6), 7, 8, 9, 10
# Detector with reassigned channels (same network): channels 3-6
# hold the fingerprint line (prefix included), the check code line, the text outside the list (titles, notes,
# security words, hints, printed text) and the crossed-out words, instead of the card corners; channel 0 holds the
# words of the seed only; channel 7 the height of every text kernel.
FINGERPRINT, CODE, OUTSIDE, CROSSED = REASSIGNED = (3, 4, 5, 6)
HEIGHT_SCALE = 8.0

# (name, input tensors, output channels, max pooling after the convolution)
# Tensors: "x" is the input; every layer output is named after the layer;
# "up:<name>" is a layer output upsampled by 2.
LAYERS = (
    ("e1", ("x",), 8, True),        # 1/2
    ("e2", ("e1",), 16, True),      # 1/4
    ("e3", ("e2",), 32, True),      # 1/8
    ("e4", ("e3",), 48, True),      # 1/16
    ("e5", ("e4",), 64, False),
    ("e6", ("e5",), 64, False),
    ("e7", ("e6",), 64, True),      # 1/32
    ("e8", ("e7",), 64, False),
    ("d4", ("e6", "up:e8"), 32, False),   # 1/16
    ("d3", ("e3", "up:d4"), 32, False),   # 1/8
    ("d2", ("e2", "up:d3"), 16, False),   # 1/4
    ("d1", ("e1", "up:d2"), 8, False),    # 1/2
)
HEAD_INPUT = "d1"


def scaled(f: float) -> tuple:
    """LAYERS with every width multiplied by f."""
    return tuple((n, i, max(1, round(c * f)), p) for n, i, c, p in LAYERS)


def resized(widths) -> tuple:
    """LAYERS with the given output widths, in the order of LAYERS."""
    return tuple((n, i, c, p) for (n, i, _, p), c in zip(LAYERS, widths))


# Variants for capacity trials. Those that keep the topology of LAYERS with widths that are multiples of 4 (all but
# deep) are quantized by this module (layers read from the weights) and read by the C library, which takes the channel
# counts from the weights.
ARCHS = {
    # head reading 24 channels of d1 instead of 8 (d1 as wide as its input e1 + up(d2)); 1.45 times the
    # multiply-accumulates
    "head24": resized([c for _, _, c, _ in LAYERS[:-1]] + [24]),
    # every width multiplied by about sqrt(2), rounded to a multiple of 4: 2.03 times the multiply-accumulates
    "wide": resized([max(4, round(c * 2 ** 0.5 / 4) * 4) for _, _, c, _ in LAYERS]),
    "base": LAYERS,
    "w15": scaled(1.5),
    "w2": scaled(2.0),
    # one more convolution at each level of the encoder below 1/4 (1/8, 1/16, 1/32)
    "deep": LAYERS[:3] + (("e3b", ("e3",), 32, False), ("e4", ("e3b",), 48, True), ("e4b", ("e4",), 48, False),
                          ("e5", ("e4b",), 64, False)) + LAYERS[5:8] + (("e8b", ("e8",), 64, False),
                          ("d4", ("e6", "up:e8b"), 32, False)) + LAYERS[9:],
}



def model_layers(weights: dict) -> tuple:
    """Layers of an exported or quantized model (its `layers` array, written by DetNet.export), LAYERS without it."""
    if "layers" not in weights:
        return LAYERS
    d = json.loads(str(np.asarray(weights["layers"]).reshape(-1)[0]))   # 0-d when exported, (1,) once quantized
    if d[-1] != [HEAD_INPUT]:
        raise ValueError(f"head input {d[-1]} (expected {HEAD_INPUT})")
    return tuple((n, tuple(i), c, bool(p)) for n, i, c, p in d[:-1])



def layer_inputs(name):
    return dict((n, i) for n, i, _, _ in LAYERS)[name]



class DetNet(nn.Module):
    def __init__(self, arch: str = "base"):
        super().__init__()
        self.layers = ARCHS[arch]
        channels = {"x": 1}
        self.blocks = nn.ModuleDict()
        for name, inputs, out, _ in self.layers:
            c = sum(channels[i.split(":")[-1]] for i in inputs)
            self.blocks[name] = nn.Sequential(nn.Conv2d(c, out, 3, padding=1, bias=False), nn.BatchNorm2d(out), nn.ReLU())
            channels[name] = out
        self.head = nn.Conv2d(channels[HEAD_INPUT], CHANNELS, 3, padding=1)


    def forward(self, x):
        t = {"x": x}
        for name, inputs, _, pool in self.layers:
            y = self.blocks[name](torch.cat([fetch(t, i) for i in inputs], 1))
            t[name] = F.max_pool2d(y, 2) if pool else y
        return self.head(t[HEAD_INPUT])


    def export(self) -> dict:
        weights = {}
        for name, _, _, _ in self.layers:
            conv, bn = self.blocks[name][0], self.blocks[name][1]
            s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            weights[name + ".weight"] = (conv.weight * s.view(-1, 1, 1, 1)).detach().cpu().numpy()
            weights[name + ".bias"] = (bn.bias - bn.running_mean * s).detach().cpu().numpy()
        weights["head.weight"] = self.head.weight.detach().cpu().numpy()
        weights["head.bias"] = self.head.bias.detach().cpu().numpy()
        weights = {k: v.astype(np.float32) for k, v in weights.items()}
        weights["layers"] = np.array(json.dumps([[n, list(i), c, p] for n, i, c, p in self.layers] + [[HEAD_INPUT]]))
        return weights



def fetch(t, name):
    if name.startswith("up:"):
        return F.interpolate(t[name[3:]], scale_factor=2, mode="nearest")
    return t[name]



def folded_forward(weights: dict, x: torch.Tensor, activations: dict = None, layers=LAYERS) -> torch.Tensor:
    """Output maps of the exported model (torch tensors); x in 0-1, (N, 1, 384, 288)."""
    t = {"x": x}
    for name, inputs, _, pool in layers:
        y = F.relu(F.conv2d(torch.cat([fetch(t, i) for i in inputs], 1), weights[name + ".weight"],
                            weights[name + ".bias"], padding=1))
        t[name] = F.max_pool2d(y, 2) if pool else y
    if activations is not None:
        activations.update(t)
    return F.conv2d(t[HEAD_INPUT], weights["head.weight"], weights["head.bias"], padding=1)



def count_parameters(weights: dict) -> int:
    return int(sum(v.size for k, v in weights.items() if k != "layers"))



def multiply_accumulates(layers=LAYERS) -> int:
    """Multiply-accumulates of one inference."""
    w, h = INPUT_SIZE
    size, channels, total = {"x": (w, h)}, {"x": 1}, 0
    for name, inputs, out, pool in layers:
        first = inputs[0].split(":")[-1]
        sw, sh = size[first] if not inputs[0].startswith("up:") else (size[first][0] * 2, size[first][1] * 2)
        c = sum(channels[i.split(":")[-1]] for i in inputs)
        total += sw * sh * 9 * c * out
        size[name] = (sw // 2, sh // 2) if pool else (sw, sh)
        channels[name] = out
    sw, sh = size[HEAD_INPUT]
    return total + sw * sh * 9 * channels[HEAD_INPUT] * CHANNELS



# ---------- quantization (same arithmetic as native/handwriting.c) ----------

AMAX = 2047
SHIFT = 16
INPUT_SCALE = 2040.0     # gray level g -> g << 3



def calibrate(weights: dict, images: np.ndarray, percentile: float = 99.99) -> dict:
    """a_max of every layer output over a batch of photos (N, 384, 288) uint8."""
    layers = model_layers(weights)
    w = {k: torch.from_numpy(v) for k, v in weights.items() if k != "layers"}
    acts = {}
    with torch.no_grad():
        for i in range(0, len(images), 16):
            t = {}
            folded_forward(w, torch.from_numpy(images[i:i + 16, None].astype(np.float32) / 255), t, layers)
            for name, _, _, _ in layers:
                v = t[name].numpy().ravel()
                acts.setdefault(name, []).append(v[np.random.default_rng(i).choice(len(v), min(len(v), 200000))])
    return {k: float(np.percentile(np.concatenate(v), percentile)) for k, v in acts.items()}



def calibrate_channels(weights: dict, images: np.ndarray, percentile: float = 99.99) -> dict:
    """a_max of every output channel of every layer over a batch of photos (N, 384, 288) uint8: one array per layer,
    at least 1e-3 (the per-channel quantization of the detector shipped on 21/11/2026)."""
    layers = model_layers(weights)
    w = {k: torch.from_numpy(v) for k, v in weights.items() if k != "layers"}
    acts = {}
    with torch.no_grad():
        for i in range(0, len(images), 16):
            t = {}
            folded_forward(w, torch.from_numpy(images[i:i + 16, None].astype(np.float32) / 255), t, layers)
            for name, _, _, _ in layers:
                v = t[name].permute(1, 0, 2, 3).reshape(t[name].shape[1], -1).numpy()
                sel = np.random.default_rng(i).choice(v.shape[1], min(v.shape[1], 50000))
                acts.setdefault(name, []).append(v[:, sel])
    return {k: np.maximum(np.percentile(np.concatenate(v, 1), percentile, axis=1), 1e-3) for k, v in acts.items()}



def quantize(weights: dict, amax: dict) -> dict:
    """Integer model: <layer>.weight (O, 3, 3, C) int16, .bias int32, .mul int32 (16 fractional bits);
    head.weight int16, head.scale and head.bias float32; amax per layer (its largest channel when the ranges are
    given per channel). `amax[layer]`: a number (one output scale per layer) or an array of one range per output
    channel (one output scale per channel; the next layer takes the scale of each of its input channels in its
    weights, so the integer format and the C library are the same)."""
    layers = model_layers(weights)
    scale = {"x": INPUT_SCALE}
    out = {}

    def quant_conv(name, inputs):
        w = weights[name + ".weight"].astype(np.float64)
        b = weights[name + ".bias"].astype(np.float64)
        s_in = np.concatenate([np.broadcast_to(scale[i.split(":")[-1]], (weights_in_channels(i),)) for i in inputs])
        w_eff = w / s_in[None, :, None, None]
        o = w.shape[0]
        sw = AMAX / np.maximum(np.abs(w_eff.reshape(o, -1)).max(1), 1e-12)
        out[name + ".weight"] = np.round(w_eff * sw[:, None, None, None]).transpose(0, 2, 3, 1).astype(np.int16)
        return sw, b

    channels = {"x": 1}
    for name, inputs, c, _ in layers:
        channels[name] = c

    def weights_in_channels(i):
        return channels[i.split(":")[-1]]

    for name, inputs, _, _ in layers:
        sw, b = quant_conv(name, inputs)
        r = amax[name]
        s_out = AMAX / (np.maximum(r, 1e-6) if isinstance(r, np.ndarray) else max(r, 1e-6))
        out[name + ".bias"] = np.round(b * sw).astype(np.int32)
        out[name + ".mul"] = np.round(s_out / sw * (1 << SHIFT)).astype(np.int32)
        scale[name] = s_out
    sw, b = quant_conv("head", (HEAD_INPUT,))
    out["head.scale"] = (1.0 / sw).astype(np.float32)
    out["head.bias"] = b.astype(np.float32)
    out["amax"] = np.array([np.max(amax[n]) for n, _, _, _ in layers], np.float32)
    out["layers"] = weights["layers"]
    return {k: np.ascontiguousarray(v) for k, v in out.items()}



def integer_forward(q: dict, image: np.ndarray) -> np.ndarray:
    """Reference of the integer computation in numpy (slow): output maps (CHANNELS, 192, 144) of a photo (384, 288)."""
    t = {"x": image.astype(np.int64)[:, :, None] << 3}

    def conv(x, w):
        h, wd, _ = x.shape
        p = np.pad(x, ((1, 1), (1, 1), (0, 0)))
        acc = np.zeros((h, wd, w.shape[0]), np.int64)
        for dy in range(3):
            for dx in range(3):
                acc += p[dy:dy + h, dx:dx + wd] @ w[:, dy, dx, :].T.astype(np.int64)
        return acc

    def get(name):
        if name.startswith("up:"):
            return t[name[3:]].repeat(2, 0).repeat(2, 1)
        return t[name]

    for name, inputs, _, pool in model_layers(q):
        acc = conv(np.concatenate([get(i) for i in inputs], 2), q[name + ".weight"]) + q[name + ".bias"]
        if pool:
            h, w, c = acc.shape
            acc = acc.reshape(h // 2, 2, w // 2, 2, c).max((1, 3))
        v = (acc * q[name + ".mul"] + (1 << (SHIFT - 1))) >> SHIFT
        t[name] = np.where(acc > 0, np.minimum(v, AMAX), 0)
    acc = conv(t[HEAD_INPUT], q["head.weight"])
    # float32 products and sums, as in the C library
    return (acc.astype(np.float32) * q["head.scale"] + q["head.bias"]).transpose(2, 0, 1)



def main():
    """python -m haller.detector MODEL.npz SHARD.npz OUT.npz [--count N] [--per-channel] [--ranges R.npz]
    [--save-ranges R.npz]: quantized detector, calibrated on COUNT photos of a training shard, or with given
    activation ranges."""
    import argparse
    a = argparse.ArgumentParser()
    a.add_argument("model")
    a.add_argument("shard")
    a.add_argument("out")
    a.add_argument("--count", type=int, default=400)
    a.add_argument("--per-channel", action="store_true",
                   help="one activation range per output channel instead of one per layer")
    a.add_argument("--ranges", help="activation ranges used instead of calibrating them: per layer, any .npz with an "
                                    "`amax` array in the order of LAYERS (quantized weights); per channel "
                                    "(--per-channel), an .npz with one array per layer, named after it (--save-ranges); "
                                    "the calibrated ranges are still printed for comparison")
    a.add_argument("--save-ranges", help="writes the ranges used, per channel: one array per layer")
    a = a.parse_args()
    d = np.load(a.model)
    weights = {k: d[k] for k in d.files}
    images = np.load(a.shard)["x"][:a.count]
    layers = model_layers(weights)
    if a.per_channel:
        amax = calibrate_channels(weights, images)
        print("amax (largest channel)", {k: round(float(v.max()), 3) for k, v in amax.items()})
        if a.ranges:
            r = np.load(a.ranges)
            given = {n: r[n] for n, _, _, _ in layers}
            print("ranges of", a.ranges, "largest difference",
                  max(float(np.abs(amax[n] - given[n]).max()) for n in given))
            amax = given
        if a.save_ranges:
            np.savez(a.save_ranges, **amax)
    else:
        amax = calibrate(weights, images)
        print("amax", {k: round(v, 3) for k, v in amax.items()})
        if a.ranges:
            given = np.load(a.ranges)["amax"].astype(np.float32)
            calibrated = np.array([amax[n] for n, _, _, _ in layers], np.float32)
            amax = {n: float(v) for (n, _, _, _), v in zip(layers, given)}
            print("amax of", a.ranges, {k: round(v, 3) for k, v in amax.items()},
                  "largest difference", float(np.abs(calibrated - given).max()))
    np.savez(a.out, **quantize(weights, amax))


if __name__ == "__main__":
    main()
