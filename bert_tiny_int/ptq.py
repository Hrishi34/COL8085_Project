"""Feasibility study: how much accuracy does an integer-only BERT-tiny lose on SST-2?

Usage: python -I ptq.py --model-dir DIR --data-dir DIR [--pct 99.99] [--soft-s-log2 -8]

Everything runs in float64 as a *fake-quant* simulation: tensors are rounded onto
INT8 / INT16 grids at the points where the hardware would store them. The three
non-matmul kernels are real integer algorithms (int64 arithmetic), so their
approximation error is the real thing:
  * softmax : row-max subtraction, 2^-z * poly(p) exponential (I-BERT style), one
              reciprocal per row, 8-bit probabilities
  * layernorm: integer mean / variance / floor-sqrt / divide, per-channel dyadic gamma
  * gelu, tanh: lookup tables (256 entries for an INT8 input) -> evaluating the float
              function on the INT8 grid and rounding the result is exactly a LUT
This tells us whether INT8 BERT-tiny is viable. It is NOT yet the bit-exact reference
needed for the demo (that one must be pure integer, incl. requantization multipliers).

Ablation ladder (each row adds one thing): fp64 -> w8 -> +a8 -> +isoftmax / +iln -> full.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, BertForSequenceClassification

torch.set_grad_enabled(False)
DT = torch.float64
L, H, NH, FF = 2, 128, 2, 512
HD = H // NH
LN_EPS = 1e-12
EMB = ["bert.embeddings.word_embeddings.weight",
       "bert.embeddings.position_embeddings.weight",
       "bert.embeddings.token_type_embeddings.weight"]
SIXTEEN_BIT = ("emb_sum", ".res1", ".res2")

# ---------------------------------------------------------------- quantization helpers

def rnd(x):
    return torch.floor(x + 0.5)  # round half up, as a hardware adder would


def fq(x, scale, bits, signed=True):
    if signed:
        lo, hi = -(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1
    else:
        lo, hi = 0, 2 ** bits - 1
    return torch.clamp(rnd(x / scale), lo, hi) * scale


def quant_rows(Wm):  # per-output-channel symmetric INT8; Wm is (out, in)
    s = torch.clamp(Wm.abs().amax(dim=1, keepdim=True) / 127, min=1e-12)
    return fq(Wm, s, 8)


def quant_table(T):  # per-tensor INT8 for embedding tables
    return fq(T, T.abs().max() / 127, 8)


# ---------------------------------------------------------------- integer kernels

def isqrt(v):
    """exact floor(sqrt(v)) for non-negative int64 tensors"""
    s = torch.sqrt(v.to(DT)).floor().long()
    s = torch.where((s + 1) * (s + 1) <= v, s + 1, s)
    return torch.where(s * s > v, s - 1, s)


_A = 0.35815147                      # exp(p) ~ a (p + b)^2 + c on (-ln2, 0]
_B = 0.96963238 / (2 * _A)
_C = 1.0 - _A * _B * _B


def int_softmax(x, S, in_bits=16, out_bits=8, recip_bits=40):
    """softmax over the last dim. x: real scores. S: input grid step (INT16 input).
    Returns probabilities p/2^out_bits (p in 0..2^out_bits-1)."""
    qmax = 2 ** (in_bits - 1) - 1
    xi = torch.clamp(rnd(x / S), -qmax, qmax).long()
    xi = xi - xi.max(dim=-1, keepdim=True).values            # <= 0
    ln2 = int(math.floor(math.log(2) / S))
    b_i = int(math.floor(_B / S))
    c_i = int(math.floor(_C / (_A * S * S)))
    z = torch.div(-xi, ln2, rounding_mode="floor")           # x = -z*ln2 + p
    p = xi + z * ln2                                         # p in (-ln2, 0]
    poly = (p + b_i) ** 2 + c_i                              # exp(p) * 2^k, k set by S
    e = torch.clamp(poly >> torch.clamp(z, max=30), min=0)   # * 2^-z
    es = e.sum(dim=-1, keepdim=True)
    factor = torch.div(torch.tensor(1 << recip_bits), es, rounding_mode="floor")  # 1 divide / row
    sh = recip_bits - out_bits
    pi = torch.clamp((e * factor + (1 << (sh - 1))) >> sh, 0, 2 ** out_bits - 1)
    return pi.to(DT) / 2 ** out_bits


def int_layernorm(x, s_in, gamma, beta, s_out, F=12, mbits=16, in_bits=16):
    """x: real values lying on the INT16 grid s_in. Returns INT8-grid output * s_out."""
    qmax = 2 ** (in_bits - 1) - 1
    xi = torch.clamp(rnd(x / s_in), -qmax, qmax).long()
    N = xi.shape[-1]
    sh = int(math.log2(N))
    assert 2 ** sh == N
    mean = (xi.sum(-1, keepdim=True) + (N >> 1)) >> sh
    d = xi - mean
    var = ((d * d).sum(-1, keepdim=True) + (N >> 1)) >> sh
    std = torch.clamp(isqrt(var), min=1)
    n = torch.div(d << F, std, rounding_mode="trunc")        # normalised, F fractional bits
    G = gamma / s_out                                        # per-channel multiplier
    gmax = G.abs().max().item()
    SH = mbits - 1 - math.ceil(math.log2(gmax))
    if gmax * 2.0 ** SH >= 2 ** (mbits - 1):
        SH -= 1
    Mc = rnd(G * 2.0 ** SH).long()
    tot = F + SH
    Bc = rnd(beta / s_out * 2.0 ** tot).long()
    out = (n * Mc + Bc + (1 << (tot - 1))) >> tot
    return torch.clamp(out, -127, 127).to(DT) * s_out


def float_ln(x, g, b):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) / torch.sqrt(var + LN_EPS) * g + b


def gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


# ---------------------------------------------------------------- calibration recorder

class Rec:
    def __init__(self):
        self.mx, self.samp = {}, {}
        self.g = torch.Generator().manual_seed(0)

    def add(self, name, x):
        a = x.abs().flatten()
        self.mx[name] = max(self.mx.get(name, 0.0), a.max().item())
        if a.numel() > 4000:
            a = a[torch.randint(0, a.numel(), (4000,), generator=self.g)]
        self.samp.setdefault(name, []).append(a.numpy())

    def scales(self, pct):
        out, info = {}, {}
        for name, mx in self.mx.items():
            if name.endswith(".scores"):
                continue
            if name == "emb_sum" or name.endswith((".res1", ".res2")):
                out[name] = mx / 32767
                info[name] = (mx, mx, 16)
            else:
                pv = float(np.percentile(np.concatenate(self.samp[name]), pct))
                out[name] = max(pv, 1e-9) / 127
                info[name] = (mx, pv, 8)
        return out, info


# ---------------------------------------------------------------- the model

class Model:
    def __init__(self, sd, w8=False, a8=False, isoft=False, iln=False, qp=None, rec=None,
                 soft_S=2.0 ** -8):
        self.sd, self.a8, self.isoft, self.iln = sd, a8, isoft, iln
        self.qp, self.rec, self.soft_S = qp, rec, soft_S
        self.W = {}
        for k, v in sd.items():
            if k in EMB:
                self.W[k] = quant_table(v) if w8 else v
            elif v.ndim == 2:
                self.W[k] = quant_rows(v) if w8 else v
            else:
                self.W[k] = v

    def tq(self, name, x, bits=8):
        if self.rec is not None:
            self.rec.add(name, x)
            return x
        return fq(x, self.qp[name], bits) if self.a8 else x

    def lin(self, x, name):
        return x @ self.W[name + ".weight"].T + self.W[name + ".bias"]

    def ln(self, x, prefix, in_tap, out_tap):
        g, b = self.W[prefix + ".weight"], self.W[prefix + ".bias"]
        if self.iln and self.rec is None:
            return int_layernorm(x, self.qp[in_tap], g, b, self.qp[out_tap])
        return self.tq(out_tap, float_ln(x, g, b))

    def softmax(self, s):
        if self.rec is None and self.isoft:
            return int_softmax(s, self.soft_S)
        P = torch.softmax(s, -1)
        if self.rec is None and self.a8:
            P = fq(P, 2.0 ** -8, 8, signed=False)
        return P

    def forward(self, ids):
        n = ids.numel()
        W = self.W
        x = (W[EMB[0]][ids] + W[EMB[1]][:n] + W[EMB[2]][0])
        x = self.tq("emb_sum", x, 16)
        h = self.ln(x, "bert.embeddings.LayerNorm", "emb_sum", "emb_out")
        for l in range(L):
            p = f"bert.encoder.layer.{l}."
            q = self.tq(f"l{l}.q", self.lin(h, p + "attention.self.query"))
            k = self.tq(f"l{l}.k", self.lin(h, p + "attention.self.key"))
            v = self.tq(f"l{l}.v", self.lin(h, p + "attention.self.value"))
            qh, kh, vh = (t.view(n, NH, HD).transpose(0, 1) for t in (q, k, v))
            s = qh @ kh.transpose(1, 2) / math.sqrt(HD)       # 1/8: a shift in hardware
            if self.rec is not None:
                self.rec.add(f"l{l}.scores", s)
            ctx = (self.softmax(s) @ vh).transpose(0, 1).reshape(n, H)
            ctx = self.tq(f"l{l}.ctx", ctx)
            y = self.lin(ctx, p + "attention.output.dense")
            r = self.tq(f"l{l}.res1", h + y, 16)
            a = self.ln(r, p + "attention.output.LayerNorm", f"l{l}.res1", f"l{l}.ln1")
            u = self.tq(f"l{l}.ffn1", self.lin(a, p + "intermediate.dense"))
            g = self.tq(f"l{l}.gelu", gelu(u))                # LUT in hardware
            y2 = self.lin(g, p + "output.dense")
            r2 = self.tq(f"l{l}.res2", a + y2, 16)
            h = self.ln(r2, p + "output.LayerNorm", f"l{l}.res2", f"l{l}.ln2")
        pre = self.tq("pool_pre", self.lin(h[:1], "bert.pooler.dense"))
        t = torch.tanh(pre)                                   # LUT in hardware
        if self.a8 and self.rec is None:
            t = fq(t, 1 / 127, 8)
        return self.lin(t, "classifier")[0]


# ---------------------------------------------------------------- driver

def self_tests():
    assert (torch.tensor([-5]) >> 1).item() == -3, "right shift is not arithmetic"
    p = torch.linspace(-math.log(2), 0, 1001, dtype=DT)
    err = (_A * (p + _B) ** 2 + _C - torch.exp(p)).abs().max().item()
    print(f"[test] exp polynomial max abs error on (-ln2,0]: {err:.4f}")
    g = torch.Generator().manual_seed(1)
    sc = torch.randn(2, 40, 40, generator=g, dtype=DT) * 3
    err = (int_softmax(sc, 2.0 ** -8) - torch.softmax(sc, -1)).abs().max().item()
    print(f"[test] int_softmax max abs prob error vs float: {err:.4f} (8-bit LSB = {2**-8:.4f})")
    x = torch.randn(30, 128, generator=g, dtype=DT)
    x[:, 5] *= 12                                              # an outlier channel
    gam, bet = torch.rand(128, generator=g, dtype=DT) + 0.5, torch.randn(128, generator=g, dtype=DT) * 0.2
    s_in = x.abs().max().item() / 32767
    xq = fq(x, s_in, 16)
    ref = float_ln(xq, gam, bet)
    s_out = ref.abs().max().item() / 127
    err = ((int_layernorm(xq, s_in, gam, bet, s_out) - fq(ref, s_out, 8)).abs().max().item()) / s_out
    print(f"[test] int_layernorm max error vs float+round: {err:.2f} output LSB")


def encode(tok, rows):
    return [(tok(r["sentence"], truncation=True, max_length=128, return_tensors="pt")["input_ids"][0],
             r["label"]) for r in rows]


def evaluate(model, data):
    logits = torch.stack([model.forward(ids) for ids, _ in data])
    labels = torch.tensor([y for _, y in data])
    return logits, (logits.argmax(-1) == labels).double().mean().item() * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--pct", type=float, default=99.99, help="percentile for INT8 activation scales")
    ap.add_argument("--soft-s-log2", type=int, default=-8, help="softmax input grid step = 2^this")
    ap.add_argument("--out", default=None, help="write results json here")
    a = ap.parse_args()
    mdir, ddir = Path(a.model_dir), Path(a.data_dir)

    self_tests()
    tok = AutoTokenizer.from_pretrained(mdir)
    rd = lambda f: [json.loads(l) for l in open(ddir / f)]
    val, cal = encode(tok, rd("val.jsonl")), encode(tok, rd("calib.jsonl"))
    lens = np.array([len(i) for i, _ in val])
    print(f"[data] val={len(val)} calib={len(cal)}; val token length mean={lens.mean():.1f} "
          f"p50={np.percentile(lens,50):.0f} p90={np.percentile(lens,90):.0f} "
          f"p99={np.percentile(lens,99):.0f} max={lens.max()}")

    sd = {k: v.to(DT) for k, v in load_file(str(mdir / "model.safetensors")).items()}
    hf = BertForSequenceClassification.from_pretrained(mdir).eval()
    hf_logits = torch.cat([hf(input_ids=i[None]).logits for i, _ in val]).to(DT)
    labels = torch.tensor([y for _, y in val])
    hf_acc = (hf_logits.argmax(-1) == labels).double().mean().item() * 100
    hf_pred = hf_logits.argmax(-1)

    rec = Rec()
    cal_model = Model(sd, rec=rec)
    for ids, _ in cal:
        cal_model.forward(ids)
    sc_range = max(rec.mx[f"l{l}.scores"] for l in range(L))
    print(f"[calib] max |attention score| seen = {sc_range:.1f}; softmax INT16 grid 2^{a.soft_s_log2} "
          f"covers +-{32767 * 2.0 ** a.soft_s_log2:.0f}")

    def run(label, pct=a.pct, **flags):
        qp, _ = rec.scales(pct)
        m = Model(sd, qp=qp, soft_S=2.0 ** a.soft_s_log2, **flags)
        lg, acc = evaluate(m, val)
        agree = (lg.argmax(-1) == hf_pred).double().mean().item() * 100
        dl = (lg - hf_logits).abs().mean().item()
        print(f"{label:<34s} acc {acc:6.2f}%   agree-with-FP32 {agree:6.2f}%   mean|dlogit| {dl:7.4f}")
        return dict(config=label, pct=pct, acc=acc, agree=agree, dlogit=dl)

    print(f"\nHF FP32 reference: acc {hf_acc:.2f}% on {len(val)} SST-2 validation sentences "
          f"(model card: 83.7%)")
    res = [dict(config="HF FP32", acc=hf_acc)]
    print(f"\nablation ladder (INT8 activation scale = {a.pct} percentile of |x|):")
    res.append(run("fp64 reimplementation"))
    res.append(run("w8", w8=True))
    res.append(run("w8 + a8", w8=True, a8=True))
    res.append(run("w8 + a8 + int softmax", w8=True, a8=True, isoft=True))
    res.append(run("w8 + a8 + int layernorm", w8=True, a8=True, iln=True))
    res.append(run("FULL: w8 + a8 + isoft + iln", w8=True, a8=True, isoft=True, iln=True))
    print("\nunits in isolation (everything else float):")
    res.append(run("int softmax only", isoft=True))
    res.append(run("int layernorm only", iln=True))
    print("\nFULL config vs INT8 activation clipping percentile:")
    for pct in (100.0, 99.999, 99.99, 99.9, 99.5):
        res.append(run(f"FULL @ pct {pct}", pct=pct, w8=True, a8=True, isoft=True, iln=True))

    _, info = rec.scales(a.pct)
    print("\ncalibration taps (max |x|, percentile |x|, bits) -> ratio shows outliers:")
    for k, (mx, pv, bits) in info.items():
        print(f"  {k:<10s} max {mx:9.3f}  p{a.pct} {pv:9.3f}  ratio {mx / max(pv, 1e-9):6.1f}  {bits}b")

    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
