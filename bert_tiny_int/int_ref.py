"""Bit-exact integer reference for BERT-tiny (SST-2), plus export of everything an RTL
testbench needs.

Usage: python -I int_ref.py --model-dir DIR --data-dir DIR --out-dir DIR

Layout of this file
  1. build_spec()  : the ONLY place floats are used. Turns calibrated scales into integers
                     (multiplier M, shift SH), integer weights/biases and lookup tables.
  2. IntBert       : integer-only inference (int64 tensors, no float ops). This is the
                     reference the hardware has to match bit for bit.
  3. py_forward()  : a second, deliberately slow implementation in plain Python ints,
                     used to cross-check IntBert (a bug copied into RTL is the worst kind).
  4. audit + export: widest value seen at every point, .mem files, params, test vectors.

Conventions (these ARE the hardware spec)
  * every rescale is   out = clamp( (acc*M + 2^(SH-1)) >> SH )   - round half up, >> is an
    arithmetic shift (floor), M is an unsigned 24-bit multiplier, SH is a per-layer shift
  * INT8 range is [-127,127] (never -128), INT16 range is [-32767,32767]
  * sequence length n is variable (1..64); no padding, so no attention mask is needed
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ptq  # noqa: E402
from ptq import DT, EMB, H, HD, L, NH, rnd  # noqa: E402

torch.set_grad_enabled(False)
I64 = torch.int64
MB = 24        # bits of the rescale multiplier M
F_LN = 12      # fractional bits of the normalised value inside LayerNorm
LN_MB = 16     # bits of the LayerNorm gamma multiplier
RECIP = 40     # numerator bits of the softmax reciprocal (one divide per row)
SM_OUT = 8     # softmax probability bits (unsigned, value p/256)
N_MAX = 64


# =============================================================== 1. build the spec (floats live here only)

def pick(r, mb=MB):
    """real multipliers r -> integers M (one per entry) and ONE shared shift SH so r ~= M/2^SH
    and the largest M has exactly mb bits."""
    r = np.atleast_1d(np.asarray(r, dtype=np.float64))
    _, e = math.frexp(float(r.max()))
    SH = mb - e
    M = np.round(r * 2.0 ** SH).astype(np.int64)
    if M.max() >= 2 ** mb:
        SH -= 1
        M = np.round(r * 2.0 ** SH).astype(np.int64)
    return torch.tensor(M, dtype=I64), int(SH)


def lin_spec(sd, name, s_x, s_out):
    """INT8 weights (per output channel scale), INT32 bias on the accumulator grid,
    per-channel multiplier M_c that maps accumulator -> output grid s_out."""
    Wf, bf = sd[name + ".weight"], sd[name + ".bias"]
    s_w = torch.clamp(Wf.abs().amax(dim=1) / 127, min=1e-12)
    Wi = torch.clamp(rnd(Wf / s_w[:, None]), -127, 127).to(I64)
    bi = rnd(bf / (s_x * s_w)).to(I64)
    M, SH = pick((s_x * s_w / s_out).numpy())
    return dict(W=Wi, b=bi, M=M, SH=SH)


def ln_spec(sd, prefix, s_out):
    g, b = sd[prefix + ".weight"], sd[prefix + ".bias"]
    G = g / s_out
    gmax = G.abs().max().item()
    SH = LN_MB - 1 - math.ceil(math.log2(gmax))
    if gmax * 2.0 ** SH >= 2 ** (LN_MB - 1):
        SH -= 1
    tot = F_LN + SH
    return dict(Mc=rnd(G * 2.0 ** SH).to(I64), Bc=rnd(b / s_out * 2.0 ** tot).to(I64), SH=SH)


def softmax_spec(soft_log2):
    S = 2.0 ** soft_log2
    return dict(ln2=int(math.floor(math.log(2) / S)), b=int(math.floor(ptq._B / S)),
                c=int(math.floor(ptq._C / (ptq._A * S * S))))


def lut(fn, s_in, s_out):
    """255-entry table indexed by (x+127) for an INT8 input x"""
    xs = torch.arange(-127, 128, dtype=DT) * s_in
    return torch.clamp(rnd(fn(xs) / s_out), -127, 127).to(I64)


def build_spec(sd, qp, s_logit, soft_log2):
    sp = {}
    s_tab = [sd[k].abs().max().item() / 127 for k in EMB]
    tabs = [torch.clamp(rnd(sd[k] / s), -127, 127).to(I64) for k, s in zip(EMB, s_tab)]
    M, SH = pick([s / qp["emb_sum"] for s in s_tab])
    sp["emb"] = dict(Wd=tabs[0], P=tabs[1], T=tabs[2], M=M, SH=SH)
    sp["emb_ln"] = ln_spec(sd, "bert.embeddings.LayerNorm", qp["emb_out"])
    s_h = qp["emb_out"]
    sp["layers"] = []
    for l in range(L):
        p, d = f"bert.encoder.layer.{l}.", {}
        d["q"] = lin_spec(sd, p + "attention.self.query", s_h, qp[f"l{l}.q"])
        d["k"] = lin_spec(sd, p + "attention.self.key", s_h, qp[f"l{l}.k"])
        d["v"] = lin_spec(sd, p + "attention.self.value", s_h, qp[f"l{l}.v"])
        M, SH = pick([qp[f"l{l}.q"] * qp[f"l{l}.k"] / math.sqrt(HD) / 2.0 ** soft_log2])
        d["score"] = dict(M=int(M[0]), SH=SH)
        d["softmax"] = softmax_spec(soft_log2)
        M, SH = pick([2.0 ** -SM_OUT * qp[f"l{l}.v"] / qp[f"l{l}.ctx"]])
        d["pv"] = dict(M=int(M[0]), SH=SH)
        d["o"] = lin_spec(sd, p + "attention.output.dense", qp[f"l{l}.ctx"], qp[f"l{l}.res1"])
        M, SH = pick([s_h / qp[f"l{l}.res1"]])
        d["res1_h"] = dict(M=int(M[0]), SH=SH)
        d["ln1"] = ln_spec(sd, p + "attention.output.LayerNorm", qp[f"l{l}.ln1"])
        s_a = qp[f"l{l}.ln1"]
        d["f1"] = lin_spec(sd, p + "intermediate.dense", s_a, qp[f"l{l}.ffn1"])
        d["gelu"] = lut(ptq.gelu, qp[f"l{l}.ffn1"], qp[f"l{l}.gelu"])
        d["f2"] = lin_spec(sd, p + "output.dense", qp[f"l{l}.gelu"], qp[f"l{l}.res2"])
        M, SH = pick([s_a / qp[f"l{l}.res2"]])
        d["res2_a"] = dict(M=int(M[0]), SH=SH)
        d["ln2"] = ln_spec(sd, p + "output.LayerNorm", qp[f"l{l}.ln2"])
        s_h = qp[f"l{l}.ln2"]
        sp["layers"].append(d)
    sp["pool"] = lin_spec(sd, "bert.pooler.dense", s_h, qp["pool_pre"])
    sp["tanh"] = lut(torch.tanh, qp["pool_pre"], 1 / 127)
    sp["cls"] = lin_spec(sd, "classifier", 1 / 127, s_logit)
    sp["s_logit"] = s_logit
    return sp


# =============================================================== 2. integer-only inference

def isqrt(v):
    """exact floor(sqrt(v)), one result bit per step from the top (what an RTL unit would do)"""
    assert int(v.max()) < 2 ** 42
    r = torch.zeros_like(v)
    for b in range(20, -1, -1):
        t = r | (1 << b)
        r = torch.where(t * t <= v, t, r)
    return r


def rq(acc, M, SH, lo, hi):
    return torch.clamp((acc * M + (1 << (SH - 1))) >> SH, lo, hi)


class IntBert:
    def __init__(self, sp):
        self.sp = sp

    # -- kernels -------------------------------------------------------------------
    def lin(self, x, s, lo, hi, name):
        acc = x @ s["W"].T + s["b"]
        if self.audit is not None:
            self._note(name + ".acc", acc)
            self._note(name + ".acc*M", acc * s["M"])
        return rq(acc, s["M"], s["SH"], lo, hi)

    def ln(self, x, c, name):
        N = x.shape[-1]
        mean = (x.sum(-1, keepdim=True) + (N >> 1)) >> 7              # N = 128
        d = x - mean
        var = ((d * d).sum(-1, keepdim=True) + (N >> 1)) >> 7
        self._note(name + ".var", var)
        std = torch.clamp(isqrt(var), min=1)
        n = torch.div(d << F_LN, std, rounding_mode="trunc")          # |n| has F_LN fraction bits
        self._note(name + ".norm", n)
        tot = F_LN + c["SH"]
        if self.audit is not None:
            self._note(name + ".norm*Mc+Bc", n * c["Mc"] + c["Bc"])
        return torch.clamp((n * c["Mc"] + c["Bc"] + (1 << (tot - 1))) >> tot, -127, 127)

    def softmax(self, sc, c, name):
        xi = sc - sc.max(-1, keepdim=True).values                     # <= 0
        z = torch.div(-xi, c["ln2"], rounding_mode="floor")           # x = -z*ln2 + p
        p = xi + z * c["ln2"]
        poly = (p + c["b"]) ** 2 + c["c"]
        self._note(name + ".poly", poly)
        e = torch.clamp(poly >> torch.clamp(z, max=30), min=0)
        es = e.sum(-1, keepdim=True)
        self._note(name + ".expsum", es)
        factor = torch.div(torch.tensor(1 << RECIP), es, rounding_mode="floor")
        sh = RECIP - SM_OUT
        return torch.clamp((e * factor + (1 << (sh - 1))) >> sh, 0, 2 ** SM_OUT - 1)

    # -- bookkeeping ---------------------------------------------------------------
    def _note(self, name, t):
        if self.audit is not None:
            self.audit[name] = max(self.audit.get(name, 0), int(t.abs().max()))

    def _tap(self, name, t):
        assert t.dtype == I64, f"{name} is {t.dtype}: float leaked into the integer path"
        self._note(name, t)
        if self.taps is not None:
            self.taps[name] = t.clone()
        return t

    # -- the network ---------------------------------------------------------------
    def forward(self, ids, taps=None, audit=None):
        self.taps, self.audit = taps, audit
        sp, n = self.sp, ids.numel()
        e = sp["emb"]
        x = (e["Wd"][ids] * e["M"][0] + e["P"][:n] * e["M"][1] + e["T"][0] * e["M"][2]
             + (1 << (e["SH"] - 1))) >> e["SH"]
        x = self._tap("emb_sum", torch.clamp(x, -32767, 32767))
        h = self._tap("emb_out", self.ln(x, sp["emb_ln"], "emb_ln"))
        for l, d in enumerate(sp["layers"]):
            q = self._tap(f"l{l}.q", self.lin(h, d["q"], -127, 127, f"l{l}.q"))
            k = self._tap(f"l{l}.k", self.lin(h, d["k"], -127, 127, f"l{l}.k"))
            v = self._tap(f"l{l}.v", self.lin(h, d["v"], -127, 127, f"l{l}.v"))
            scs, prs, ctxs = [], [], []
            for hd in range(NH):
                sl = slice(hd * HD, (hd + 1) * HD)
                acc = q[:, sl] @ k[:, sl].T
                if self.audit is not None:
                    self._note(f"l{l}.score.acc", acc)
                    self._note(f"l{l}.score.acc*M", acc * d["score"]["M"])
                sc = rq(acc, d["score"]["M"], d["score"]["SH"], -32767, 32767)
                pr = self.softmax(sc, d["softmax"], f"l{l}.softmax")
                acc2 = pr @ v[:, sl]
                if self.audit is not None:
                    self._note(f"l{l}.pv.acc", acc2)
                    self._note(f"l{l}.pv.acc*M", acc2 * d["pv"]["M"])
                scs.append(sc); prs.append(pr)
                ctxs.append(rq(acc2, d["pv"]["M"], d["pv"]["SH"], -127, 127))
            self._tap(f"l{l}.scores", torch.stack(scs))
            self._tap(f"l{l}.probs", torch.stack(prs))
            ctx = self._tap(f"l{l}.ctx", torch.cat(ctxs, dim=1))
            y = self._tap(f"l{l}.o", self.lin(ctx, d["o"], -32767, 32767, f"l{l}.o"))
            r = d["res1_h"]
            res1 = torch.clamp(((h * r["M"] + (1 << (r["SH"] - 1))) >> r["SH"]) + y, -32767, 32767)
            self._tap(f"l{l}.res1", res1)
            a = self._tap(f"l{l}.ln1", self.ln(res1, d["ln1"], f"l{l}.ln1"))
            u = self._tap(f"l{l}.ffn1", self.lin(a, d["f1"], -127, 127, f"l{l}.f1"))
            g = self._tap(f"l{l}.gelu", d["gelu"][u + 127])
            y2 = self._tap(f"l{l}.ffn2", self.lin(g, d["f2"], -32767, 32767, f"l{l}.f2"))
            r = d["res2_a"]
            res2 = torch.clamp(((a * r["M"] + (1 << (r["SH"] - 1))) >> r["SH"]) + y2, -32767, 32767)
            self._tap(f"l{l}.res2", res2)
            h = self._tap(f"l{l}.ln2", self.ln(res2, d["ln2"], f"l{l}.ln2"))
        pre = self._tap("pool_pre", self.lin(h[:1], sp["pool"], -127, 127, "pool"))
        t = self._tap("pool_out", sp["tanh"][pre + 127])
        return self._tap("logits", self.lin(t, sp["cls"], -32767, 32767, "cls"))[0]


# =============================================================== 3. slow independent twin (plain Python ints)

def _c(v, lo, hi):
    return max(lo, min(hi, v))


def py_lin(x, s, lo, hi):
    W, b, M, SH = s["W"].tolist(), s["b"].tolist(), s["M"].tolist(), s["SH"]
    half = 1 << (SH - 1)
    return [[_c(((sum(a * w for a, w in zip(r, W[c])) + b[c]) * M[c] + half) >> SH, lo, hi)
             for c in range(len(W))] for r in x]


def py_ln(row, c):
    N = len(row)
    mean = (sum(row) + N // 2) >> 7
    dd = [v - mean for v in row]
    var = (sum(v * v for v in dd) + N // 2) >> 7
    std = max(1, math.isqrt(var))
    Mc, Bc, tot = c["Mc"].tolist(), c["Bc"].tolist(), F_LN + c["SH"]
    out = []
    for i, dv in enumerate(dd):
        q = (abs(dv) << F_LN) // std
        nrm = q if dv >= 0 else -q                                    # truncate toward zero
        out.append(_c((nrm * Mc[i] + Bc[i] + (1 << (tot - 1))) >> tot, -127, 127))
    return out


def py_softmax(row, c):
    mx = max(row)
    e = []
    for v in row:
        xi = v - mx
        z = (-xi) // c["ln2"]
        p = xi + z * c["ln2"]
        e.append(max(0, ((p + c["b"]) ** 2 + c["c"]) >> min(z, 30)))
    factor = (1 << RECIP) // sum(e)
    sh = RECIP - SM_OUT
    return [_c((ei * factor + (1 << (sh - 1))) >> sh, 0, 2 ** SM_OUT - 1) for ei in e]


def py_forward(sp, ids):
    n, e, tp = len(ids), sp["emb"], {}
    Wd, P, T = e["Wd"].tolist(), e["P"].tolist(), e["T"].tolist()
    M0, M1, M2 = e["M"].tolist()
    SH = e["SH"]
    x = [[_c((Wd[i][c] * M0 + P[j][c] * M1 + T[0][c] * M2 + (1 << (SH - 1))) >> SH, -32767, 32767)
          for c in range(H)] for j, i in enumerate(ids)]
    h = [py_ln(r, sp["emb_ln"]) for r in x]
    tp["emb_out"] = h
    for l, d in enumerate(sp["layers"]):
        q, k, v = (py_lin(h, d[w], -127, 127) for w in "qkv")
        Ms, SHs, Mp, SHp = d["score"]["M"], d["score"]["SH"], d["pv"]["M"], d["pv"]["SH"]
        ctx = [[0] * H for _ in range(n)]
        for hd in range(NH):
            sl = range(hd * HD, (hd + 1) * HD)
            for i in range(n):
                sc = [_c((sum(q[i][c] * k[j][c] for c in sl) * Ms + (1 << (SHs - 1))) >> SHs, -32767, 32767)
                      for j in range(n)]
                pr = py_softmax(sc, d["softmax"])
                for c in sl:
                    ctx[i][c] = _c((sum(pr[j] * v[j][c] for j in range(n)) * Mp + (1 << (SHp - 1))) >> SHp, -127, 127)
        tp[f"l{l}.ctx"] = ctx
        y = py_lin(ctx, d["o"], -32767, 32767)
        r = d["res1_h"]
        res1 = [[_c(((h[i][c] * r["M"] + (1 << (r["SH"] - 1))) >> r["SH"]) + y[i][c], -32767, 32767)
                 for c in range(H)] for i in range(n)]
        a = [py_ln(row, d["ln1"]) for row in res1]
        tp[f"l{l}.ln1"] = a
        u = py_lin(a, d["f1"], -127, 127)
        G = d["gelu"].tolist()
        g = [[G[val + 127] for val in row] for row in u]
        tp[f"l{l}.gelu"] = g
        y2 = py_lin(g, d["f2"], -32767, 32767)
        r = d["res2_a"]
        res2 = [[_c(((a[i][c] * r["M"] + (1 << (r["SH"] - 1))) >> r["SH"]) + y2[i][c], -32767, 32767)
                 for c in range(H)] for i in range(n)]
        h = [py_ln(row, d["ln2"]) for row in res2]
        tp[f"l{l}.ln2"] = h
    pre = py_lin(h[:1], sp["pool"], -127, 127)
    tl = sp["tanh"].tolist()
    t = [[tl[val + 127] for val in pre[0]]]
    tp["logits"] = py_lin(t, sp["cls"], -32767, 32767)[0]
    return tp


def kernel_tests(sp):
    """vectorised kernels vs plain-python on random data with realistic ranges"""
    m, g = IntBert(sp), torch.Generator().manual_seed(7)
    m.taps = m.audit = None
    d = sp["layers"][0]
    for trial in range(200):
        x = torch.randint(-20000, 20000, (3, 128), generator=g, dtype=I64)
        if trial % 5 == 0:
            x[:, 7] += 30000 - 20000
        x = torch.clamp(x, -32767, 32767)
        out = m.ln(x, d["ln1"], "t")
        assert out.tolist() == [py_ln(r, d["ln1"]) for r in x.tolist()], "layernorm mismatch"
        sc = torch.randint(-3000, 3000, (4, 4, 9), generator=g, dtype=I64)
        assert m.softmax(sc, d["softmax"], "t").tolist() == \
            [[py_softmax(r, d["softmax"]) for r in blk] for blk in sc.tolist()], "softmax mismatch"
        acc = torch.randint(-(2 ** 22), 2 ** 22, (50,), generator=g, dtype=I64)
        for lo, hi in ((-127, 127), (-32767, 32767)):
            M, SH = 12345678, 31
            assert rq(acc, M, SH, lo, hi).tolist() == [_c((a * M + (1 << (SH - 1))) >> SH, lo, hi) for a in acc.tolist()]
    print("[test] kernels (layernorm, softmax, rescale): vectorised == plain python on 200 random trials")


# =============================================================== 4. audit + export

def bits_needed(maxabs, signed=True):
    return int(maxabs).bit_length() + (1 if signed else 0)


def hexw(arr, bits):
    a = np.asarray(arr, dtype=np.int64).ravel()
    a = np.where(a < 0, a + (1 << bits), a)
    w = (bits + 3) // 4
    return "\n".join(f"{v:0{w}x}" for v in a.tolist()) + "\n"


def export(sp, out, vec_taps, vec_meta, audit):
    out = Path(out)
    wdir, vdir = out / "weights", out / "vectors"
    wdir.mkdir(parents=True, exist_ok=True)
    vdir.mkdir(parents=True, exist_ok=True)
    man, par = {}, {}

    def wr(name, arr, bits, desc, signed=True):
        arr = torch.as_tensor(arr)
        (wdir / f"{name}.mem").write_text(hexw(arr.numpy(), bits))
        man[name] = dict(file=f"weights/{name}.mem", shape=list(arr.shape), bits=bits, signed=signed, desc=desc)

    def wr_lin(name, s, desc, out_bits):
        wr(f"{name}_w", s["W"], 8, f"{desc} weights int8, row-major [out][in]")
        bb = max(32, bits_needed(s["b"].abs().max().item()))
        wr(f"{name}_b", s["b"], bb, f"{desc} bias on accumulator grid")
        wr(f"{name}_m", s["M"], MB, f"{desc} per-output-channel rescale multiplier M (24-bit UNSIGNED)", signed=False)
        par[f"{name}_SH"] = s["SH"]

    def wr_ln(name, c, desc):
        wr(f"{name}_mc", c["Mc"], LN_MB, f"{desc} per-channel gamma multiplier (signed 16)")
        bb = bits_needed(c["Bc"].abs().max().item())
        wr(f"{name}_bc", c["Bc"], bb, f"{desc} per-channel beta term (signed {bb})")
        par[f"{name}_SH"] = c["SH"]

    e = sp["emb"]
    wr("emb_word", e["Wd"], 8, "word embedding int8 [30522][128]")
    wr("emb_pos", e["P"], 8, "position embedding int8 [512][128]")
    wr("emb_type", e["T"], 8, "token-type embedding int8 [2][128]")
    wr("emb_m", e["M"], MB, "multipliers [word,pos,type] onto the INT16 sum grid (24-bit UNSIGNED)", signed=False)
    par["emb_SH"] = e["SH"]
    wr_ln("emb_ln", sp["emb_ln"], "embedding LayerNorm")
    for l, d in enumerate(sp["layers"]):
        for nm, desc in (("q", "query"), ("k", "key"), ("v", "value"), ("o", "attn out proj"),
                         ("f1", "ffn1"), ("f2", "ffn2")):
            wr_lin(f"l{l}_{nm}", d[nm], f"layer{l} {desc}", 8)
        wr_ln(f"l{l}_ln1", d["ln1"], f"layer{l} LN1")
        wr_ln(f"l{l}_ln2", d["ln2"], f"layer{l} LN2")
        wr(f"l{l}_gelu_lut", d["gelu"], 8, f"layer{l} GELU lut, index = ffn1_out + 127")
        for k in ("score", "pv", "res1_h", "res2_a"):
            par[f"l{l}_{k}_M"], par[f"l{l}_{k}_SH"] = d[k]["M"], d[k]["SH"]
        for k, v in d["softmax"].items():
            par[f"l{l}_softmax_{k}"] = v
    wr_lin("pool", sp["pool"], "pooler dense", 8)
    wr("tanh_lut", sp["tanh"], 8, "pooler tanh lut, index = pool_pre + 127")
    wr_lin("cls", sp["cls"], "classifier", 16)
    par.update(F_LN=F_LN, LN_MB=LN_MB, RECIP=RECIP, SM_OUT=SM_OUT, MB=MB, N_MAX=N_MAX,
               LN_MEAN_SHIFT=7, S_LOGIT=sp["s_logit"])
    ints = {k: v for k, v in par.items() if isinstance(v, int)}
    (out / "params.json").write_text(json.dumps(par, indent=1))
    (out / "params.vh").write_text("// generated by int_ref.py - scalar constants of the integer spec\n" +
                                   "".join(f"localparam integer {k.upper()} = {v};\n" for k, v in ints.items()))

    widths = {"emb_sum": 16, "res1": 16, "res2": 16, "o": 16, "ffn2": 16, "logits": 16, "scores": 16,
              "probs": 8}
    for si, (taps, meta) in enumerate(zip(vec_taps, vec_meta)):
        sd_ = vdir / f"s{si}"
        sd_.mkdir(exist_ok=True)
        (sd_ / "meta.json").write_text(json.dumps(meta, indent=1))
        (sd_ / "ids.mem").write_text(hexw(meta["ids"], 16))
        for name, t in taps.items():
            key = name.split(".")[-1]
            b = 16 if key in widths and widths[key] == 16 else 8
            (sd_ / f"{name}.mem").write_text(hexw(t.numpy(), b))
    man["_vectors"] = dict(dir="vectors/sN", note="flat row-major dumps of every stage; tokens in ids.mem "
                           "(16-bit); probs unsigned 8-bit, others signed two's complement")
    (out / "manifest.json").write_text(json.dumps(man, indent=1))


# =============================================================== driver

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pct", type=float, default=99.99)
    ap.add_argument("--soft-s-log2", type=int, default=-8)
    a = ap.parse_args()
    mdir, ddir = Path(a.model_dir), Path(a.data_dir)

    tok = AutoTokenizer.from_pretrained(mdir)
    rd = lambda f: [json.loads(l) for l in open(ddir / f)]
    val_rows, cal_rows = rd("val.jsonl"), rd("calib.jsonl")
    val, cal = ptq.encode(tok, val_rows), ptq.encode(tok, cal_rows)
    sd = {k: v.to(DT) for k, v in load_file(str(mdir / "model.safetensors")).items()}

    print("== step 1: calibrate (float model on 2000 train sentences) and build the integer spec")
    rec = ptq.Rec()
    fm = ptq.Model(sd, rec=rec)
    for ids, _ in cal:
        fm.forward(ids)
    qp, _ = rec.scales(a.pct)
    fm = ptq.Model(sd)
    s_logit = 2 * max(fm.forward(ids).abs().max().item() for ids, _ in cal) / 32767
    sp = build_spec(sd, qp, s_logit, a.soft_s_log2)
    print(f"   done. logit grid step = {s_logit:.2e}; layer-0 query multiplier M={int(sp['layers'][0]['q']['M'][0])}, "
          f"SH={sp['layers'][0]['q']['SH']}")

    print("== step 2: cross-check the integer model against the slow plain-Python twin")
    kernel_tests(sp)
    model = IntBert(sp)
    short = sorted(range(len(val)), key=lambda i: len(val[i][0]))[:3]
    for i in short:
        ids = val[i][0]
        taps = {}
        model.forward(ids, taps=taps)
        tp = py_forward(sp, ids.tolist())
        for name, ref in tp.items():
            got = taps[name].tolist() if name != "logits" else taps[name][0].tolist()
            assert got == ref, f"sentence {i}: stage {name} differs between IntBert and python twin"
        print(f"   sentence {i} ({len(ids)} tokens): every compared stage identical "
              f"({', '.join(tp)}) -> logits {taps['logits'][0].tolist()}")

    print("== step 3: run all 872 validation sentences through the integer model")
    hf = BertForSequenceClassification.from_pretrained(mdir).eval()
    hf_lg = torch.cat([hf(input_ids=i[None]).logits for i, _ in val]).to(DT)
    labels = torch.tensor([y for _, y in val])
    fq_m = ptq.Model(sd, qp=qp, w8=True, a8=True, isoft=True, iln=True, soft_S=2.0 ** a.soft_s_log2)
    fq_lg = torch.stack([fq_m.forward(i) for i, _ in val])
    lens = np.array([len(i) for i, _ in val])
    rng = np.random.RandomState(0)
    pick_ids = [int(lens.argmin()), int(lens.argmax()), int(np.argsort(lens)[len(lens) // 2])]
    pick_ids += [int(i) for i in rng.choice(len(val), 3, replace=False) if int(i) not in pick_ids]
    audit, kept, lg = {}, {}, []
    for i, (ids, _) in enumerate(val):
        t = {} if i in pick_ids else None
        lg.append(model.forward(ids, taps=t, audit=audit))
        if t is not None:
            kept[i] = t
    lg2 = torch.stack(lg)
    again = torch.stack([model.forward(i) for i, _ in val[:50]])
    assert torch.equal(again, lg2[:50]), "non-deterministic"
    pred = lg2.argmax(-1)
    deq = lg2.to(DT) * s_logit
    acc = (pred == labels).double().mean().item() * 100
    print(f"   integer reference accuracy : {acc:.2f}%   (FP32 {(hf_lg.argmax(-1) == labels).double().mean().item()*100:.2f}%, "
          f"float fake-quant {(fq_lg.argmax(-1) == labels).double().mean().item()*100:.2f}%)")
    print(f"   prediction agreement with FP32 model       : {(pred == hf_lg.argmax(-1)).double().mean().item()*100:.2f}%")
    print(f"   prediction agreement with fake-quant model : {(pred == fq_lg.argmax(-1)).double().mean().item()*100:.2f}%")
    print(f"   mean |logit difference| vs FP32 {(deq - hf_lg).abs().mean().item():.4f}, "
          f"vs fake-quant {(deq - fq_lg).abs().mean().item():.4f}")

    print("== step 4: widest value seen at each point -> bits needed (signed)")
    lines = []
    for k in sorted(audit):
        lines.append(f"{k:<24s} max |v| = {audit[k]:>14d}   signed bits = {bits_needed(audit[k]):>3d}")
    gen = lambda suffix: max(v for k, v in audit.items() if k.endswith(suffix))
    worst = max(audit[k] for k in audit if k.endswith("acc*M") or k.endswith("norm*Mc+Bc"))
    print(f"   widest INT32 accumulator: {bits_needed(gen('.acc'))} bits; widest product acc*M: "
          f"{bits_needed(worst)} bits (int64 holds 64); LN variance: {bits_needed(gen('.var'))} bits; "
          f"softmax exp-sum: {bits_needed(gen('.expsum'), False)} bits")
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(a.out_dir) / "bitwidths.txt").write_text("\n".join(lines) + "\n")

    print("== step 5: export for Vivado")
    vt = [kept[i] for i in pick_ids]
    vm = [dict(val_index=i, n=len(val[i][0]), label=val[i][1], sentence=val_rows[i]["sentence"],
               ids=val[i][0].tolist(), int_pred=int(pred[i]), fp32_pred=int(hf_lg[i].argmax()),
               logits_int=lg2[i].tolist(), logits_real=[round(x, 4) for x in deq[i].tolist()],
               fp32_logits=[round(x, 4) for x in hf_lg[i].tolist()]) for i in pick_ids]
    export(sp, a.out_dir, vt, vm, audit)
    nfiles = sum(1 for _ in Path(a.out_dir).rglob("*") if _.is_file())
    print(f"   wrote {nfiles} files under {a.out_dir}; test sentences (val index): {pick_ids}")


if __name__ == "__main__":
    main()
