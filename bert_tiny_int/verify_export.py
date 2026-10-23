"""Rebuild the integer model ONLY from the exported files (weights/*.mem, params.json,
manifest.json) and replay the exported test sentences, comparing every stage with the
exported expected values. Proves the files carry everything the hardware needs.

Usage: python -I verify_export.py EXPORT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import int_ref  # noqa: E402

I64 = torch.int64


def load(path, shape, bits, signed):
    a = np.array([int(x, 16) for x in Path(path).read_text().split()], dtype=np.int64)
    if signed:
        a = np.where(a >= 1 << (bits - 1), a - (1 << bits), a)
    return torch.tensor(a.reshape(shape), dtype=I64)


def rebuild(root):
    man = json.loads((root / "manifest.json").read_text())
    par = json.loads((root / "params.json").read_text())
    g = lambda n: load(root / man[n]["file"], man[n]["shape"], man[n]["bits"], man[n]["signed"])
    lin = lambda n: dict(W=g(f"{n}_w"), b=g(f"{n}_b"), M=g(f"{n}_m"), SH=par[f"{n}_SH"])
    ln = lambda n: dict(Mc=g(f"{n}_mc"), Bc=g(f"{n}_bc"), SH=par[f"{n}_SH"])
    sp = dict(emb=dict(Wd=g("emb_word"), P=g("emb_pos"), T=g("emb_type"), M=g("emb_m"), SH=par["emb_SH"]),
              emb_ln=ln("emb_ln"), layers=[])
    for l in range(2):
        d = {nm: lin(f"l{l}_{nm}") for nm in ("q", "k", "v", "o", "f1", "f2")}
        for k in ("score", "pv", "res1_h", "res2_a"):
            d[k] = dict(M=par[f"l{l}_{k}_M"], SH=par[f"l{l}_{k}_SH"])
        d["softmax"] = {k: par[f"l{l}_softmax_{k}"] for k in ("ln2", "b", "c")}
        d["ln1"], d["ln2"] = ln(f"l{l}_ln1"), ln(f"l{l}_ln2")
        d["gelu"] = g(f"l{l}_gelu_lut")
        sp["layers"].append(d)
    sp.update(pool=lin("pool"), tanh=g("tanh_lut"), cls=lin("cls"), s_logit=par["S_LOGIT"])
    return sp


def main(root):
    root = Path(root)
    sp = rebuild(root)
    model = int_ref.IntBert(sp)
    total = 0
    for sdir in sorted((root / "vectors").glob("s*")):
        meta = json.loads((sdir / "meta.json").read_text())
        ids = load(sdir / "ids.mem", [meta["n"]], 16, False)
        assert ids.tolist() == meta["ids"], "token ids differ"
        taps = {}
        model.forward(ids, taps=taps)
        for f in sorted(sdir.glob("*.mem")):
            if f.stem == "ids":
                continue
            digits = len(f.read_text().split()[0])
            exp = load(f, taps[f.stem].shape, digits * 4, signed=not f.stem.endswith("probs"))
            assert torch.equal(exp, taps[f.stem]), f"{sdir.name}/{f.name} mismatch"
            total += exp.numel()
        assert taps["logits"][0].tolist() == meta["logits_int"]
        print(f"{sdir.name}: n={meta['n']:>2d} label={meta['label']} pred={meta['int_pred']} "
              f"logits={meta['logits_int']}  all {len(list(sdir.glob('*.mem'))) - 1} stage files match")
    print(f"OK: model rebuilt from files only; {total} expected values reproduced exactly")


if __name__ == "__main__":
    main(sys.argv[1])
