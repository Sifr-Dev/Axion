#!/usr/bin/env python3
"""Train the tiny transformer shipped with Axion.

Task ("copy / induction"): the model is shown a random token prefix, a SEP
token, and must reproduce the prefix exactly, token by token, then emit EOS.

    [BOS] x1 x2 ... xN [SEP] x1 x2 ... xN [EOS]

Every sequence is drawn from the same generator, so held-out sequences are
genuinely unseen prefixes (the model has to use attention as an induction
head, not memorize a table).

Output: models/tiny_copy.axn (Axion binary format, see docs/MODEL_FORMAT.md).
"""

import argparse
import array
import json
import os
import random
import struct
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------- vocabulary
N_TOKENS = 30          # 0..29 are data tokens
SEP = 30
BOS = 31
EOS = 32
PAD = 33
VOCAB = 34

MAX_SEQ = 32


def make_one(rng: random.Random, lo: int = 4, hi: int = 10):
    n = rng.randint(lo, hi)
    prefix = [rng.randrange(N_TOKENS) for _ in range(n)]
    seq = [BOS] + prefix + [SEP] + prefix + [EOS]
    # Next-token targets: row i predicts seq[i+1]. The SEP row (n+1) is the
    # first supervised position: it must emit prefix[0]. Rows BOS..prefix are
    # context only, and the final EOS row is not supervised.
    lab = [-100] * (n + 1) + prefix + [EOS] + [-100]
    assert len(seq) == len(lab) == 2 * n + 3
    seq += [PAD] * (MAX_SEQ - len(seq))
    lab += [-100] * (MAX_SEQ - len(lab))
    return seq, lab


def make_batch(rng: random.Random, batch: int, lo: int = 4, hi: int = 10):
    """Return (input_ids, labels) with labels == -100 outside the copy span."""
    xs, ys = [], []
    for _ in range(batch):
        s, l = make_one(rng, lo, hi)
        xs.append(s)
        ys.append(l)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


# ------------------------------------------------------------------- model
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * r * self.weight


class Attention(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        assert d % n_heads == 0
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.hd)
        q, k, v = qkv.unbind(dim=2)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, d, n_heads, d_ff):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.attn = Attention(d, n_heads)
        self.n2 = RMSNorm(d)
        self.gate = nn.Linear(d, d_ff, bias=False)
        self.up = nn.Linear(d, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d, bias=False)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        h = self.n2(x)
        x = x + self.down(F.silu(self.gate(h)) * self.up(h))
        return x


class TinyCopy(nn.Module):
    def __init__(self, d=96, n_layers=3, n_heads=4, d_ff=256, max_seq=MAX_SEQ):
        super().__init__()
        self.cfg = dict(vocab=VOCAB, d_model=d, n_layers=n_layers,
                        n_heads=n_heads, d_ff=d_ff, max_seq=max_seq,
                        rms_eps=1e-5)
        self.tok = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(max_seq, d)
        self.blocks = nn.ModuleList([Block(d, n_heads, d_ff) for _ in range(n_layers)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, VOCAB, bias=False)

    def forward(self, idx):
        T = idx.shape[1]
        pos = torch.arange(T, device=idx.device)
        x = self.tok(idx) + self.pos(pos)[None]
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))


# ------------------------------------------------------- quantization utils
def quantize_int8_per_channel(w: torch.Tensor):
    """Asymmetric per-output-channel int8: q = round(x/scale) + zp, in [0,255]."""
    w = w.detach().float()
    assert w.dim() == 2
    mn = w.amin(dim=1)
    mx = w.amax(dim=1)
    scale = torch.clamp((mx - mn) / 255.0, min=1e-8)
    zp = torch.round(-mn / scale).clamp(0, 255)
    q = torch.round(w / scale[:, None] + zp[:, None]).clamp(0, 255)
    deq = (q - zp[:, None]) * scale[:, None]
    err = (deq - w).abs().max().item()
    return q.to(torch.uint8).to(torch.int8), scale, zp.to(torch.int32), err


def linear_int8(w_q, scale, zp, x):
    """Mirror of the C++ int8 path: per-row symmetric activation quantization."""
    amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    sx = amax / 127.0
    xq = torch.round(x / sx).clamp(-127, 127)
    # Weights are stored as unsigned bytes in an int8 container (see quant.h).
    wq = w_q.view(torch.uint8).to(torch.int32)
    # int32 accumulate over K
    acc = (xq.unsqueeze(-2) * wq).sum(-1)
    rowsum = xq.sum(-1)
    y = (acc - rowsum.unsqueeze(-1) * zp) * (sx * scale)
    return y


# ------------------------------------------------------------ evaluation
def eval_model(model, quant, xs_list, ys_list):
    """Exact-copy accuracy + perplexity on a fixed held-out set."""
    correct = total = ntok = 0
    nll = 0.0
    qcache = {}

    def qw(name, w):
        if name not in qcache:
            qcache[name] = quantize_int8_per_channel(w)
        return qcache[name]

    def lin(x, w, name):
        if not quant:
            return F.linear(x, w)
        q, s, z, _ = qw(name, w)
        return linear_int8(q, s, z, x)

    with torch.no_grad():
        for x_list, y_list in zip(xs_list, ys_list):
            x = torch.tensor([x_list], dtype=torch.long)
            y = torch.tensor([y_list], dtype=torch.long)
            B, T = x.shape
            h = model.tok(x) + model.pos(torch.arange(T))[None]
            for i, b in enumerate(model.blocks):
                hn = b.n1(h)
                qkv = lin(hn, b.attn.qkv.weight, f"b{i}.qkv").view(B, T, 3, b.attn.n_heads, b.attn.hd)
                q_, k_, v_ = qkv.unbind(dim=2)
                a = F.scaled_dot_product_attention(q_.transpose(1, 2), k_.transpose(1, 2),
                                                   v_.transpose(1, 2), is_causal=True)
                h = h + lin(a.transpose(1, 2).reshape(B, T, -1), b.attn.proj.weight, f"b{i}.proj")
                hn = b.n2(h)
                h = h + lin(F.silu(lin(hn, b.gate.weight, f"b{i}.gate")) *
                            lin(hn, b.up.weight, f"b{i}.up"), b.down.weight, f"b{i}.down")
            logits = lin(model.norm(h), model.head.weight, "head")
            mask = y != -100
            nll += F.cross_entropy(logits.view(-1, VOCAB), y.view(-1),
                                   ignore_index=-100, reduction="sum").item()
            ntok += mask.sum().item()
            pred = logits.argmax(-1)
            ok = (pred == y) | ~mask
            correct += ok.all(dim=1).sum().item()
            total += B
    ppl = float(torch.exp(torch.tensor(nll / ntok)))
    return correct / total, ppl


# --------------------------------------------------------------- AXN writer
def _align(b: bytearray, n=64):
    while len(b) % n:
        b += b"\0"


def f32_bytes(t):
    return array.array("f", t.detach().float().contiguous().flatten().tolist()).tobytes()


def export(path, model, meta):
    model = model.float().eval()
    tensors = []

    def add(name, t):
        tensors.append(dict(name=name, dtype="f32", shape=list(t.shape),
                            data=f32_bytes(t)))

    def add_q(name, w):
        # f32 reference weights AND the int8 copy, so the engine can report a
        # genuine int8-vs-fp32 comparison instead of dequantizing int8.
        add(name, w)
        q, s, z, err = quantize_int8_per_channel(w)
        tensors.append(dict(
            name=name + ".i8", dtype="i8", shape=list(w.shape),
            data=bytes((int(v) & 0xFF) for v in q.flatten().tolist()),
            scales=array.array("f", s.tolist()).tobytes(),
            zeros=array.array("i", [int(v) for v in z.tolist()]).tobytes(),
        ))
        return err

    add("tok_emb", model.tok.weight)
    add("pos_emb", model.pos.weight)
    for i, b in enumerate(model.blocks):
        p = f"blk.{i}."
        add(p + "n1.weight", b.n1.weight)
        add_q(p + "qkv.weight", b.attn.qkv.weight)
        add_q(p + "proj.weight", b.attn.proj.weight)
        add(p + "n2.weight", b.n2.weight)
        add_q(p + "gate.weight", b.gate.weight)
        add_q(p + "up.weight", b.up.weight)
        add_q(p + "down.weight", b.down.weight)
    add("norm.weight", model.norm.weight)
    add_q("head.weight", model.head.weight)

    blob = bytearray()
    for t in tensors:
        _align(blob)
        t["offset"] = len(blob)
        t["nbytes"] = len(t["data"])
        blob += t["data"]
        if "scales" in t:
            _align(blob)
            t["scales_offset"] = len(blob)
            t["scales_nbytes"] = len(t["scales"])
            blob += t["scales"]
            _align(blob)
            t["zeros_offset"] = len(blob)
            t["zeros_nbytes"] = len(t["zeros"])
            blob += t["zeros"]
    _align(blob, 256)

    header = dict(
        format="AXN1",
        name="tiny_copy",
        description="3-layer d=96 causal transformer trained to copy a random "
                    "prefix (induction task); see models/train_copy.py",
        config=model.cfg,
        tokens=dict(n_tokens=N_TOKENS, sep=SEP, bos=BOS, eos=EOS, pad=PAD,
                    vocab=VOCAB),
        meta=meta,
        tensors=[{k: v for k, v in t.items() if k not in ("data", "scales", "zeros")}
                 for t in tensors],
    )
    js = json.dumps(header, separators=(",", ":")).encode()
    head = bytearray(b"AXN1" + struct.pack("<II", 1, len(js)) + js)
    pre = len(head) + 8
    data_off = (pre + 255) // 256 * 256
    out = head + struct.pack("<Q", data_off) + b"\0" * (data_off - pre)
    with open(path, "wb") as f:
        f.write(bytes(out))
        f.write(bytes(blob))
    print(f"wrote {path} ({(len(out)+len(blob))/1e6:.2f} MB, {len(tensors)} tensors)")
    print("meta:", json.dumps(meta))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--d", type=int, default=96)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dff", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="auto",
                    help="auto | cpu | cuda")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "tiny_copy.axn"))
    args = ap.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("requested --device cuda but torch.cuda.is_available() is false")
    print(f"device: {device}" +
          (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    rng = random.Random(args.seed)

    model = TinyCopy(args.d, args.layers, args.heads, args.dff).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params:,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01,
                            betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)

    t0 = time.time()
    running = 0.0
    for step in range(1, args.steps + 1):
        x, y = make_batch(rng, args.batch)
        x, y = x.to(device), y.to(device)
        loss = F.cross_entropy(model(x).view(-1, VOCAB), y.view(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running = loss.item() if step == 1 else 0.98 * running + 0.02 * loss.item()
        if step % 250 == 0 or step == 1:
            print(f"step {step:5d}  loss {loss.item():.4f}  avg {running:.4f}  "
                  f"{time.time()-t0:6.1f}s", flush=True)

    model.cpu().eval()
    # Fixed held-out set: generated from a disjoint RNG stream after training.
    ev_rng = random.Random(999_001)
    pairs = [make_one(ev_rng) for _ in range(1024)]
    xs_list = [p[0] for p in pairs]
    ys_list = [p[1] for p in pairs]
    ev_path = os.path.join(os.path.dirname(args.out), "eval_set.json")
    with open(ev_path, "w") as f:
        json.dump({"name": "copy-induction held-out", "seed": 999_001,
                   "count": len(pairs),
                   "note": "generated from a disjoint RNG stream after training; "
                           "consumed by tools/axion_quality.cpp",
                   "sequences": [{"tokens": a, "labels": b}
                                 for a, b in pairs]}, f)
    print(f"wrote {ev_path}")

    acc, ppl = eval_model(model, False, xs_list, ys_list)
    print(f"held-out fp32: exact-copy {acc:.4f}  ppl {ppl:.4f}")
    acc8, ppl8 = eval_model(model, True, xs_list, ys_list)
    print(f"held-out int8: exact-copy {acc8:.4f}  ppl {ppl8:.4f}")

    torch.save(model.state_dict(), os.path.join(os.path.dirname(args.out), "tiny_copy.pt"))

    export(args.out, model, dict(
        task="copy/induction", params=n_params, steps=args.steps, batch=args.batch,
        lr=args.lr, seed=args.seed,
        acc_fp32=round(acc, 6), ppl_fp32=round(ppl, 6),
        acc_int8_sim=round(acc8, 6), ppl_int8_sim=round(ppl8, 6),
        eval_sequences=len(pairs), eval_seed=999_001))


if __name__ == "__main__":
    main()
