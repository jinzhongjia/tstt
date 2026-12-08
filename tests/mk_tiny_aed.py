"""Write tiny random-weight attention encoder-decoder models (.tstt format version 3, the tensor layout of
tools/convert_cohere.py), so the loader, fuzzing and thread tests cover the encoder-decoder path without the real
Cohere checkpoints. Python standard library only.

  python3 tests/mk_tiny_aed.py OUTDIR      -> OUTDIR/tinyaed.{f32,q8,q4,f16}.tstt

The chunking constants are scaled down (chunks of at most 4 s, 1 s split search) so that a 10 s file is split, and the
decoder stops after at most 24 positions (random weights rarely produce the end token).
"""
import math, os, random, struct, sys

L, d, H, FF, K, C = 2, 32, 2, 32, 5, 16          # encoder
DL, D, DH, DKV, DF = 2, 32, 2, 1, 48             # decoder (head dim 16)
hd, dhd = d // H, D // DH
NM = 128
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rnd = random.Random(4321)
pieces = [b"", b"", b"", b""] + [b" a", b"b", b" c", b"de", b" ", b"\xe4\xb8\xad", b"\xe6", b"\x96\x87", b" xyz"] + [b""] * 11
V = len(pieces)  # 24: ids 0..3 and 13.. are special (empty)
START, SOC, SOT, PNC, VERB, CLEAN, UNK, EOS = 13, 14, 15, 16, 17, 18, 19, 3
LANGS = [("en", 20), ("zh", 21), ("ja", 22)]
MAXLEN, CLIP, BOUND, EWIN = 24, 4 * 16000, 16000, 1600


def mat(n, k, a=0.3): return [[rnd.uniform(-a, a) for _ in range(k)] for _ in range(n)]
def vec(n, a=0.1, c=0.0): return [c + rnd.uniform(-a, a) for _ in range(n)]


T = []  # (name, rows-or-flat, kind) kind: None f32, "m" matrix, "emb"
T.append(("fe.window", [0.5 - 0.5 * math.cos(2 * math.pi * i / 399) for i in range(400)], None))
fb = [[0.0] * 257 for _ in range(NM)]
for m in range(NM):
    c = 1 + 2 * m
    for j in range(max(0, c - 2), min(257, c + 3)): fb[m][j] = 1.0 - abs(j - c) / 3
T.append(("fe.fb", fb, None))
T += [("sub.conv0.w", mat(9, C), None), ("sub.conv0.b", vec(C), None)]
for i in (2, 3):
    T += [(f"sub.dw{i}.w", mat(9, C), None), (f"sub.dw{i}.b", vec(C), None), (f"sub.pw{i}.w", mat(C, C), "m"), (f"sub.pw{i}.b", vec(C), None)]
T += [("sub.out.w", mat(d, NM // 8 * C, 0.05), "m"), ("sub.out.b", vec(d), None)]
for i in range(L):
    p = f"l{i}."
    for f in (1, 2):
        T += [(p + f"ffn{f}.gu.w", mat(2 * FF, d), "m"), (p + f"ffn{f}.gu.b", vec(2 * FF), None),
              (p + f"ffn{f}.down.w", mat(d, FF), "m"), (p + f"ffn{f}.down.b", vec(d), None)]
    T += [(p + "att.q.w", mat(d, d), "m"), (p + "att.k.w", mat(d, d), "m"), (p + "att.v.w", mat(d, d), "m"),
          (p + "att.o.w", mat(d, d), "m"), (p + "att.o.b", vec(d), None),
          (p + "att.qn", vec(hd, 0.1, 0.25), None), (p + "att.kn", vec(hd, 0.1, 1.0), None),
          (p + "conv.pw1.w", mat(2 * d, d), "m"), (p + "conv.pw1.b", vec(2 * d), None),
          (p + "conv.dw.w", mat(K, d), None), (p + "conv.dw.b", vec(d), None),
          (p + "conv.pw2.w", mat(d, d), "m"), (p + "conv.pw2.b", vec(d), None)]
emb = mat(V, D, 1.0)
for i, p in enumerate(pieces):  # special tokens (empty text) rarely win the argmax: decoding runs to the length limit
    if not p: emb[i] = [0.01 * x for x in emb[i]]
T += [("dec.bridge.w", mat(D, d), "m"), ("dec.ckv.w", mat(DL * 2 * D, D), "m"), ("dec.emb.w", emb, "emb"),
      ("dec.norm", vec(D, 0.1, 1.0), None)]
for i in range(DL):
    p = f"d{i}."
    T += [(p + "sa.qkv.w", mat((DH + 2 * DKV) * dhd, D), "m"), (p + "sa.qn", vec(dhd, 0.1, 0.25), None),
          (p + "sa.kn", vec(dhd, 0.1, 1.0), None), (p + "sa.o.w", mat(D, D), "m"),
          (p + "ca.q.w", mat(D, D), "m"), (p + "ca.qn", vec(dhd, 0.1, 0.25), None), (p + "ca.kn", vec(dhd, 0.1, 1.0), None),
          (p + "ca.o.w", mat(D, D), "m"), (p + "ffn.gu.w", mat(2 * DF, D), "m"), (p + "ffn.down.w", mat(D, DF), "m")]
cfg = [DF, dhd, hd, 1000000, START, SOC, SOT, PNC, VERB, CLEAN, UNK, EOS, MAXLEN, CLIP, BOUND, EWIN, len(LANGS)] + [i for _, i in LANGS]
vocab = b"".join(bytes([len(p)]) + p for p in pieces)
langs = b"\0".join(l.encode() for l, _ in LANGS) + b"\0"


def flat(a): return [x for r in a for x in r] if isinstance(a[0], list) else a
def shape(a): return (len(a), len(a[0])) if isinstance(a[0], list) else (len(a),)


def write(path, q):
    blobs, entries, off = [], [], 0

    def add(b):
        nonlocal off
        off = (off + 63) & ~63; s = off; blobs.append((s, b)); off += len(b); return s
    for name, a, kind in T:
        sh = shape(a)
        if kind and q == "f16" and kind != "emb":
            f = flat(a); o1 = add(struct.pack(f"<{len(f)}e", *f)); entries.append((name, 4, sh, 0, o1, 2 * len(f), 0, 0))
        elif kind and (q == "q8" or (q in ("q4", "f16") and kind == "emb")):
            n, k = sh
            qv, sc = [], []
            for r in a:
                s = max(abs(x) for x in r) / 127 or 1.0
                sc.append(s); qv += [max(-127, min(127, round(x / s))) for x in r]
            o1 = add(struct.pack(f"<{n * k}b", *qv)); o2 = add(struct.pack(f"<{n}f", *sc))
            entries.append((name, 1, sh, k, o1, n * k, o2, 4 * n))
        elif kind and q == "q4":
            n, k = sh
            G = 16
            qv, sc = [], []
            for r in a:
                for g in range(k // G):
                    grp = r[g * G:(g + 1) * G]
                    s = struct.unpack("<e", struct.pack("<e", max(abs(x) for x in grp) / 7 or 1e-3))[0]
                    sc.append(s); qv += [max(-8, min(7, round(x / s))) for x in grp]
            packed = bytes(((qv[2 * i] & 15) | ((qv[2 * i + 1] & 15) << 4)) for i in range(len(qv) // 2))
            o1 = add(packed); o2 = add(struct.pack(f"<{len(sc)}e", *sc))
            entries.append((name, 2, sh, G, o1, len(packed), o2, 2 * len(sc)))
        else:
            f = flat(a); o1 = add(struct.pack(f"<{len(f)}f", *f)); entries.append((name, 0, sh, 0, o1, 4 * len(f), 0, 0))
    for name, b in (("vocab", vocab), ("aed.cfg", struct.pack(f"<{len(cfg)}I", *cfg)), ("aed.langs", langs)):
        o1 = add(b); entries.append((name, 3, (len(b),), 0, o1, len(b), 0, 0))
    hp = [L, d, H, FF, K, NM, 512, 160, 400, V, DL, C, D, 2, DH, DKV]
    hdr = struct.pack("<4sII16I", b"TSTT", 3, len(entries), *hp)
    base = (len(hdr) + 128 * len(entries) + 63) & ~63
    with open(path, "wb") as fh:
        fh.write(hdr)
        for name, dt, sh, G, a1, n1, a2, n2 in entries:
            s4 = list(sh) + [1] * (4 - len(sh))
            fh.write(struct.pack("<64sII4IIIQQQQ", name.encode(), dt, len(sh), *s4, G, 0, base + a1, n1, (base + a2) if n2 else 0, n2))
        fh.write(b"\0" * (base - fh.tell()))
        for s, b in blobs:
            fh.write(b"\0" * (base + s - fh.tell())); fh.write(b)


for q in ("f32", "q8", "q4", "f16"):
    write(os.path.join(out, f"tinyaed.{q}.tstt"), q)
print(f"wrote {out}/tinyaed.{{f32,q8,q4,f16}}.tstt")
