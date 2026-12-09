"""Convert a Cohere Transcribe 2.0 checkpoint (CohereLabs/cohere-transcribe-2.0 or -nano, Hugging Face layout:
config.json, model.safetensors, tokenizer.json) into a .tstt file (format version 3: attention encoder-decoder).

  python tools/convert_cohere.py models/cohere-nano models/cohere-nano.q8.tstt --quant q8

Same container as tools/convert.py (header, 128-byte directory entries, 64-byte aligned data; dtypes 0 f32, 1 int8
per-channel, 2 int4, 3 bytes, 4 f16). Version 3 hyper-parameters:
  [enc_layers, d, heads, ffn, conv_kernel, 128 mels, 512, 160, 400, vocab, dec_layers, sub_channels, dec_d,
   2 (= dw_striding x8 with SiLU), dec_heads, dec_kv_heads]
Tensors (exact fp32 folds: every RMSNorm gain into the linear layers that read it, the 0.5 macaron factor into the
FFN down projections, BatchNorm into the depthwise convolutions, 1/sqrt(head_dim) into the query norm gains, and the
encoder's final norm gain into the bridge to the decoder):
  fe.window [400], fe.fb [128][257]       symmetric Hann window, Slaney mel filters (as the HF feature extractor)
  sub.conv0.{w,b}, sub.dw{2,3}.{w,b}      [9][C] taps, [C]
  sub.pw{2,3}.{w,b}, sub.out.{w,b}        pointwise convs [C][C]; output linear [d][16*C] with columns in [f][c] order
  l<i>.ffn{1,2}.gu.{w,b} [2*ffn][d]       gate rows, then up rows (SwiGLU: silu(gate) * up)
  l<i>.ffn{1,2}.down.{w,b} [d][ffn]
  l<i>.att.{q,k,v}.w [d][d], l<i>.att.o.{w,b}, l<i>.att.qn [hd], l<i>.att.kn [hd]    per-head RMSNorm gains
  l<i>.conv.pw1.{w,b} [2d][d], l<i>.conv.dw.{w,b} [k][d], l<i>.conv.pw2.{w,b} [d][d]
  dec.bridge.w [D][d]                     encoder output -> decoder width (no bias)
  dec.ckv.w [L*2*D][D]                    per decoder layer: cross-attention K rows, then V rows
  dec.emb.w [V][D]                        token embedding = LM head (tied); dec.norm [D] final RMSNorm gain
  d<i>.sa.qkv.w [(H + 2 KV) hd][D], d<i>.sa.{qn,kn} [hd], d<i>.sa.o.w [D][D]
  d<i>.ca.q.w [D][D], d<i>.ca.{qn,kn} [hd], d<i>.ca.o.w [D][D]
  d<i>.ffn.gu.w [2*F][D], d<i>.ffn.down.w [D][F]
  vocab   bytes: per token id one length byte and the UTF-8 / raw bytes the token decodes to (special tokens: empty)
  aed.cfg bytes: u32 [dec_ffn, dec_hd, enc_hd, rms_eps*1e12, start, startofcontext, startoftranscript, pnc,
                     verbatim, clean, unklang, eos, max_len, max_clip_samples, boundary_samples, energy_window,
                     n_lang, lang ids...]
  aed.langs bytes: NUL-separated language codes (same order as the ids)
"""
import argparse, json, math, os, struct
import numpy as np, torch
from safetensors.torch import load_file

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("out")
ap.add_argument("--quant", choices=["f32", "f16", "q8", "q4"], default="q8")
ap.add_argument("--group", type=int, default=32, help="int4 group size along K")
ap.add_argument("--q8-decoder", action="store_true", help="with --quant q4: keep the decoder (and bridge) in int8")
ap.add_argument("--keep-f32", default="", help="comma-separated regexes: matrices to keep in f32")
ap.add_argument("--keep-f16", default="", help="comma-separated regexes: matrices to store as f16")
args = ap.parse_args()

cfg = json.load(open(f"{args.src}/config.json"))
ec, dc = cfg["encoder_config"], cfg["decoder_config"]
pc = json.load(open(f"{args.src}/processor_config.json"))
fe = pc.get("feature_extractor", pc)
sd = {k: v.float().numpy() for k, v in load_file(f"{args.src}/model.safetensors").items() if not k.endswith("num_batches_tracked")}

d, H, L, FF, K = ec["hidden_size"], ec["num_attention_heads"], ec["num_hidden_layers"], ec["intermediate_size"], ec["conv_kernel_size"]
hd = d // H
C = ec["subsampling_conv_channels"]
D, DL, DH, DKV, DF = dc["hidden_size"], dc["num_hidden_layers"], dc["num_attention_heads"], dc["num_key_value_heads"], dc["intermediate_size"]
dhd = dc.get("head_dim") or D // DH
V = dc["vocab_size"]
assert ec["subsampling_factor"] == 8 and ec["subsampling_conv_kernel_size"] == 3 and ec["subsampling_conv_stride"] == 2
assert ec["num_mel_bins"] == 128 and ec["hidden_act"] == "silu" and dc["hidden_act"] == "silu"
assert ec.get("num_key_value_heads", H) == H and not ec.get("attention_bias", False) and ec["mlp_bias"] and ec["convolution_bias"]
assert not dc.get("attention_bias", False) and not dc.get("mlp_bias", False)
assert ec["rope_parameters"]["rope_theta"] == 10000.0 and dc["rope_parameters"]["rope_theta"] == 10000.0
assert ec["rope_parameters"].get("rope_type", "default") == "default" and dc["rope_parameters"].get("partial_rotary_factor", 1.0) == 1.0
assert (fe["sampling_rate"], fe["n_fft"], fe["hop_length"], fe["win_length"], fe["feature_size"]) == (16000, 512, 160, 400, 128)
assert abs(fe["preemphasis"] - 0.97) < 1e-9
eps = ec["rms_norm_eps"]; assert eps == dc["rms_norm_eps"]
assert hd % 16 == 0 and dhd % 16 == 0 and D % 16 == 0

T = {}  # name -> (array, kind) kind: None (f32), "m" (matrix), "md" (decoder matrix), "emb"
def put(name, a, kind=None):
    assert len(name) < 64, name
    T[name] = (np.ascontiguousarray(a, dtype=np.float32), kind)

# ------------------------------------------------------------------ front end (as the HF feature extractor computes it)
def mel_filter_bank(num_frequency_bins, num_mel_filters, min_frequency, max_frequency, sampling_rate,
                    norm="slaney", mel_scale="slaney"):
    """Slaney mel scale and norm, triangular filters on the FFT bin frequencies: the same values as
    transformers.audio_utils.mel_filter_bank (checked in the tests), without depending on transformers."""
    def hz_to_mel(f):
        f_sp, mels = 200.0 / 3, f / (200.0 / 3)
        min_log_hz, logstep = 1000.0, math.log(6.4) / 27.0
        if f >= min_log_hz:
            mels = min_log_hz / f_sp + math.log(f / min_log_hz) / logstep
        return mels

    def mel_to_hz(m):
        f_sp, freqs = 200.0 / 3, m * (200.0 / 3)
        min_log_hz, logstep = 1000.0, math.log(6.4) / 27.0
        if m >= min_log_hz / f_sp:
            freqs = min_log_hz * math.exp(logstep * (m - min_log_hz / f_sp))
        return freqs

    mel_freqs = np.array([mel_to_hz(m) for m in np.linspace(hz_to_mel(min_frequency), hz_to_mel(max_frequency),
                                                           num_mel_filters + 2)], dtype=np.float64)
    fft_freqs = np.linspace(0, sampling_rate // 2, num_frequency_bins, dtype=np.float64)
    fdiff = np.diff(mel_freqs)
    ramps = mel_freqs[:, None] - fft_freqs[None, :]
    lower, upper = -ramps[:-2] / fdiff[:-1, None], ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0.0, np.minimum(lower, upper)).astype(np.float32)
    if norm == "slaney":  # as in transformers: the triangles are cast to dtype first, then normalized in place
        weights *= np.expand_dims(2.0 / (mel_freqs[2:] - mel_freqs[:-2]), 1)
    return weights

fb = mel_filter_bank(257, 128, 0.0, 8000.0, 16000)  # (128, 257)
put("fe.window", torch.hann_window(400, periodic=False, dtype=torch.float32).numpy())
put("fe.fb", fb)

# ------------------------------------------------------------------ subsampling
P = "encoder.pre_encode."
put("sub.conv0.w", sd[P + "conv.0.weight"].reshape(C, 9).T); put("sub.conv0.b", sd[P + "conv.0.bias"])
for i, (dw, pw) in zip((2, 3), ((2, 3), (5, 6))):
    put(f"sub.dw{i}.w", sd[P + f"conv.{dw}.weight"].reshape(C, 9).T); put(f"sub.dw{i}.b", sd[P + f"conv.{dw}.bias"])
    put(f"sub.pw{i}.w", sd[P + f"conv.{pw}.weight"].reshape(C, C), "m"); put(f"sub.pw{i}.b", sd[P + f"conv.{pw}.bias"])
F3 = 128 // 8
Wo = sd[P + "out.weight"].reshape(d, C, F3).transpose(0, 2, 1).reshape(d, F3 * C)  # columns c*16+f -> f*C+c
put("sub.out.w", Wo, "m"); put("sub.out.b", sd[P + "out.bias"])

# ------------------------------------------------------------------ encoder
for i in range(L):
    p, o = f"encoder.layers.{i}.", f"l{i}."
    g = lambda n: sd[p + n]
    for f in (1, 2):
        gam = g(f"norm_feed_forward{f}.weight")
        Wg, Wu = g(f"feed_forward{f}.gate_proj.weight") * gam, g(f"feed_forward{f}.up_proj.weight") * gam
        put(o + f"ffn{f}.gu.w", np.concatenate([Wg, Wu]), "m")
        put(o + f"ffn{f}.gu.b", np.concatenate([g(f"feed_forward{f}.gate_proj.bias"), g(f"feed_forward{f}.up_proj.bias")]))
        put(o + f"ffn{f}.down.w", 0.5 * g(f"feed_forward{f}.down_proj.weight"), "m")
        put(o + f"ffn{f}.down.b", 0.5 * g(f"feed_forward{f}.down_proj.bias"))
    gam = g("norm_self_att.weight")
    for n in "qkv":
        put(o + f"att.{n}.w", g(f"self_attn.linear_{n}.weight") * gam, "m")
    put(o + "att.o.w", g("self_attn.linear_out.weight"), "m"); put(o + "att.o.b", g("self_attn.linear_out.bias"))
    put(o + "att.qn", g("self_attn.q_norm.weight") / math.sqrt(hd)); put(o + "att.kn", g("self_attn.k_norm.weight"))
    gam = g("norm_conv.weight")
    put(o + "conv.pw1.w", g("conv.pointwise_conv1.weight").reshape(2 * d, d) * gam, "m")
    put(o + "conv.pw1.b", g("conv.pointwise_conv1.bias"))
    bn_s = g("conv.batch_norm.weight") / np.sqrt(g("conv.batch_norm.running_var") + 1e-5)
    put(o + "conv.dw.w", (g("conv.depthwise_conv.weight").reshape(d, K) * bn_s[:, None]).T)
    put(o + "conv.dw.b", (g("conv.depthwise_conv.bias") - g("conv.batch_norm.running_mean")) * bn_s + g("conv.batch_norm.bias"))
    put(o + "conv.pw2.w", g("conv.pointwise_conv2.weight").reshape(d, d), "m"); put(o + "conv.pw2.b", g("conv.pointwise_conv2.bias"))

# ------------------------------------------------------------------ decoder
P = "transf_decoder._decoder."
put("dec.bridge.w", sd[P + "encoder_bridge.weight"] * sd["encoder.final_norm.weight"], "md")
ckv = []
for i in range(DL):
    p, o = f"{P}layers.{i}.", f"d{i}."
    g = lambda n: sd[p + n]
    gam = g("self_norm.weight")
    put(o + "sa.qkv.w", np.concatenate([g(f"self_attention.{n}_proj.weight") for n in "qkv"]) * gam, "md")
    put(o + "sa.qn", g("self_attention.q_norm.weight") / math.sqrt(dhd)); put(o + "sa.kn", g("self_attention.k_norm.weight"))
    put(o + "sa.o.w", g("self_attention.o_proj.weight"), "md")
    put(o + "ca.q.w", g("cross_attention.q_proj.weight") * g("cross_norm.weight"), "md")
    put(o + "ca.qn", g("cross_attention.q_norm.weight") / math.sqrt(dhd)); put(o + "ca.kn", g("cross_attention.k_norm.weight"))
    put(o + "ca.o.w", g("cross_attention.o_proj.weight"), "md")
    ckv += [g("cross_attention.k_proj.weight"), g("cross_attention.v_proj.weight")]
    gam = g("ffn_norm.weight")
    put(o + "ffn.gu.w", np.concatenate([g("ffn.gate_proj.weight"), g("ffn.up_proj.weight")]) * gam, "md")
    put(o + "ffn.down.w", g("ffn.down_proj.weight"), "md")
    assert T[o + "sa.qkv.w"][0].shape == ((DH + 2 * DKV) * dhd, D)
put("dec.ckv.w", np.concatenate(ckv), "md")
put("dec.emb.w", sd[P + "embedding.token_embedding.weight"], "emb")
put("dec.norm", sd[P + "final_norm.weight"])

# ------------------------------------------------------------------ vocabulary and prompt
tok = json.load(open(f"{args.src}/tokenizer.json"))
assert tok["model"]["type"] == "BPE" and tok["model"]["byte_fallback"]
vocab = tok["model"]["vocab"]
pieces = [None] * V
for p_, i in vocab.items(): pieces[i] = p_
special = {a["id"] for a in tok["added_tokens"] if a.get("special")}
for a in tok["added_tokens"]: pieces[a["id"]] = a["content"]
assert all(p_ is not None for p_ in pieces)
ids = {p_: i for i, p_ in enumerate(pieces)}
vb = bytearray()
for i, p_ in enumerate(pieces):
    if i in special: b = b""
    elif len(p_) == 6 and p_.startswith("<0x") and p_.endswith(">"): b = bytes([int(p_[3:5], 16)])
    else: b = p_.replace("▁", " ").encode()
    assert len(b) < 256
    vb += bytes([len(b)]) + b
langs = [l for l in pc.get("prompt_slots", {}).get("language", {}).get("values", []) if l]
if not langs: langs = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"]
lang_ids = [ids[f"<|{l}|>"] for l in langs]
gen = json.load(open(f"{args.src}/generation_config.json"))
cfgw = [DF, dhd, hd, int(round(eps * 1e12)), cfg["decoder_start_token_id"], ids["<|startofcontext|>"], ids["<|startoftranscript|>"],
        ids["<|pnc|>"], ids["<|verbatim|>"], ids["<|clean|>"], ids["<|unklang|>"], gen["eos_token_id"], gen.get("max_length", 512),
        int(round(fe.get("max_audio_clip_s", 35) * 16000)), int(round(fe.get("overlap_chunk_second", 5) * 16000)),
        fe.get("min_energy_window_samples", 1600), len(langs)] + lang_ids
assert ids["<|endoftext|>"] == gen["eos_token_id"]

# ------------------------------------------------------------------ quantization and writing
def q8(W):
    s = np.abs(W).max(1, keepdims=True) / 127.0; s[s == 0] = 1
    return np.clip(np.round(W / s), -127, 127).astype(np.int8), s.astype(np.float32), W.shape[1]

def q4(W, G):
    N, Kd = W.shape
    if Kd % G: G = 16
    Wg = W.reshape(N, Kd // G, G)
    amax = np.abs(Wg).max(2, keepdims=True); amax[amax == 0] = 1e-8
    best_s, best_e = None, None
    for f in np.linspace(0.70, 1.0, 16):  # per-group MSE-optimal clipping search
        s = (amax * f / 7.0).astype(np.float16).astype(np.float32)
        e = ((np.clip(np.round(Wg / s), -8, 7) * s - Wg) ** 2).sum(2, keepdims=True)
        if best_e is None: best_s, best_e = s, e
        else:
            m = e < best_e; best_s = np.where(m, s, best_s); best_e = np.where(m, e, best_e)
    qv = np.clip(np.round(Wg / best_s), -8, 7).astype(np.int8).reshape(N, Kd)
    lo, hi = (qv[:, 0::2] & 0xF).astype(np.uint8), (qv[:, 1::2] & 0xF).astype(np.uint8)
    return (lo | (hi << 4)).astype(np.uint8), best_s.reshape(N, Kd // G).astype(np.float16), G

hp = [L, d, H, FF, K, 128, 512, 160, 400, V, DL, C, D, 2, DH, DKV]
tmp = args.out + ".tmp"
entries, off = [], 0
stats = {"f32": 0, "f16": 0, "i8": 0, "q4": 0}
blob = open(tmp, "wb")
def add_blob(b):
    global off
    pad = (-off) % 64
    blob.write(b"\0" * pad); off += pad
    start = off; blob.write(b); off += len(b); return start
import re
keep32 = [re.compile(p) for p in args.keep_f32.split(",") if p]
keep16 = [re.compile(p) for p in args.keep_f16.split(",") if p]
for name, (a, kind) in T.items():
    if kind and any(p.search(name) for p in keep32): kind = None
    if kind and kind != "emb" and any(p.search(name) for p in keep16): kind = "f16"
    if kind and (args.quant == "f16" or kind == "f16") and kind != "emb":
        h = a.astype(np.float16); assert np.isfinite(h).all(), name
        stats["f16"] += a.size; o1 = add_blob(h.tobytes()); entries.append((name, 4, a.shape, 0, o1, h.nbytes, 0, 0))
    elif kind and args.quant != "f32":
        if args.quant == "q8" or kind == "emb" or (kind == "md" and args.q8_decoder): qv, s, G = q8(a); dt = 1
        else: qv, s, G = q4(a, args.group); dt = 2
        stats["i8" if dt == 1 else "q4"] += a.size
        o1 = add_blob(qv.tobytes()); o2 = add_blob(s.tobytes())
        entries.append((name, dt, a.shape, G, o1, qv.nbytes, o2, s.nbytes))
    else:
        stats["f32"] += a.size; o1 = add_blob(a.tobytes()); entries.append((name, 0, a.shape, 0, o1, a.nbytes, 0, 0))
for name, b in (("vocab", bytes(vb)), ("aed.cfg", struct.pack(f"<{len(cfgw)}I", *cfgw)),
                ("aed.langs", b"\0".join(l.encode() for l in langs) + b"\0")):
    o1 = add_blob(b); entries.append((name, 3, (len(b),), 0, o1, len(b), 0, 0))
blob.close()

hdr = struct.pack("<4sII16I", b"TSTT", 3, len(entries), *hp)
base = (len(hdr) + 128 * len(entries) + 63) & ~63
with open(args.out, "wb") as f:
    f.write(hdr)
    for name, dt, shape, G, o1, n1, o2, n2 in entries:
        sh = list(shape) + [1] * (4 - len(shape))
        f.write(struct.pack("<64sII4IIIQQQQ", name.encode(), dt, len(shape), *sh, G, 0, base + o1, n1, (base + o2) if n2 else 0, n2))
    f.write(b"\0" * (base - f.tell()))
    with open(tmp, "rb") as b:
        while True:
            chunk = b.read(1 << 24)
            if not chunk: break
            f.write(chunk)
os.remove(tmp)
print(f"wrote {args.out}: {len(entries)} tensors, params f32={stats['f32']} f16={stats['f16']} i8={stats['i8']} q4={stats['q4']}, "
      f"{(base + off) / 1e6:.1f} MB")
