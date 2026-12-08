# Models

tstt runs NVIDIA's open NeMo checkpoints after a one-time conversion to its own `.tstt` file. **The source repository
does not include any model weights**: you download the checkpoint from NVIDIA's Hugging Face page and convert it
locally. The exception is the local app installer (README, "Local app"): the GitHub release it downloads from carries
`tiny.q8.tstt` and `accurate.q8.tstt`, converted with the commands below (`.github/workflows/release.yml`), with
NVIDIA's attribution and the CC-BY-4.0 notice in `MODELS-LICENSE.txt` (written by `tools/release.sh`).

| | Tiny | Accurate |
|---|---|---|
| Checkpoint | [`nvidia/stt_en_conformer_ctc_small`](https://huggingface.co/nvidia/stt_en_conformer_ctc_small) | [`nvidia/parakeet-tdt_ctc-110m`](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m) |
| Architecture | Conformer, 16 blocks, d = 176, CTC | FastConformer, 17 blocks, d = 512, TDT (+ auxiliary CTC head) |
| Parameters | 13.2M | 114M |
| Licence | CC-BY-4.0 | CC-BY-4.0 |
| `.nemo` download | 47 MB | 437 MB |
| `.tstt` int8 | 13.9 MB | 116.5 MB (117.2 MB with row sums) |
| WER, LibriSpeech clean / other (int8) | 3.49 / 7.89 | 2.40 / 5.30 |
| Peak memory, 35 s clip | ~30–36 MiB | ~130–138 MiB |

Both checkpoints are published by NVIDIA under the
[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) licence (as stated on their model
cards). If you distribute a converted `.tstt` file, it is a derivative of NVIDIA's model: keep the attribution and
the licence. Check the model card for the current terms.

Both are English-only. Accuracy on noisy, accented or telephone audio is much lower than on LibriSpeech (read speech).

## Converting

The converter needs Python 3.10+ with `numpy`, `pyyaml` and `torch` (CPU-only is fine). The C engine itself needs
none of this.

```sh
uv venv -p 3.13 .venv && uv pip install -p .venv/bin/python numpy pyyaml torch
# or: python3 -m venv .venv && .venv/bin/pip install numpy pyyaml torch
#     (on Linux, add --index-url https://download.pytorch.org/whl/cpu to avoid the CUDA build)

# Tiny
mkdir -p models/tiny
curl -fL https://huggingface.co/nvidia/stt_en_conformer_ctc_small/resolve/main/stt_en_conformer_ctc_small.nemo \
  -o models/tiny.nemo && tar -xf models/tiny.nemo -C models/tiny
.venv/bin/python tools/convert.py models/tiny models/tiny.q8.tstt --quant q8 --fold-ln

# Accurate (TDT head)
mkdir -p models/accurate
curl -fL https://huggingface.co/nvidia/parakeet-tdt_ctc-110m/resolve/main/parakeet-tdt_ctc-110m.nemo \
  -o models/accurate.nemo && tar -xf models/accurate.nemo -C models/accurate
.venv/bin/python tools/convert.py models/accurate models/accurate.q8.tstt --quant q8 --fold-ln --tdt
# optional, x86 with AVX-VNNI: store the weight row sums so the model loads in ~1 ms instead of ~8 ms
python3 tools/add_rowsums.py models/accurate.q8.tstt models/accurate.q8rs.tstt
```

A `.nemo` file is a tar archive; the converter reads `model_config.yaml`, `model_weights.ckpt` and the vocabulary
from the extracted directory. Conversion takes seconds (int4 with GPTQ: a few minutes). The extracted directory can
be deleted afterwards.

`tools/make_models.sh` builds every Tiny variant (f32, int8, int4) from `models/nemo`.

### Weight formats (`--quant`)

| `--quant` | What is stored | Notes |
|---|---|---|
| `f32` | float32 | the reference; 4× the int8 size |
| `f16` | every matrix-multiply weight as IEEE half | runs on an f16 GEMM on arm64 CPUs with FP16 arithmetic (Apple M-series); elsewhere it is widened to f32 at load, which costs memory: prefer int8 or f32 on x86 |
| `q8` | int8, one f32 scale per output row | **recommended**; use with `--fold-ln` |
| `q4` | 4-bit, one f16 scale per group of 32 (or 16) along K | smaller download; unpacked and requantized to per-channel int8 at load, so it runs at int8 speed with int8 memory. `--gptq data/calib.tsv` uses GPTQ calibration (needs calibration audio, never test data) |

- `--fold-ln` folds each LayerNorm's γ/β into the following linear layer. It is exact in fp32 and helps the
  quantized files.
- `--tdt` (hybrid TDT/CTC checkpoints) adds the TDT head; the engine then decodes with TDT by default and `--ctc`
  selects the CTC head.
- `--group 32|16` sets the int4 group size. When K is not a multiple of 32 the converter falls back to 16 and says so
  (`--strict-group` makes it an error). The Tiny model's d = 176 means most of its matrices use group 16.

The converter also folds, exactly in fp32: xscale √d into the subsampling output layer (if the model uses it),
BatchNorm into the depthwise convolution, the 0.5 macaron factor into FFN linear2, and 1/√d_k into the query
projection and the positional biases.

Supported: NeMo Conformer-CTC with `striding` ×4 subsampling, and FastConformer with `dw_striding` ×8 subsampling,
CTC or hybrid TDT/CTC. The converter rejects other variants with an assertion (another preprocessor, limited
attention context, causal convolutions, ...). Other checkpoints of these two families may work but are untested.

## Cohere Transcribe 2.0 (multilingual encoder-decoder)

tstt also runs Cohere's open speech recognition models, an attention encoder-decoder (FastConformer encoder,
Transformer decoder): 14 languages (ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh), cased and punctuated
output, a verbatim and a clean transcript mode.

| | Nano | 2B |
|---|---|---|
| Checkpoint | [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) |
| Architecture | encoder 24 blocks d = 768, decoder 4 layers d = 1024 | encoder 48 blocks d = 1280, decoder 8 layers d = 1024 |
| Parameters | 442M | 2.1B |
| Licence | Apache-2.0 | Apache-2.0 |
| `.tstt` int8 | 446 MB | 2.14 GB |
| Resident memory, int8, 25 s clip / 10 min file (weights included) | 463 / 630 MiB | 2.04 / 2.28 GiB |
| WER, LibriSpeech test-clean (whole set, int8 / f16) | 1.66% / 1.59% | 1.44% (int8) |
| 10 min of audio, int8, 1 thread / 6 threads (Apple M5 Pro, SME2) | 7.1 s / 3.1 s | 22.3 s / 10.4 s |

Measured with the Open ASR leaderboard's English text normalizer (`tools/wer.py`). Transcripts of `--quant f32`
files are identical to the reference implementation (Hugging Face transformers, `cohere_asr_v2`, without dither) on
all 28 clips of the checkpoints' `tests/samples.json` (Nano, verbatim and clean; `tools/cohere_check.py`); f16 files
match it on 28/28 (Nano) and 26/28 (2B, 27/28 against NeMo), int8 files differ by a word or a punctuation mark on
about half of them, at the accuracy above.

```sh
# Nano (912 MB download) or 2B (4.3 GB): config.json, processor_config.json, generation_config.json,
# tokenizer.json, model.safetensors from the Hugging Face repository into models/cohere-nano/
python3 tools/convert_cohere.py models/cohere-nano models/cohere-nano.q8.tstt --quant q8
build/tstt -m models/cohere-nano.q8.tstt -t 6 --lang en recording.wav     # --lang: default detect; --clean
```

The converter needs `numpy`, `torch`, `safetensors` and `transformers` (for the mel filter bank). `--quant` is
`f32`, `f16`, `q8` (recommended) or `q4` (experimental: RTN int4, group 32, 258 MB for Nano, noticeably less accurate on
Chinese / Japanese / Korean in a small test; `--q8-decoder` keeps the decoder in int8);
`--keep-f32` / `--keep-f16` take regular expressions of tensor names to leave out of the quantization.

How it runs (`src/aed.c`):

- **Front end:** 128-bin log-mel as the Hugging Face feature extractor (zero-padded STFT, per-feature normalization
  over the valid frames). No dither.
- **Encoder:** dw_striding ×8 subsampling with SiLU, then per block RMSNorm → SwiGLU FFN (×0.5) → rotary self-attention
  with per-head QK RMSNorm → convolution module (BatchNorm folded) → SwiGLU FFN (×0.5). int8 GEMMs and int8 attention
  products as for the NeMo models. The converter folds every RMSNorm gain into the following linear layers, 1/√head_dim
  into the query norm gain and the encoder's final norm gain into the bridge to the decoder.
- **Long audio:** over 30 s, the audio is split as the reference does (chunks of at most 35 s ending at the quietest
  100 ms window of their last 5 s), so transcripts match it. Each chunk is encoded on its own, and the cross-attention
  keys and values of every decoder layer are computed in one GEMM per layer and stored as int8 operands.
- **Decoder:** greedy, up to 16 chunks at once (`TSTT_AED_BATCH`): every step runs all unfinished chunks as one batch of
  GEMM rows, so each decoder weight is read once per step for all of them (one sequence at a time, the decoder is
  memory-bound). Self-attention with GQA and RoPE over a growing f32 cache. Chunks are joined with a space (none for
  Chinese and Japanese, or for detected-language text that starts with Han or kana).
- Transcripts are bit-identical for any thread count and any batch size.

Format version 3 (attention encoder-decoder): hyper-parameters `[enc layers, d, heads, ffn, conv kernel, 128, 512,
160, 400, vocab, dec layers, sub channels, dec d, 2, dec heads, dec kv heads]`; the tensors are listed at the top of
`tools/convert_cohere.py`, including `aed.cfg` (decoder FFN size, head sizes, RMSNorm epsilon, prompt token ids, end
token, maximum length, chunking constants, language token ids) and `aed.langs`. The vocabulary is stored as one length
byte and the decoded bytes per token (byte-fallback tokens as their byte, special tokens empty).

## The `.tstt` file format

Little-endian:

1. **Header:** `TSTT`, version (u32), tensor count (u32), 16 hyper-parameters (u32).
2. **Directory:** one 128-byte entry per tensor: name (64 bytes, NUL-terminated), dtype, ndim, shape[4], group size,
   data offset and size, scale offset and size.
3. **Data.** Every tensor starts on a 64-byte boundary, so the engine uses the weights directly from the memory map.

dtypes: 0 = f32; 1 = int8 with one f32 scale per (row, group), per-channel being group = K; 2 = 4-bit, two per byte,
one f16 scale per (row, group); 3 = raw bytes (vocabulary, TDT config, stored row sums); 4 = f16.

Hyper-parameter 13 is the subsampling type (0 = `striding` ×4, 1 = `dw_striding` ×8) and 11 its channel count.
**Version 1** has a CTC head only. **Version 2** (`--tdt`) adds a TDT head: hyper-parameters 14 and 15 are the
prediction-network and joint hidden sizes, and the tensors `tdt.cfg` (max symbols, durations), `tdt.gx` (embedding ×
W_ihᵀ + LSTM biases, one row per previous token), `tdt.whh.w`, `tdt.pred.*`, `tdt.enc.*` and `tdt.out.*`.

`tools/add_rowsums.py` adds one raw-bytes tensor `<matrix>.ws` (N little-endian int32) per int8 per-channel matrix.
The version and every existing tensor stay the same, so older engines read these files and ignore the extra tensors.

### Validation

The file is treated as untrusted input. At load tstt checks: header size and magic; the tensor count against the file
size; every hyper-parameter's range and the front-end constants (80 mels, n_fft 512, hop 160, window 400); for every
tensor a NUL-terminated name, a known dtype, 1–4 dimensions, a byte size matching dtype × shape, a 64-byte-aligned
offset inside the file (overflow-safe), and for quantized tensors a group that divides K with a scale block of exactly
the right size; every matrix and vector shape against the values implied by the hyper-parameters; stored row sums
within the range a sum of K int8 values can have; and a bounded walk over the vocabulary (version 3: also the
`aed.cfg` values, token ids and language table, and the 128-mel front end). A malformed file returns
NULL, never crashes; `make test` runs a crafted-file corpus and random mutations under AddressSanitizer.
