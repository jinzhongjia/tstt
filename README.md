<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/spe-labs-logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/spe-labs-logo-light.png">
    <img alt="SPE Labs" src="docs/assets/spe-labs-logo-light.png" width="200">
  </picture>
</p>

<h1 align="center">tstt</h1>

<p align="center">
  <b>Speech to text that never leaves your device.</b><br>
  A tiny, fast speech recognition engine in plain C. No cloud, no GPU, no dependencies.
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#try-it-in-your-browser">Try it in your browser</a> ·
  <a href="docs/BENCHMARKS.md">Benchmarks</a> ·
  <a href="docs/MODELS.md">Models</a> ·
  <a href="docs/ARCHITECTURE.md">How it works</a> ·
  <a href="#roadmap">Roadmap</a>
</p>

<p align="center">
  <img src="docs/assets/hero.gif" alt="A voxel cube, the tstt engine, turning on a black background, with the line: Speech to text that stays on your device." width="720">
</p>

tstt turns speech into text on your own computer. It runs NVIDIA's open speech recognition models with an engine of
about 300 KB, written in C99, that needs nothing but libc. The audio never goes anywhere: there is no server, no
account and no network call. On a single desktop CPU core it transcribes an hour of audio in about 25 seconds, and
it uses a third of the memory of the other engines we measured on the same model.

*Speak freely.*

## Why tstt

- 🔒 **Private and offline.** Everything runs locally. Turn the Wi-Fi off and it keeps working.
- ⚡ **Fast on one core.** An hour of audio in **~25 s** on one core of an Intel Core Ultra 7 (NVIDIA Parakeet
  110M, 8-bit): 1.9× ONNX Runtime and over 4× the ggml engines on the same model. More threads go further.
- 🪶 **Tiny.** The whole engine is **235–310 KB** (stripped binary, arm64 / x86-64), with no dependencies beyond
  libc and libm. Models are memory-mapped and load in milliseconds. The Tiny model is a 14 MB file that runs in
  30–36 MiB of RAM.
- 🧩 **Portable.** One binary per architecture picks the best kernels for the CPU at run time (NEON, dotprod,
  FP16, AVX2, AVX-VNNI). The same engine compiles to **WebAssembly** with SIMD.

## Benchmarks

Same model (NVIDIA `parakeet-tdt_ctc-110m`, 8-bit, TDT head), same computer (Intel Core Ultra 7 265K), one CPU core:

<p align="center">
  <img src="docs/assets/benchmark.png" alt="Bar charts. Time to transcribe 1 hour of audio: tstt about 25 s, ONNX Runtime about 47 s, transcribe.cpp about 2 min 10 s, parakeet.cpp about 2 min 15 s. Peak memory on a 35 s clip: tstt 131 MB, ONNX Runtime 427 MB, transcribe.cpp 415 MB, parakeet.cpp 356 MB." width="640">
</p>

| Engine | Time for 1 h of audio | RTF | Peak memory (35 s clip) | WER clean / other |
|---|---:|---:|---:|---:|
| **tstt** | **~25 s** | **0.0068** | **131 MiB** | 2.40 / 5.30 |
| ONNX Runtime (sherpa-onnx) | ~47 s | 0.01305 | 427 MiB | 2.48 / 5.33 |
| transcribe.cpp | ~2 min 10 s | 0.036 | 415 MiB | 2.37 / 5.20 |
| parakeet.cpp | ~2 min 15 s | 0.0375 | 356 MiB | 2.36 / 5.19 |

Median of 3 runs over 22 minutes of LibriSpeech; WER on the full LibriSpeech test sets. The ggml engines (and the
memory figures of the other engines) come from an earlier pass on the same machine than the final tstt build, and the
131 MiB is from the build just before it; the final build uses 138 MiB by default (130 MiB with `--no-pos-cache`).
All of that, the thread scaling, Apple M2 and WebAssembly numbers, and the methodology are in
**[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

## Quick start

You need a C compiler and `make`. Converting a model also needs Python 3.10+ (once).

**1. Get the code, build and test**

```sh
git clone https://github.com/spelabs-ai/tstt.git
cd tstt
make          # build/tstt, plus a portable scalar reference build
make test     # kernel tests on every SIMD table, loader fuzzing and WAV edge cases (also under ASan + UBSan)
```

**2. Get a model.** tstt does not ship model weights: download NVIDIA's checkpoint and convert it.

```sh
uv venv -p 3.13 .venv && uv pip install -p .venv/bin/python numpy pyyaml torch
# (without uv: python3 -m venv .venv && .venv/bin/pip install numpy pyyaml torch)

mkdir -p models/tiny
curl -fL https://huggingface.co/nvidia/stt_en_conformer_ctc_small/resolve/main/stt_en_conformer_ctc_small.nemo \
  -o models/tiny.nemo && tar -xf models/tiny.nemo -C models/tiny
.venv/bin/python tools/convert.py models/tiny models/tiny.q8.tstt --quant q8 --fold-ln
```

For the more accurate model (437 MB download, 117 MB converted):

```sh
mkdir -p models/accurate
curl -fL https://huggingface.co/nvidia/parakeet-tdt_ctc-110m/resolve/main/parakeet-tdt_ctc-110m.nemo \
  -o models/accurate.nemo && tar -xf models/accurate.nemo -C models/accurate
.venv/bin/python tools/convert.py models/accurate models/accurate.q8.tstt --quant q8 --fold-ln --tdt
```

**3. Transcribe.** Input is a 16 kHz WAV (16-bit PCM or float32, mono or stereo).

```sh
say -o hello.wav --data-format=LEI16@16000 "Speech to text that never leaves your device."   # macOS
# any audio file: ffmpeg -i input.m4a -ar 16000 -ac 1 -c:a pcm_s16le hello.wav

build/tstt -m models/tiny.q8.tstt hello.wav
```

```text
speech to text that never leaves your device
```

The transcript goes to stdout; the engine's info lines (model, kernel table, timing) go to stderr. More options:

```sh
build/tstt -m models/accurate.q8.tstt -t 4 hello.wav     # 4 threads (same output for any thread count)
build/tstt -m models/tiny.q8.tstt a.wav b.wav c.wav      # several files, model loaded once
build/tstt -m models/tiny.q8.tstt -l list.tsv            # rows: id<TAB>wav_path  ->  id<TAB>transcript
tools/transcribe.sh -m models/tiny.q8.tstt memo.m4a      # macOS: any format afconvert reads
```

**4. Live demo.** Talk into your microphone and watch the text appear (needs [uv](https://docs.astral.sh/uv/)):

```sh
demo/run.sh      # builds the shared library, starts a server on 127.0.0.1:8765 and opens the page
```

The page sends microphone audio to the local server, which re-decodes the current utterance every 250 ms and
finalizes it after 700 ms of silence. Nothing leaves `127.0.0.1`. See [demo/README.md](demo/README.md).

**Use it as a library.** Link `build/libtstt.a` (or `make shared`) and include `src/tstt.h`:

```c
#include <stdio.h>
#include <stdlib.h>
#include "tstt.h"

int main(void) {
    tstt_model *m = tstt_load("models/tiny.q8.tstt");   /* NULL on any error; the file is fully validated */
    if (!m) return 1;
    float *pcm; int n;
    if (tstt_read_wav("hello.wav", &pcm, &n)) return 1;   /* or pass your own 16 kHz mono float samples */
    char text[4096];
    if (tstt_transcribe(m, pcm, n, text, sizeof text) >= 0) puts(text);
    free(pcm);
    tstt_free(m);
    return 0;
}
```

```sh
cc -O2 -std=c99 -Isrc example.c build/libtstt.a -lm -pthread -o example && ./example
```

## Try it in your browser

**https://tstt.spelabs.ai/** is a single page with two tabs. Tap the cube and talk.

- **In browser:** the engine compiled to WebAssembly runs in the tab. Pick **Tiny** (14 MB, fastest) or **Accurate**
  (the 110M model, 117 MB, best); it downloads on your first tap and is cached for later visits. With 4 threads
  (the page makes itself cross-origin isolated through its service worker) Accurate runs ~90× real time in Chrome on
  an M2 (~55× Firefox, ~100× Safari's engine), Tiny ~200×. Audio never leaves the tab.
- **Local app:** the page talks to the native engine on your own computer over `ws://127.0.0.1:8765`. Install and
  start it with one line (see [Local app](#local-app)).

Either way, nothing is sent to a remote server, and the page loads nothing from third parties. To run the page
yourself: `make wasm && python3 web/serve.py` (http://127.0.0.1:8000/). Browser support: Safari cannot use the
Local app tab from the https page (WebKit treats `ws://127.0.0.1` as mixed content), and Chrome asks for permission
to connect to apps on this device. Details, numbers and tests: [docs/WEB.md](docs/WEB.md).

## Local app

The web app's **Local app** tab talks to `tstt serve`, a small server built into the `tstt` binary. It listens on
127.0.0.1 only, answers only the web app's page (any other website gets HTTP 403), and runs the native engine. No
compiler, Python or sudo needed; on macOS or Linux:

```sh
curl -fsSL https://tstt.spelabs.ai/install.sh | sh                   # Tiny model (14 MB)
curl -fsSL https://tstt.spelabs.ai/install.sh | sh -s -- --accurate  # also the Accurate model (117 MB)
```

The script picks the binary for your OS and CPU (about 0.3–0.4 MB, static on Linux), downloads it and the model(s)
from this repository's GitHub release, checks every file's SHA-256, installs into `~/.tstt`, and starts
`tstt serve`. Then open https://tstt.spelabs.ai/ and pick **Local app**. Next time, run
`~/.tstt/bin/tstt serve`. To uninstall: `rm -rf ~/.tstt`. On Windows, run it in WSL.

From a clone, with a model in `models/`: `make && build/tstt serve`. Hosting `web/` on your own domain? Pass
`--allow-origin https://your-domain.example` to `tstt serve` (or `install.sh -s -- --allow-origin ...`). Options:
`tstt serve --help` (`--port`, `--model`, `--allow-origin`, `--threads`, ...). Details, security notes and numbers are
in [docs/WEB.md](docs/WEB.md#the-local-app-tstt-serve).

| Local app on | Status |
|---|---|
| macOS, Apple silicon | ✅ installer, browser tests (both models) on an M2 |
| macOS, Intel | 🟡 cross-compiled; runs under Rosetta 2, not tried on an Intel Mac |
| Linux x86-64 | ✅ installer + WebSocket client under WSL2 (Ubuntu 24.04, Core Ultra 7 265K); static binary |
| Linux arm64 | 🟡 static binary; installer + WebSocket client in an arm64 Alpine container on the M2, not on a Pi |
| Windows | ❌ no native build yet: use WSL2 |

## Platforms

| Platform | Status |
|---|---|
| macOS, Apple silicon (arm64) | ✅ developed and benchmarked on an M2 |
| Linux x86-64 (AVX2, AVX-VNNI) | ✅ tested and benchmarked under WSL2 (Ubuntu 24.04, gcc 13) on an Intel Core Ultra 7 265K |
| Linux arm64 | 🟡 `make test` passes in an arm64 Debian 12 container; the ARMv8.0 path (no dotprod) checked under QEMU as a Cortex-A72. Not run on real hardware |
| x86-64 without AVX2 | 🟡 baseline kernels selected automatically; tested under Rosetta 2 only |
| WebAssembly (WASI) | ✅ Node 22+ ([docs/WASM.md](docs/WASM.md)) and the browser ([web app](docs/WEB.md); tested in desktop Chrome (macOS, Windows), Firefox and WebKit through Playwright; not yet in real Safari or on phones) |
| Windows (native) | ❌ not yet: use WSL2 (MSVC lacks the POSIX threads/clock APIs used; MinGW untried) |
| Phones, Raspberry Pi, microcontrollers | 🔭 planned, see the [roadmap](#roadmap) |

## Models

tstt runs NVIDIA's open NeMo models. We built the engine, not the models; all credit for them goes to NVIDIA.

| | Tiny | Accurate |
|---|---|---|
| Model | [stt_en_conformer_ctc_small](https://huggingface.co/nvidia/stt_en_conformer_ctc_small) | [parakeet-tdt_ctc-110m](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m) |
| Size | 13M params, **14 MB** (int8) | 114M params, 117 MB (int8) |
| Memory (35 s clip) | ~30–36 MiB | ~130–138 MiB |
| WER, LibriSpeech clean / other | 3.5% / 7.9% | **2.4%** / 5.3% |
| 1 h of audio, 1 core (Core Ultra 7) | ~12 s | ~25 s |
| Licence | CC-BY-4.0 (NVIDIA) | CC-BY-4.0 (NVIDIA) |

Both are English only. **The source repository does not include the weights**: you download them from NVIDIA and
convert them yourself. The one exception is the [local app](#local-app) installer: its GitHub release carries the two
converted int8 files (`tiny.q8.tstt`, `accurate.q8.tstt`) with NVIDIA's attribution and the CC-BY-4.0 notice
(`MODELS-LICENSE.txt`). If you share converted files, keep NVIDIA's attribution and licence. Formats (f32,
f16, int8, int4 with GPTQ), conversion options and the file format: [docs/MODELS.md](docs/MODELS.md).

**Multilingual: Cohere Transcribe 2.0.** tstt also runs Cohere's Apache-2.0 encoder-decoder models,
[Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (442M parameters, 446 MB int8) and
[2B](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2.14 GB int8): 14 languages, cased and punctuated
transcripts. On an Apple M5 Pro (with SME2), one hour of audio takes about 42 s (Nano) or 2.2 min (2B) on one core,
18 s or 62 s on six. Convert them with `tools/convert_cohere.py`; the language is detected unless you pass `--lang`. Details,
accuracy and how long audio is batched: [docs/MODELS.md](docs/MODELS.md#cohere-transcribe-20-multilingual-encoder-decoder).

## How it works

```mermaid
flowchart LR
    A["🎙️ 16 kHz audio"] --> B["log-mel<br/>front end"]
    B --> C["int8 Conformer /<br/>FastConformer encoder"]
    C --> D["CTC or TDT<br/>greedy decoder"]
    D --> E["📝 text"]
    M[("model.tstt<br/>memory-mapped")] -.-> C
    K["CPU check at load:<br/>NEON · dotprod · FP16 · SME2<br/>AVX2 · AVX-VNNI"] -.-> C
```

- **No framework.** A log-mel front end that matches NeMo's preprocessing, the Conformer / FastConformer encoder and
  greedy CTC or TDT decoding, in about 3,900 lines of C99.
- **int8 everywhere it matters.** Weights are int8 per output channel; activations are quantized on the fly, and
  even the attention products run in int8. The integer arithmetic is exact, so the speed-ups never change the result.
- **Runtime CPU dispatch.** The kernels are compiled once per instruction set and the best table is chosen when the
  model loads, so one portable binary uses `sdot` / SME2 `smopa` on Apple silicon and `vpdpbusd` (AVX-VNNI) on recent Intel CPUs.
- **Memory-mapped weights.** The `.tstt` file is used in place: loading is a map plus validation, and the OS shares
  the pages between processes.
- **Deterministic threads.** Work is split so that every output is computed the same way, so transcripts are
  bit-identical for any thread count.
- **Treats model files as untrusted.** Every size, offset and shape is checked at load, and the loader is fuzzed
  under AddressSanitizer in `make test`.

The details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Limitations

- **Offline, not streaming.** Both models see the whole utterance (full-context attention, per-utterance
  normalization). The live demo re-decodes the current utterance, which is cheap but not true streaming.
- **Long recordings:** attention cost grows with the square of the length, and there is no built-in chunking yet.
  Split audio longer than a few minutes at silences (`demo/segmenter.py` does this with a simple energy VAD).
  `tstt_transcribe` accepts at most one hour per call.
- **16 kHz WAV input only;** there is no resampler in the engine (use `ffmpeg` or `afconvert`).
- **English only,** and accuracy is far lower on noisy, accented or telephone audio than on LibriSpeech.
- **Greedy decoding** only: no beam search, no language model, no timestamps yet.

## Roadmap

| | Status |
|---|---|
| A streaming model (chunked attention, results while you speak) | 🔭 planned |
| Phones (iOS, Android) | 🔭 planned |
| Raspberry Pi (tested on real hardware) | 🔭 planned |
| Microcontrollers (ESP32-S3 class: int4 kernels, static memory) | 🔭 planned |
| Native Windows build | 🔭 planned |
| Chunking for long audio, timestamps | 🔭 planned |

Nothing in this table works today. If one of these matters to you, open an issue.

## Contributing

Bug reports, platform test results and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md): in short,
`make test` must pass, and a change that touches the kernels or the model code must keep transcripts bit-identical
(or explain why not).

## License

The tstt engine is released under the [MIT License](LICENSE). The models are NVIDIA's and are licensed separately
(CC-BY-4.0, see [Models](#models)); tstt does not ship model weights.

<p align="center">
  <img src="docs/assets/endcard.png" alt="Speak freely. tstt, on your device, from SPE Labs." width="560"><br>
  Made by <b>SPE Labs</b>.
</p>
