"""Reference for Cohere Transcribe 2.0 (transformers cohere_asr_v2): transcribe WAVs, optionally dump activations.
Usage: python ref/cohere_ref.py MODEL_DIR [--lang en] [--mode verbatim] [--dump DIR] [--no-dither] a.wav ..."""
import argparse, os, sys, time
import numpy as np, soundfile as sf, torch
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("wavs", nargs="+")
ap.add_argument("--lang", default="en"); ap.add_argument("--mode", default="verbatim")
ap.add_argument("--dump"); ap.add_argument("--no-dither", action="store_true"); ap.add_argument("--threads", type=int, default=8)
a = ap.parse_args()
torch.set_num_threads(a.threads)
proc = AutoProcessor.from_pretrained(a.model)
if a.no_dither: proc.feature_extractor.dither = 0.0
model = AutoModelForSpeechSeq2Seq.from_pretrained(a.model, dtype=torch.float32).eval()
for w in a.wavs:
    audio, sr = sf.read(w, dtype="float32"); assert sr == 16000
    if audio.ndim > 1: audio = audio.mean(1)
    lang = a.lang
    if lang == "auto":
        lang = os.path.basename(w)[:2]
    inp = proc.apply_transcription_request(audio, language=lang, transcript_mode=a.mode)
    idx = inp.pop("audio_chunk_index", None)
    t0 = time.time()
    with torch.no_grad():
        if a.dump:
            os.makedirs(a.dump, exist_ok=True)
            feats = inp["input_features"]
            feats.numpy().astype(np.float32).tofile(f"{a.dump}/mel.f32")
            enc = model.model.encoder
            hs = enc.subsampler(feats, inp.get("attention_mask"))
            hs.numpy().tofile(f"{a.dump}/sub.f32")
            eo = enc(feats, attention_mask=inp.get("attention_mask"), output_hidden_states=True)
            for i, h in enumerate(eo.hidden_states[1:]): h.numpy().tofile(f"{a.dump}/l{i:02d}.f32")
            eo.last_hidden_state.numpy().tofile(f"{a.dump}/enc.f32")
        out = model.generate(**inp)
    dt = time.time() - t0
    txt = proc.decode(out, skip_special_tokens=True, audio_chunk_index=idx) if idx is not None else proc.decode(out, skip_special_tokens=True)
    if a.dump:
        np.array(out[0].tolist(), dtype=np.int32).tofile(f"{a.dump}/tokens.i32")
        print("ids", out[0].tolist(), file=sys.stderr)
    print(f"{os.path.basename(w)}\t{dt:.2f}s\t{txt if isinstance(txt, str) else txt[0]}")
