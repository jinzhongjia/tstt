"""Compare tstt transcripts with the reference transcripts of the Cohere repo's tests/samples.json.
Usage: python tools/cohere_check.py BIN MODEL SAMPLES_DIR [--mode verbatim|clean] [--auto] [-t N] [--model-name nano]"""
import argparse, json, os, subprocess, sys
ap = argparse.ArgumentParser()
ap.add_argument("bin"); ap.add_argument("model"); ap.add_argument("dir")
ap.add_argument("--mode", default="verbatim"); ap.add_argument("--auto", action="store_true"); ap.add_argument("-t", default="8"); ap.add_argument("--extra", default="")
a = ap.parse_args()
d = json.load(open(os.path.join(a.dir, "samples.json")))
same = same_nemo = 0
for s in d["samples"]:
    ref = s["outputs"][a.mode]
    cmd = [a.bin, "-m", a.model, "-t", a.t] + a.extra.split() + (["--clean"] if a.mode == "clean" else []) + ([] if a.auto else ["--lang", s["language"]])
    hyp = subprocess.run(cmd + [os.path.join(a.dir, s["audio"])], capture_output=True, text=True).stdout.strip()
    ok, okn = hyp == ref["transcript"].strip(), hyp == ref.get("nemo_transcript", "").strip()
    same += ok; same_nemo += okn
    if not (ok or okn):
        print(f"DIFF {s['sample_id']}\n  ref : {ref['transcript']}\n  nemo: {ref.get('nemo_transcript')}\n  tstt: {hyp}")
print(f"{len(d['samples'])} clips: identical to transformers {same}, to NeMo {same_nemo}")
