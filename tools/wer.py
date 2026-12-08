"""WER of tstt output ("id<TAB>hyp" lines) against a TSV (id, wav, samples, reference), with the Open ASR leaderboard's
English normalizer (whisper_normalizer), or CER (--cer, for Chinese / Japanese).
Usage: python tools/wer.py ref.tsv hyp.tsv [--cer] [--basic]"""
import sys, re, unicodedata
import jiwer
ref_tsv, hyp_tsv = sys.argv[1], sys.argv[2]
cer, basic = "--cer" in sys.argv, "--basic" in sys.argv
if basic or cer:
    from whisper_normalizer.basic import BasicTextNormalizer
    norm = BasicTextNormalizer()
else:
    from whisper_normalizer.english import EnglishTextNormalizer
    norm = EnglishTextNormalizer()
refs = {}
for line in open(ref_tsv, encoding="utf-8"):
    p = line.rstrip("\n").split("\t")
    refs[p[0]] = p[3] if len(p) > 3 else p[-1]
R, H = [], []
for line in open(hyp_tsv, encoding="utf-8"):
    p = line.rstrip("\n").split("\t")
    if p[0] in refs:
        r, h = norm(refs[p[0]]), norm(p[1] if len(p) > 1 else "")
        if cer: r, h = r.replace(" ", ""), h.replace(" ", "")
        if not r.strip(): continue
        R.append(r); H.append(h)
m = jiwer.cer(R, H) if cer else jiwer.wer(R, H)
print(f"{'CER' if cer else 'WER'} {100 * m:.2f}% over {len(R)} utterances")
