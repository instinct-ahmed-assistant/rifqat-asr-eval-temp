"""FastConformer (NeMo) text-level check, same scoring as whisper_eval.py."""
import json, sys, io, time, re, difflib, requests, tempfile, os
import soundfile as sf
from librosa.core import load
from quran_transcript import Aya
import nemo.collections.asr as nemo_asr
from common import pick
NPV = int(sys.argv[1]); LABEL = sys.argv[2]; OUT = sys.argv[3]
def norm(s):
    s = re.sub(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]", "", s)
    s = re.sub("[\u0622\u0623\u0625\u0671]", "\u0627", s).replace("\u0649", "\u064A").replace("\u0629", "\u0647")
    return re.sub(r"[^\u0621-\u064A ]", "", s).split()
refs = {v: norm(Aya(112, v).get().uthmani) for v in (1, 2, 3, 4)}
picked = pick(LABEL, NPV); print("picked", len(picked), flush=True)
from huggingface_hub import hf_hub_download
path = hf_hub_download("mohammed/fastconformer-quran-ar", "phase3_full/phase3_full_wer0.0014.nemo")
model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(path, map_location="cpu"); model.eval()
res = []
for i, row in enumerate(picked):
    try:
        wav = requests.get(row["audio"][0]["src"], timeout=60).content
        wave, _ = load(io.BytesIO(wav), sr=16000, mono=True)
        p = f"/tmp/c{i}.wav"; sf.write(p, wave, 16000)
        t0 = time.time(); out = model.transcribe([p]); dt = time.time() - t0; os.remove(p)
        r0 = out[0]; txt = r0.text if hasattr(r0, "text") else (r0[0] if isinstance(r0, (list, tuple)) else str(r0))
        hyp = norm(txt); ref = refs[row["verse_number"]]
        sm = difflib.SequenceMatcher(None, hyp, ref, autojunk=False)
        wd = sum(max(i2 - i1, j2 - j1) for t, i1, i2, j1, j2 in sm.get_opcodes() if t != "equal")
        res.append({"i": i, "label": LABEL, "verse": row["verse_number"], "hyp": " ".join(hyp), "ref": " ".join(ref), "word_dist": wd, "secs": dt, "dur": len(wave) / 16000})
    except Exception as e:
        res.append({"i": i, "label": LABEL, "verse": row["verse_number"], "error": repr(e)[:300]})
    if i % 20 == 0: print(i, res[-1].get("secs"), res[-1].get("word_dist"), res[-1].get("error"), flush=True)
json.dump(res, open(OUT, "w"), ensure_ascii=False)
ok = [r for r in res if "word_dist" in r]
print("DONE fastconformer", LABEL, len(ok), "ok of", len(res))
for T in (1, 2, 3):
    print(f"RESULT fastconformer {LABEL} word-dist>={T}: {sum(r['word_dist']>=T for r in ok)}/{len(ok)}")
