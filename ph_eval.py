"""wav2vec2-quran-phonetics (word-trained CTC) applied to whole verses; ref = word_tr of Buraaq/quran-md-words joined."""
import json, sys, io, time, difflib, requests, torch
from librosa.core import load
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
from common import pick
NPV = int(sys.argv[1]); LABEL = sys.argv[2]; OUT = sys.argv[3]
import urllib.parse
refs = {}
for attempt in range(8):
    r = requests.get("https://datasets-server.huggingface.co/filter?dataset=Buraaq%2Fquran-md-words&config=default&split=train&where=" + urllib.parse.quote('"surah_id"=112') + "&offset=0&length=100", timeout=60)
    if r.status_code == 200: break
    time.sleep(5)
rows = [x["row"] for x in r.json()["rows"]]
for w in rows: refs.setdefault(w["ayah_id"], []).append((w["word_index"], w["word_tr"]))
refs = {a: " ".join(t for _, t in sorted(v)) for a, v in refs.items()}
print("refs", refs, flush=True)
picked = pick(LABEL, NPV); print("picked", len(picked), flush=True)
proc = Wav2Vec2Processor.from_pretrained("TBOGamer22/wav2vec2-quran-phonetics"); model = Wav2Vec2ForCTC.from_pretrained("TBOGamer22/wav2vec2-quran-phonetics").eval()
res = []
for i, row in enumerate(picked):
    try:
        wav = requests.get(row["audio"][0]["src"], timeout=60).content
        wave, _ = load(io.BytesIO(wav), sr=16000, mono=True)
        t0 = time.time()
        with torch.inference_mode():
            lg = model(**proc(wave, sampling_rate=16000, return_tensors="pt")).logits
        hyp = proc.batch_decode(torch.argmax(lg, -1))[0]; dt = time.time() - t0
        ref = refs[row["verse_number"]]
        h = hyp.replace("|", " ").replace(" ", ""); rr = ref.replace("|", " ").replace(" ", "")
        sm = difflib.SequenceMatcher(None, h, rr, autojunk=False)
        cd = sum(max(i2 - i1, j2 - j1) for t, i1, i2, j1, j2 in sm.get_opcodes() if t != "equal")
        res.append({"i": i, "label": LABEL, "verse": row["verse_number"], "hyp": hyp, "ref": ref, "char_dist": cd, "secs": dt, "dur": len(wave) / 16000})
    except Exception as e:
        res.append({"i": i, "label": LABEL, "verse": row["verse_number"], "error": repr(e)[:300]})
    if i % 20 == 0: print(i, res[-1].get("hyp"), res[-1].get("char_dist"), res[-1].get("error"), flush=True)
json.dump(res, open(OUT, "w"), ensure_ascii=False)
ok = [r for r in res if "char_dist" in r]
print("DONE phonetics", LABEL, len(ok), "ok of", len(res))
for T in (1, 2, 3, 5, 8):
    print(f"RESULT phonetics {LABEL} char-dist>={T}: {sum(r['char_dist']>=T for r in ok)}/{len(ok)}")
