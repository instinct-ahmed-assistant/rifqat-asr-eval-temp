import requests, time, io, json, re, difflib, sys
import numpy as np
from librosa.core import load
from quran_transcript import Aya, quran_phonetizer, MoshafAttributes
from quran_muaalem import Muaalem
SUR = {"Al-Ikhlas":(112,4),"An-Nas":(114,6),"Al-Kafiroon":(109,6),"Al-Falaq":(113,5),"Al-Asr":(103,3)}
def norm(s):
    s = re.sub(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u08D3-\u08FF]", "", s)
    s = re.sub("[إأآٱا]", "ا", s); s = s.replace("ى","ي").replace("ی","ي").replace("ك","ك").replace("ک","ك").replace("ة","ه")
    return re.sub(r"[^\u0621-\u064A]", "", s)
refs_txt = {n: {v: Aya(s, v).get().uthmani for v in range(1, k+1)} for n,(s,k) in SUR.items()}
picked = []; off = 0; skipped = 0
while off < 6828:
    for a in range(12):
        r = requests.get(f"https://datasets-server.huggingface.co/rows?dataset=RetaSy%2Fquranic_audio_dataset&config=default&split=train&offset={off}&length=100", timeout=60)
        if r.status_code == 200: break
        print("retry", off, r.status_code, flush=True); time.sleep(20)
    else: print("fail", off); break
    for x in r.json().get("rows", []):
        w = x["row"]; n = str(w["Surah"]); lab = str(w["final_label"])
        if n in SUR and lab in ("correct","in_correct"):
            best = max(refs_txt[n], key=lambda v: difflib.SequenceMatcher(None, norm(str(w["Aya"])), norm(refs_txt[n][v])).ratio())
            ratio = difflib.SequenceMatcher(None, norm(str(w["Aya"])), norm(refs_txt[n][best])).ratio()
            if ratio < 0.85: skipped += 1; continue
            picked.append({"surah": n, "verse": best, "label": lab, "src": w["audio"][0]["src"], "ratio": ratio})
    off += 100; time.sleep(2)
print("picked", len(picked), "skipped_nomatch", skipped, flush=True)
moshaf = MoshafAttributes(rewaya="hafs", madd_monfasel_len=2, madd_mottasel_len=4, madd_mottasel_waqf=4, madd_aared_len=2)



import torch
m = Muaalem(device="cpu")
print("CHILDREN", [n for n,_ in m.model.named_children()], flush=True)
back = next(iter(m.model.children()))
cap = {}
back.register_forward_hook(lambda mod, inp, out: cap.__setitem__("h", (out[0] if isinstance(out,(tuple,list)) else getattr(out,"last_hidden_state",out)).detach().float()))
embs=[]; meta=[]
for i,p in enumerate(picked):
    try:
        wav = requests.get(p["src"], timeout=60).content
        wave,_ = load(io.BytesIO(wav), sr=16000, mono=True)
        feats = m.processor([wave], sampling_rate=16000, return_tensors="pt")
        feats = {k: v.to(m.device, dtype=m.dtype) for k, v in feats.items()}
        cap.clear(); m.model(**feats, return_dict=False)
        h = cap["h"][0]
        embs.append(np.concatenate([h.mean(0).numpy(), h.std(0).numpy()]).astype("float32"))
        meta.append({"surah":p["surah"],"verse":p["verse"],"label":p["label"],"T":int(h.shape[0])})
    except Exception as e:
        embs.append(None); meta.append({"surah":p["surah"],"verse":p["verse"],"label":p["label"],"error":repr(e)[:200]})
    if i%20==0: print(i, meta[-1].get("error"), flush=True)
ok=[k for k,e in enumerate(embs) if e is not None]
np.save("emb.npy", np.stack([embs[k] for k in ok])); json.dump([meta[k] for k in ok], open("emb_meta.json","w"))
json.dump(meta, open("emb_meta_all.json","w"))
print("DONE", len(ok), "of", len(embs), flush=True)
