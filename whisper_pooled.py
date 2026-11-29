import requests, time, io, json, re, difflib, sys
import numpy as np
from librosa.core import load
from quran_transcript import Aya, quran_phonetizer, MoshafAttributes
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

import torch
from transformers import pipeline
MODEL=sys.argv[1]; OUT=sys.argv[2]
asr = pipeline("automatic-speech-recognition", model=MODEL, device=-1, torch_dtype=torch.float32)
res=[]
for i,p in enumerate(picked):
    try:
        wav = requests.get(p["src"], timeout=60).content
        wave,_ = load(io.BytesIO(wav), sr=16000, mono=True)
        t0=time.time(); txt = asr({"raw": wave, "sampling_rate": 16000})["text"]; dt=time.time()-t0
        ref=norm(refs_txt[p["surah"]][p["verse"]]); hyp=norm(txt)
        cd=sum(max(i2-i1,j2-j1) for t,i1,i2,j1,j2 in difflib.SequenceMatcher(None,hyp,ref,autojunk=False).get_opcodes() if t!="equal")
        hw=re.sub(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]","",txt).split(); rw=re.sub(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]","",refs_txt[p["surah"]][p["verse"]]).split()
        wd=sum(max(i2-i1,j2-j1) for t,i1,i2,j1,j2 in difflib.SequenceMatcher(None,hw,rw,autojunk=False).get_opcodes() if t!="equal")
        res.append({"surah":p["surah"],"verse":p["verse"],"label":p["label"],"cd":cd,"wd":wd,"rl":len(ref),"hyp":txt,"secs":dt})
    except Exception as e:
        res.append({"surah":p["surah"],"verse":p["verse"],"label":p["label"],"error":repr(e)[:200]})
    if i%20==0: print(i,res[-1].get("cd"),res[-1].get("error"),flush=True)
json.dump(res,open(OUT,"w"),ensure_ascii=False)
print("DONE",MODEL,len([r for r in res if "cd" in r]),"of",len(res))
