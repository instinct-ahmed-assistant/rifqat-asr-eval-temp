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
refs = {(n,v): quran_phonetizer(t, moshaf, remove_spaces=True) for n,d in refs_txt.items() for v,t in d.items()}
m = Muaalem(device="cpu"); res = []
for i, p in enumerate(picked):
    try:
        wav = requests.get(p["src"], timeout=60).content
        wave,_ = load(io.BytesIO(wav), sr=16000, mono=True)
        ref = refs[(p["surah"], p["verse"])]
        out = m([wave],[ref],sampling_rate=16000)[0]
        pred = out.phonemes.text; rp = ref.phonemes
        sm = difflib.SequenceMatcher(None, pred, rp, autojunk=False)
        d = sum(max(i2-i1, j2-j1) for t,i1,i2,j1,j2 in sm.get_opcodes() if t!="equal")
        res.append({"surah":p["surah"],"verse":p["verse"],"label":p["label"],"d":d,"rl":len(rp),"dur":len(wave)/16000})
    except Exception as e:
        res.append({"surah":p["surah"],"verse":p["verse"],"label":p["label"],"error":repr(e)[:150]})
    if i%10==0: print(i, res[-1].get("d"), res[-1].get("error"), flush=True)
json.dump(res, open("pooled.json","w"))
ok = [r for r in res if "d" in r]
print("DONE ok", len(ok), "of", len(res), "errors", len(res)-len(ok))
def auc(pos, neg):
    pos=np.array(pos,float); neg=np.array(neg,float)
    return float(((pos[:,None]>neg[None,:]).sum()+0.5*(pos[:,None]==neg[None,:]).sum())/(len(pos)*len(neg)))
def rep(name, rows, key):
    pos=[key(r) for r in rows if r["label"]=="in_correct"]; neg=[key(r) for r in rows if r["label"]=="correct"]
    if len(pos)<3 or len(neg)<3: print("AUC",name,"n/a",len(pos),len(neg)); return
    a=auc(pos,neg); rng=np.random.default_rng(0); bs=[]
    for _ in range(2000):
        bs.append(auc(rng.choice(pos,len(pos)),rng.choice(neg,len(neg))))
    print(f"AUC {name} score-dist: {a:.3f} 95%CI [{np.percentile(bs,2.5):.3f},{np.percentile(bs,97.5):.3f}] n_incorrect={len(pos)} n_correct={len(neg)}")
for nm in [None]+list(SUR):
    rows = ok if nm is None else [r for r in ok if r["surah"]==nm]
    rep(nm or "POOLED", rows, lambda r: r["d"]); 
    if nm is None: rep("POOLED norm", rows, lambda r: r["d"]/r["rl"])
nc=sum(r["label"]=="correct" for r in ok); ni=sum(r["label"]=="in_correct" for r in ok)
for T in (1,2,3,4,6,8,10):
    fc=sum(r["d"]>=T for r in ok if r["label"]=="correct"); fi=sum(r["d"]>=T for r in ok if r["label"]=="in_correct")
    print(f"OP dist>={T}: flags {fc}/{nc} correct clips ({fc/nc:.2f}); catches {fi}/{ni} in_correct ({fi/ni:.2f})")
