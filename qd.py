import requests, time, io, json, re, difflib, collections
import numpy as np
from librosa.core import load
from quran_transcript import Aya, quran_phonetizer, MoshafAttributes
from quran_muaalem import Muaalem
def norm(s):
    s = re.sub(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u08D3-\u08FF]", "", s)
    s = re.sub("[إأآٱا]", "ا", s); s = s.replace("ى","ي").replace("ة","ه")
    return re.sub(r"[^\u0621-\u064A]", "", s)
words = Aya(5,109).get().uthmani.split()
i0 = next(i for i,w in enumerate(words) if norm(w)=="قالوا")
phrase = " ".join(words[i0:])
print("PHRASE", norm(phrase), flush=True)
moshaf = MoshafAttributes(rewaya="hafs", madd_monfasel_len=2, madd_mottasel_len=4, madd_mottasel_waqf=4, madd_aared_len=2)
ref = quran_phonetizer(phrase, moshaf, remove_spaces=True)
rp = ref.phonemes
rows=[]; off=0
while off < 159:
    for a in range(12):
        r = requests.get(f"https://datasets-server.huggingface.co/rows?dataset=obadx%2Fqdat_bench&config=default&split=train&offset={off}&length=100", timeout=60)
        if r.status_code == 200: break
        print("retry", off, r.status_code, flush=True); time.sleep(20)
    else: raise SystemExit("fetch fail")
    rows += [x["row"] for x in r.json()["rows"]]; off += 100; time.sleep(2)
print("rows", len(rows), flush=True)
tr = [re.sub(r"\s","",x["phonetic_transcript"]) for x in rows]
cnt = collections.Counter(tr)
print("CANON_EQUALS", sum(t==rp for t in tr), "of", len(tr), "distinct_transcripts", len(cnt), "modal_count", cnt.most_common(1)[0][1], flush=True)
modal = cnt.most_common(1)[0][0]
print("MODAL_EQ_CANON", modal==rp, flush=True)
m = Muaalem(device="cpu"); out=[]
def dist(a,b):
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return sum(max(i2-i1, j2-j1) for t,i1,i2,j1,j2 in sm.get_opcodes() if t!="equal")
for k,x in enumerate(rows):
    try:
        wav = requests.get(x["audio"][0]["src"], timeout=60).content
        wave,_ = load(io.BytesIO(wav), sr=16000, mono=True)
        pred = m([wave],[ref],sampling_rate=16000)[0].phonemes.text
        out.append({"id":x["id"],"d_ref":dist(pred,rp),"rl":len(rp),"d_ann":dist(pred,tr[k]),"al":len(tr[k]),"ann_vs_canon":dist(tr[k],rp),"is_canon":tr[k]==rp,"is_modal":tr[k]==modal,"gender":x["gender"],"age":x["age"]})
    except Exception as e:
        out.append({"id":x["id"],"error":repr(e)[:200]})
    if k%20==0: print(k, out[-1].get("error"), flush=True)
json.dump(out, open("qd.json","w"))
ok=[o for o in out if "error" in o==False or "error" not in o]
def auc(pos,neg):
    s=0
    for p in pos:
        for n in neg: s+= 1 if p>n else 0.5 if p==n else 0
    return s/(len(pos)*len(neg)) if pos and neg else None
for name,lab in [("differs_from_canonical",lambda o: not o["is_canon"]),("differs_from_modal",lambda o: not o["is_modal"])]:
    pos=[o["d_ref"]/o["rl"] for o in ok if lab(o)]; neg=[o["d_ref"]/o["rl"] for o in ok if not lab(o)]
    print("AUC", name, "pos",len(pos),"neg",len(neg), auc(pos,neg), flush=True)
print("mean d_ann/al", np.mean([o["d_ann"]/o["al"] for o in ok]), "mean d_ref/rl", np.mean([o["d_ref"]/o["rl"] for o in ok]))
print("DONE", len(ok), "of", len(out))
