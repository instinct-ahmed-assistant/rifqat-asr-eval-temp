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

import torch, diff_match_patch as dmp
from dataclasses import asdict
from quran_muaalem.explain import segment_groups
m = Muaalem(device="cpu"); res = []
D = dmp.diff_match_patch()
for i, p in enumerate(picked):
    try:
        wav = requests.get(p["src"], timeout=60).content
        wave,_ = load(io.BytesIO(wav), sr=16000, mono=True)
        ref = refs[(p["surah"], p["verse"])]
        out = m([wave],[ref],sampling_rate=16000)[0]
        pred = out.phonemes.text; rp = ref.phonemes
        sm = difflib.SequenceMatcher(None, pred, rp, autojunk=False)
        d = sum(max(i2-i1, j2-j1) for t,i1,i2,j1,j2 in sm.get_opcodes() if t!="equal")
        r = {"surah":p["surah"],"verse":p["verse"],"label":p["label"],"d":d,"rl":len(rp),"dur":len(wave)/16000}
        # forced-alignment / GOP: CTC log-likelihood of the REFERENCE phonemes vs best path
        ids = m.multi_level_tokenizer.tokenize([ref.phonemes],[ref.sifat],to_dict=True,return_tensors="pt",padding="longest")["input_ids"]["phonemes"][0]
        ids = ids[ids != 0]
        feats = m.processor([wave], sampling_rate=16000, return_tensors="pt")
        feats = {k: v.to(m.device, dtype=m.dtype) for k, v in feats.items()}
        lg = m.model(**feats, return_dict=False)[0]["phonemes"].float()
        lp = torch.log_softmax(lg, dim=-1)[0]
        T = lp.shape[0]
        nll = torch.nn.functional.ctc_loss(lp.unsqueeze(1), ids.unsqueeze(0), torch.tensor([T]), torch.tensor([len(ids)]), blank=0, reduction="sum", zero_infinity=True).item()
        best = lp.max(-1).values.sum().item()
        r.update({"T":T,"nrefid":int(len(ids)),"nll_ref":nll,"best":best})
        # per-ref-token posterior via forced path: Viterbi-free proxy = mean over frames of max non-blank prob
        mx = lp.exp().max(-1).values
        r["mean_maxp"] = float(mx.mean())
        # sifat-level mismatches on aligned exact groups
        diffs = D.diff_main(rp, pred)
        groups = segment_groups(ref_groups=[s.phonemes for s in ref.sifat], groups=[s.phonemes_group for s in out.sifat], diffs=diffs)
        keys = [k for k in asdict(out.sifat[0]).keys() if k != "phonemes_group"]
        sg = []
        for g in groups:
            if g.get_tag() != "exact": continue
            so = out.sifat[g.out_idx]; se = ref.sifat[g.ref_idx]
            for k in keys:
                o = getattr(so, k); e = getattr(se, k, None)
                if o is None or e is None: continue
                sg.append([k, o.text, round(float(o.prob),4), str(e)])
        r["sifat"] = sg
        r["pred"]=pred; r["ref"]=rp
        res.append(r)
    except Exception as e:
        res.append({"surah":p["surah"],"verse":p["verse"],"label":p["label"],"error":repr(e)[:300]})
    if i%10==0: print(i, res[-1].get("d"), res[-1].get("error"), flush=True)
json.dump(res, open("pooled3.json","w"))
print("DONE ok", len([r for r in res if "d" in r]), "of", len(res), flush=True)
