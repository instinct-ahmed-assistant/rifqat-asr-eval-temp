#!/usr/bin/env python3
"""Evaluate obadx/muaalem-model-v3_2 (MIT, multi-level CTC) on MuazAhmad7/Surah_Ikhlas-Labeled_Dataset (CC BY 4.0).
Per clip: predicted phonemes vs reference phonemes of the verse (quran_transcript). Reports flag rate on 'correct' clips and recall on 'error' clips
for several thresholds. Labels are the dataset's own recording-level labels (not our expert review). Surah Al-Ikhlas only."""
import json, sys, io, time, re, requests, difflib
from dataclasses import asdict
import numpy as np, torch
from librosa.core import load
from quran_transcript import Aya, quran_phonetizer, MoshafAttributes
from quran_muaalem import Muaalem

N = int(sys.argv[1]); LABEL = sys.argv[2]; OUT = sys.argv[3]
picked = []; offset = 0
while len(picked) < N and offset < 1506:
    d = requests.get(f"https://datasets-server.huggingface.co/rows?dataset=MuazAhmad7%2FSurah_Ikhlas-Labeled_Dataset&config=default&split=train&offset={offset}&length=100", timeout=60).json()
    for r in d["rows"]:
        row = r["row"]
        if row["label_name"] == LABEL and len(picked) < N: picked.append(row)
    offset += 100
print("picked", len(picked), flush=True)
moshaf = MoshafAttributes(rewaya="hafs", madd_monfasel_len=2, madd_mottasel_len=4, madd_mottasel_waqf=4, madd_aared_len=2)
refs = {v: quran_phonetizer(Aya(112, v).get().uthmani, moshaf, remove_spaces=True) for v in (1, 2, 3, 4)}
dev = "cpu"; m = Muaalem(device=dev)
import dataclasses
def todict(x):
    if dataclasses.is_dataclass(x) and not isinstance(x, type): return asdict(x)
    if hasattr(x, "model_dump"): return x.model_dump()
    return dict(vars(x))
def lev(a, b):
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return sum(max(i2 - i1, j2 - j1) for t, i1, i2, j1, j2 in sm.get_opcodes() if t != "equal")
res = []; t0 = time.time()
for i, row in enumerate(picked):
    try:
        url = row["audio"][0]["src"]; wav = requests.get(url, timeout=60).content
        wave, _ = load(io.BytesIO(wav), sr=16000, mono=True)
        ref = refs[row["verse_number"]]
        out = m([wave], [ref], sampling_rate=16000)[0]
        pred = out.phonemes.text; rp = ref.phonemes
        d = lev(pred, rp)
        sf = None
        try:
          if len(out.sifat) == len(ref.sifat):
            sf = 0
            for a, b in zip(out.sifat, ref.sifat):
                da, db = todict(a), todict(b)
                for k in db:
                    va = da.get(k); vb = db[k]
                    va = va.get("text") if isinstance(va, dict) else va
                    vb = vb.get("text") if isinstance(vb, dict) else vb
                    if va is not None and vb is not None and va != vb and k != "phonemes_group": sf += 1
        except Exception as e2:
            sf = None; print('sifat-skip', repr(e2)[:120], flush=True)
        res.append({"i": i, "label": LABEL, "verse": row["verse_number"], "pred": pred, "ref": rp, "ph_dist": d, "ref_len": len(rp), "sifat_diff": sf,
                    "err_type": row.get("error_type"), "err_loc": row.get("error_location"), "err_expl": row.get("error_explanation")})
    except Exception as e:
        res.append({"i": i, "label": LABEL, "error": repr(e)[:200]})
    if i % 10 == 0: print(i, f"{time.time()-t0:.0f}s", res[-1].get("ph_dist"), res[-1].get("sifat_diff"), res[-1].get("error"), flush=True)
json.dump(res, open(OUT, "w"), ensure_ascii=False)
ok = [r for r in res if "ph_dist" in r]
print("DONE", LABEL, "n_ok", len(ok), "n_err", len(res) - len(ok))
for T in (1, 2, 3, 5):
    print(f"RESULT {LABEL} phoneme-dist>={T}: {sum(r['ph_dist']>=T for r in ok)}/{len(ok)}")
sf = [r for r in ok if r["sifat_diff"] is not None]
for T in (1, 2, 4):
    print(f"RESULT {LABEL} sifat-diff>={T} (aligned only, n={len(sf)}): {sum(r['sifat_diff']>=T for r in sf)}")
