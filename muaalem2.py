"""Phase 2: verse-balanced sample, stores per-phoneme probabilities, alignment ops and timing for offline analysis."""
import json, sys, io, time, difflib, requests
import numpy as np, torch
from librosa.core import load
from quran_transcript import Aya, quran_phonetizer, MoshafAttributes
from quran_muaalem import Muaalem
from common import pick
NPV = int(sys.argv[1]); LABEL = sys.argv[2]; OUT = sys.argv[3]
picked = pick(LABEL, NPV); print("picked", len(picked), {v: sum(r["verse_number"] == v for r in picked) for v in (1, 2, 3, 4)}, flush=True)
moshaf = MoshafAttributes(rewaya="hafs", madd_monfasel_len=2, madd_mottasel_len=4, madd_mottasel_waqf=4, madd_aared_len=2)
refs = {v: quran_phonetizer(Aya(112, v).get().uthmani, moshaf, remove_spaces=True) for v in (1, 2, 3, 4)}
m = Muaalem(device="cpu")
res = []
for i, row in enumerate(picked):
    try:
        wav = requests.get(row["audio"][0]["src"], timeout=60).content if False else __import__("requests").get(row["audio"][0]["src"], timeout=60).content
        wave, _ = load(io.BytesIO(wav), sr=16000, mono=True)
        ref = refs[row["verse_number"]]
        t0 = time.time(); out = m([wave], [ref], sampling_rate=16000)[0]; dt = time.time() - t0
        pred = out.phonemes.text; rp = ref.phonemes
        probs = [float(x) for x in out.phonemes.probs]
        sm = difflib.SequenceMatcher(None, pred, rp, autojunk=False)
        ops = [[t, i1, i2, j1, j2] for t, i1, i2, j1, j2 in sm.get_opcodes() if t != "equal"]
        res.append({"i": i, "label": LABEL, "verse": row["verse_number"], "pred": pred, "ref": rp, "probs": probs, "ops": ops, "secs": dt, "dur": len(wave) / 16000,
                    "err_type": row.get("error_type"), "err_loc": row.get("error_location")})
    except Exception as e:
        res.append({"i": i, "label": LABEL, "verse": row["verse_number"], "error": repr(e)[:200]})
    if i % 20 == 0: print(i, res[-1].get("secs"), res[-1].get("error"), flush=True)
json.dump(res, open(OUT, "w"), ensure_ascii=False)
print("DONE", LABEL, sum("probs" in r for r in res), "ok of", len(res))
