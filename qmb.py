import sys, io, json, csv, re, time, difflib, collections
import numpy as np, requests, pyarrow.parquet as pq, soundfile as sf, torch, librosa
from transformers import AutoModelForCTC, AutoProcessor, Wav2Vec2Processor
MODEL = sys.argv[1]; TAG = sys.argv[2]
lab = {r["ID"]: r for r in csv.DictReader(open("labels_test.csv", encoding="utf8"))}
print("labels", len(lab), flush=True)
r = requests.get("https://huggingface.co/datasets/IqraEval/QuranMB.v2/resolve/main/data/test-00000-of-00001.parquet", timeout=600)
open("test.parquet", "wb").write(r.content); print("parquet bytes", len(r.content), flush=True)
tbl = pq.read_table("test.parquet").to_pylist(); print("rows", len(tbl), list(tbl[0].keys()), flush=True)
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2CTCTokenizer
class _P:
    pass
try:
    proc = AutoProcessor.from_pretrained(MODEL)
except Exception as e:
    print("no processor, building one:", repr(e)[:80], flush=True)
    _fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True, return_attention_mask=False)
    _tk = Wav2Vec2CTCTokenizer.from_pretrained(MODEL)
    proc = _P(); proc.tokenizer = _tk; proc.__call__ = None
    proc_call = lambda wav, sampling_rate, return_tensors: _fe(wav, sampling_rate=sampling_rate, return_tensors=return_tensors)
model = AutoModelForCTC.from_pretrained(MODEL).eval()
torch.set_num_threads(4)
vocab = {v: k for k, v in proc.tokenizer.get_vocab().items()}
pad = proc.tokenizer.pad_token_id
def decode(ids):
    out = []; prev = None
    for i in ids:
        if i != prev and i != pad:
            t = vocab.get(i, "")
            if t and not t.startswith("["): out.append(t)
        prev = i
    return out
def edits(ref, hyp):
    """positions in ref that are substituted/deleted, plus count of insertions, from a difflib alignment"""
    sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False); bad = set(); ins = 0
    for t, i1, i2, j1, j2 in sm.get_opcodes():
        if t in ("replace", "delete"): bad.update(range(i1, i2))
        if t == "insert" or (t == "replace" and j2 - j1 > i2 - i1): ins += 1
    return bad, ins
res = []; t0 = time.time()
for k, row in enumerate(tbl):
    id_ = row["ID"]
    if id_ not in lab: continue
    try:
        ref = lab[id_]["Reference_phn"].split(); ann = lab[id_]["Annotation_phn"].split()
        a = row["audio"]; wav, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
        if wav.ndim > 1: wav = wav.mean(1)
        if sr != 16000: wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
        x = proc(wav, sampling_rate=16000, return_tensors="pt") if callable(proc) else proc_call(wav, 16000, "pt")
        with torch.no_grad(): lg = model(x.input_values).logits[0]
        pred = decode(lg.argmax(-1).tolist())
        bt, it = edits(ref, ann); bp, ip = edits(ref, pred)
        res.append({"id": id_, "n_ref": len(ref), "true_bad": sorted(bt), "true_ins": it, "pred_bad": sorted(bp), "pred_ins": ip, "pred": " ".join(pred), "dur": len(wav) / 16000})
    except Exception as e:
        res.append({"id": id_, "error": repr(e)[:200]})
    if k % 50 == 0: print(k, round(time.time() - t0), res[-1].get("error"), flush=True)
json.dump(res, open(f"qmb-{TAG}.json", "w"), ensure_ascii=False)
ok = [o for o in res if "error" not in o]
print("DONE", len(ok), "of", len(res), flush=True)
tp = sum(len(set(o["true_bad"]) & set(o["pred_bad"])) for o in ok); fp = sum(len(set(o["pred_bad"]) - set(o["true_bad"])) for o in ok); fn = sum(len(set(o["true_bad"]) - set(o["pred_bad"])) for o in ok)
P = tp / max(1, tp + fp); R = tp / max(1, tp + fn); print("PHONEME_DETECT tp", tp, "fp", fp, "fn", fn, "P", P, "R", R, "F1", 2 * P * R / max(1e-9, P + R), flush=True)
def auc(pos, neg):
    from itertools import product
    s = 0
    for p, n in product(pos, neg): s += 1 if p > n else .5 if p == n else 0
    return s / (len(pos) * len(neg)) if pos and neg else None
lab_has = [len(o["true_bad"]) + o["true_ins"] > 0 for o in ok]
sc = [(len(o["pred_bad"]) + o["pred_ins"]) / o["n_ref"] for o in ok]
print("CLIP_AUC has_error pos", sum(lab_has), "neg", len(ok) - sum(lab_has), auc([s for s, l in zip(sc, lab_has) if l], [s for s, l in zip(sc, lab_has) if not l]), flush=True)
from scipy.stats import spearmanr
print("SPEARMAN edits(ref,ann) vs edits(ref,pred)", spearmanr([len(o["true_bad"]) + o["true_ins"] for o in ok], [len(o["pred_bad"]) + o["pred_ins"] for o in ok]), flush=True)
print("pred==ref clips", sum(o["pred"].split() == lab[o["id"]]["Reference_phn"].split() for o in ok), "exact match to annotation", sum(o["pred"].split() == lab[o["id"]]["Annotation_phn"].split() for o in ok), flush=True)
