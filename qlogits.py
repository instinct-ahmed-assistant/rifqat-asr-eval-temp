import sys, io, json, csv, re, time, difflib, collections
import numpy as np, requests, pyarrow.parquet as pq, soundfile as sf, torch, librosa
from transformers import AutoModelForCTC, AutoProcessor, Wav2Vec2Processor
MODEL = sys.argv[1]; TAG = sys.argv[2]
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

import pickle
out = {}; t0 = time.time()
for k, row in enumerate(tbl):
    try:
        a = row["audio"]; wav, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
        if wav.ndim > 1: wav = wav.mean(1)
        if sr != 16000: wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
        x = proc(wav, sampling_rate=16000, return_tensors="pt") if callable(proc) else proc_call(wav, 16000, "pt")
        with torch.no_grad(): lg = model(x.input_values).logits[0].log_softmax(-1)
        out[row["ID"]] = lg.numpy().astype(np.float16)
    except Exception as e:
        print("ERR", row["ID"], repr(e)[:150], flush=True)
    if k % 100 == 0: print(k, round(time.time() - t0), flush=True)
vocab_list = [vocab.get(i, "") for i in range(max(vocab) + 1)]
np.savez_compressed(f"qlogits-{TAG}.npz", vocab=np.array(vocab_list, dtype=object), pad=pad, ids=np.array(list(out.keys())), **{"L_" + k: v for k, v in out.items()})
print("DONE", len(out), "of", len(tbl), flush=True)
