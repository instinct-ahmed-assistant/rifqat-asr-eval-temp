#!/usr/bin/env python3
"""Second parity instrument: compare the exported ONNX against the logits the evaluation
actually used, stored in qlogits-ayman.npz (log_softmax, float16) for all 1,642 rows.
The first instrument re-runs torch here; this one does not depend on torch at all, so it
is the check that the phone-bound graph reproduces the numbers rather than a re-run.
Argmax is invariant under log_softmax, so raw ONNX logits are compared to the stored
log_softmax by argmax only. Frame counts are recorded per clip.

Reported over the same two sets as the first instrument: the 110 clean clips named in
clean-ids.txt and the first 10 rows of the parquet."""
import io
import json
import os

import numpy as np
import onnxruntime as ort
import pandas as pd
import soundfile as sf

pq = os.environ.get('TEST_PARQUET', '/tmp/qmb/test.parquet')
FIRST_N = int(os.environ.get('PARITY_FIRST_N', '10'))
CLEAN_IDS = os.environ.get('CLEAN_IDS', 'clean-ids.txt')
try:
    import librosa
except Exception:  # noqa: BLE001
    librosa = None

npz = np.load('qlogits-ayman.npz', allow_pickle=True)
sess32 = ort.InferenceSession('out/ayman-phoneme-fp32.onnx', providers=['CPUExecutionProvider'])
sess8 = ort.InferenceSession('out/ayman-phoneme-int8.onnx', providers=['CPUExecutionProvider'])
df_all = pd.read_parquet(pq, columns=['ID', 'audio'])
idcol = df_all['ID'].astype(str)
clean = [x.strip() for x in open(CLEAN_IDS, encoding='utf-8') if x.strip()]


def measure(df):
    rows = []
    for _, r in df.iterrows():
        k = str(r['ID'])
        key = 'L_' + k
        if key not in npz.files:
            rows.append(dict(id=k, error='id not among the scored rows'))
            continue
        ref = npz[key].astype('float32')
        a = r['audio']
        data = a['bytes'] if isinstance(a, dict) else a
        wav, sr = sf.read(io.BytesIO(data), dtype='float32')
        if wav.ndim > 1:
            wav = wav.mean(1)
        if sr != 16000 and librosa is not None:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=16000).astype('float32')
        x = wav[None, :].astype(np.float32)
        o32 = sess32.run(None, {'input_values': x})[0][0]
        o8 = sess8.run(None, {'input_values': x})[0][0]
        n = min(ref.shape[0], o32.shape[0], o8.shape[0])
        rows.append(dict(id=k, npz_frames=int(ref.shape[0]), onnx_frames=int(o32.shape[0]),
                         compared_frames=int(n),
                         argmax_agree_vs_npz_fp32=float((ref[:n].argmax(1) == o32[:n].argmax(1)).mean()),
                         argmax_agree_vs_npz_int8=float((ref[:n].argmax(1) == o8[:n].argmax(1)).mean())))
    return rows


def summarise(rows):
    ok = [x for x in rows if 'argmax_agree_vs_npz_fp32' in x]
    if not ok:
        return {'clips': 0, 'errors': len(rows)}
    return {'clips': len(ok), 'errors': len(rows) - len(ok),
            'mean_argmax_agree_vs_npz_fp32': float(np.mean([x['argmax_agree_vs_npz_fp32'] for x in ok])),
            'min_argmax_agree_vs_npz_fp32': float(np.min([x['argmax_agree_vs_npz_fp32'] for x in ok])),
            'mean_argmax_agree_vs_npz_int8': float(np.mean([x['argmax_agree_vs_npz_int8'] for x in ok])),
            'min_argmax_agree_vs_npz_int8': float(np.min([x['argmax_agree_vs_npz_int8'] for x in ok])),
            'frame_mismatch_clips': sum(1 for x in ok if x['npz_frames'] != x['onnx_frames'])}


rows_clean = measure(df_all[idcol.isin(set(clean))])
rows_first = measure(df_all.head(FIRST_N))
out = {'clean_ids_count': len(clean), 'parquet_rows': int(len(df_all)),
       'clean': rows_clean, 'first_n': rows_first,
       'summary_clean': summarise(rows_clean), 'summary_first_n': summarise(rows_first)}
json.dump(out, open('out/parity-vs-npz.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ('clean', 'first_n')}, indent=1))
