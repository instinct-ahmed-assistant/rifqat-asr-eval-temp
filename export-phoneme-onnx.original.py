#!/usr/bin/env python3
"""Export the phoneme model the corrector was measured with to ONNX for Android.

UNTESTED HERE: this file was written without torch in the authoring environment, so
it must be run once in a runner and corrected there. It is the gate between the
measured detector and the app: the app cannot score a recitation until the model runs
on the phone.

Run on a CPU runner (public repo, free minutes), then commit or attach:
  ayman-phoneme-fp32.onnx   (about 1.2 GB)
  ayman-phoneme-int8.onnx   (about 300 MB, dynamic int8 quantisation)
  export-report.json        (sizes, parity numbers, vocab, blank id)

Parity is the point. The measured numbers only transfer to the phone if the ONNX
logits match the torch logits the evaluation used. Report, on the same clips:
  - share of frames where argmax agrees between torch and onnx fp32
  - mean absolute difference of the logits
  - the same for int8
If int8 parity is poor, the app should download fp32 and take the memory cost.

The model has no model card and declares no licence on Hugging Face. Downloading it
on the device at first use avoids redistributing it in an APK, but the licence is
still unknown and that is a decision for the user, not for this script.

Licence of the evaluation data is separate: IqraEval QuranMB.v2 is CC-BY-NC-4.0 and
is never training data. Nothing here trains anything.
"""
import json
import os
import sys

import numpy as np
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

MODEL = os.environ.get('PHONEME_MODEL', 'AymanMansour/wav2vec2-arabic-Iqra-l40s-eadi-phoneme')
OUT_DIR = os.environ.get('OUT_DIR', '.')
CLIPS = int(os.environ.get('PARITY_CLIPS', '3'))


def main():
    proc = Wav2Vec2Processor.from_pretrained(MODEL)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL).eval()
    vocab = proc.tokenizer.get_vocab()
    blank = model.config.pad_token_id
    report = dict(model=MODEL, vocab_size=len(vocab), blank_id=blank,
                  vocab={k: int(v) for k, v in vocab.items()})

    # fixed-length probe for the export (dynamic axes make it length-agnostic)
    T = 32000 * 6  # 6 s at 16 kHz
    dummy = torch.zeros(1, T)

    fp32 = os.path.join(OUT_DIR, 'ayman-phoneme-fp32.onnx')
    torch.onnx.export(
        model, dummy, fp32,
        input_names=['input_values'], output_names=['logits'],
        dynamic_axes={'input_values': {0: 'batch', 1: 'samples'},
                      'logits': {0: 'batch', 1: 'frames'}},
        opset_version=17, do_constant_folding=True,
    )
    report['fp32_bytes'] = os.path.getsize(fp32)

    # dynamic int8 quantisation: weights only, activations quantised at run time
    int8 = os.path.join(OUT_DIR, 'ayman-phoneme-int8.onnx')
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8)
        report['int8_bytes'] = os.path.getsize(int8)
    except Exception as e:  # noqa: BLE001
        report['int8_error'] = repr(e)[:300]
        int8 = None

    # parity on real clips from the evaluation parquet, if it is present
    parity = {}
    pq = os.environ.get('TEST_PARQUET', '/tmp/qmb/test.parquet')
    if os.path.exists(pq):
        import pandas as pd
        import soundfile as sf
        import tempfile
        df = pd.read_parquet(pq, columns=['ID', 'audio']).head(CLIPS)
        import onnxruntime as ort
        sess32 = ort.InferenceSession(fp32, providers=['CPUExecutionProvider'])
        sess8 = ort.InferenceSession(int8, providers=['CPUExecutionProvider']) if int8 else None
        rows = []
        for _, r in df.iterrows():
            a = r['audio']
            data = a['bytes'] if isinstance(a, dict) else a
            with tempfile.NamedTemporaryFile(suffix='.flac', delete=False) as f:
                f.write(data)
                path = f.name
            arr, sr = sf.read(path, dtype='float32')
            os.unlink(path)
            if arr.ndim > 1:
                arr = arr.mean(1)
            if sr != 16000:
                rows.append(dict(id=str(r['ID']), error='sample rate %d' % sr))
                continue
            x = torch.from_numpy(arr)[None, :]
            with torch.no_grad():
                ref = model(x).logits.numpy()[0]
            out32 = sess32.run(None, {'input_values': arr[None, :].astype(np.float32)})[0][0]
            row = dict(id=str(r['ID']), frames=int(ref.shape[0]),
                       argmax_agreement_fp32=float((ref.argmax(1) == out32.argmax(1)).mean()),
                       mean_abs_diff_fp32=float(np.abs(ref - out32).mean()))
            if sess8 is not None:
                out8 = sess8.run(None, {'input_values': arr[None, :].astype(np.float32)})[0][0]
                row['argmax_agreement_int8'] = float((ref.argmax(1) == out8.argmax(1)).mean())
                row['mean_abs_diff_int8'] = float(np.abs(ref - out8).mean())
            rows.append(row)
        parity['clips'] = rows
    report['parity'] = parity

    with open(os.path.join(OUT_DIR, 'export-report.json'), 'w') as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != 'vocab'}, indent=1))


if __name__ == '__main__':
    sys.exit(main())
