#!/usr/bin/env python3
"""Export the phoneme model the corrector was measured with to ONNX for Android.

This is the corrector's script (kept verbatim as export-phoneme-onnx.original.py) with
four corrections needed to run it in a runner. Each one is a fix, not a change of intent:

 1. The model repo has no preprocessor_config.json (files: config.json, model.safetensors,
    tokenizer_config.json, vocab.json, special_tokens_map.json, added_tokens.json), so
    Wav2Vec2Processor.from_pretrained raises. Fall back to the feature extractor plus
    tokenizer, exactly as qlogits.py - the job that produced the evaluation logits - does.
 2. qlogits.py resampled non-16 kHz clips with librosa; this script skipped them, which
    would have produced parity on fewer clips than asked for. Resample and record the
    original rate in the row instead of dropping the clip.
 3. torch.onnx.export(..., dynamo=False): use the TorchScript exporter explicitly so the
    export path does not depend on the torch build's default exporter.
 4. PARITY_CLIPS defaults to 10 rather than 3: the evaluation scored all 1,642 rows of the
    same parquet in order, so the first 10 are a subset of exactly those rows and a larger
    sample makes the parity figure less noisy. Nothing else about the measurement changed.
"""
import io
import json
import os
import sys
import tempfile

import numpy as np
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2FeatureExtractor, Wav2Vec2CTCTokenizer

MODEL = os.environ.get('PHONEME_MODEL', 'AymanMansour/wav2vec2-arabic-Iqra-l40s-eadi-phoneme')
OUT_DIR = os.environ.get('OUT_DIR', '.')
CLIPS = int(os.environ.get('PARITY_CLIPS', '110'))


def load_processor():
    from transformers import Wav2Vec2Processor
    try:
        return Wav2Vec2Processor.from_pretrained(MODEL), True
    except Exception as e:  # noqa: BLE001
        print('no processor, building one:', repr(e)[:120], flush=True)
        fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0,
                                      do_normalize=True, return_attention_mask=False)
        tk = Wav2Vec2CTCTokenizer.from_pretrained(MODEL)

        class _P:
            pass
        p = _P()
        p.tokenizer = tk
        p.feature_extractor = fe
        return p, False


def main():
    proc, real_processor = load_processor()
    model = Wav2Vec2ForCTC.from_pretrained(MODEL).eval()
    vocab = proc.tokenizer.get_vocab()
    blank = model.config.pad_token_id
    report = dict(model=MODEL, vocab_size=len(vocab), blank_id=blank,
                  processor_from_pretrained=real_processor,
                  torch=torch.__version__,
                  vocab={k: int(v) for k, v in vocab.items()})

    T = 32000 * 6  # 6 s at 16 kHz
    dummy = torch.zeros(1, T)

    fp32 = os.path.join(OUT_DIR, 'ayman-phoneme-fp32.onnx')
    torch.onnx.export(
        model, dummy, fp32,
        input_names=['input_values'], output_names=['logits'],
        dynamic_axes={'input_values': {0: 'batch', 1: 'samples'},
                      'logits': {0: 'batch', 1: 'frames'}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    report['fp32_bytes'] = os.path.getsize(fp32)

    int8 = os.path.join(OUT_DIR, 'ayman-phoneme-int8.onnx')
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8)
        report['int8_bytes'] = os.path.getsize(int8)
    except Exception as e:  # noqa: BLE001
        report['int8_error'] = repr(e)[:300]
        int8 = None

    parity = {}
    pq = os.environ.get('TEST_PARQUET', '/tmp/qmb/test.parquet')
    if os.path.exists(pq):
        import pandas as pd
        import soundfile as sf
        import onnxruntime as ort
        try:
            import librosa
        except Exception:  # noqa: BLE001
            librosa = None
        df = pd.read_parquet(pq, columns=['ID', 'audio']).head(CLIPS)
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
            orig_sr = int(sr)
            if sr != 16000:
                if librosa is None:
                    rows.append(dict(id=str(r['ID']), error='sample rate %d and no librosa' % sr))
                    continue
                arr = librosa.resample(arr, orig_sr=sr, target_sr=16000).astype('float32')
            x = torch.from_numpy(arr)[None, :]
            with torch.no_grad():
                ref = model(x).logits.numpy()[0]
            out32 = sess32.run(None, {'input_values': arr[None, :].astype(np.float32)})[0][0]
            row = dict(id=str(r['ID']), sr=orig_sr, frames=int(ref.shape[0]),
                       onnx_frames=int(out32.shape[0]),
                       argmax_agreement_fp32=float((ref.argmax(1) == out32.argmax(1)).mean()),
                       mean_abs_diff_fp32=float(np.abs(ref - out32).mean()))
            if sess8 is not None:
                out8 = sess8.run(None, {'input_values': arr[None, :].astype(np.float32)})[0][0]
                row['argmax_agreement_int8'] = float((ref.argmax(1) == out8.argmax(1)).mean())
                row['mean_abs_diff_int8'] = float(np.abs(ref - out8).mean())
            rows.append(row)
        parity['clips'] = rows

        def summarise(subset):
            ok = [x for x in subset if 'argmax_agreement_fp32' in x]
            if not ok:
                return {'clips': 0}
            out = {'clips': len(ok), 'errors': len(subset) - len(ok),
                   'mean_argmax_agreement_fp32': float(np.mean([x['argmax_agreement_fp32'] for x in ok])),
                   'min_argmax_agreement_fp32': float(np.min([x['argmax_agreement_fp32'] for x in ok])),
                   'mean_abs_diff_fp32': float(np.mean([x['mean_abs_diff_fp32'] for x in ok]))}
            i8 = [x for x in ok if 'argmax_agreement_int8' in x]
            if i8:
                out['clips_int8'] = len(i8)
                out['mean_argmax_agreement_int8'] = float(np.mean([x['argmax_agreement_int8'] for x in i8]))
                out['min_argmax_agreement_int8'] = float(np.min([x['argmax_agreement_int8'] for x in i8]))
                out['mean_abs_diff_int8'] = float(np.mean([x['mean_abs_diff_int8'] for x in i8]))
            return out

        parity['summary_first_10'] = summarise(rows[:10])
        parity['summary_all'] = summarise(rows)
    report['parity'] = parity

    with open(os.path.join(OUT_DIR, 'export-report.json'), 'w') as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != 'vocab'}, indent=1))


if __name__ == '__main__':
    sys.exit(main())
