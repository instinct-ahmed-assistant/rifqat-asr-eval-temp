#!/usr/bin/env python3
"""Export the phoneme model the corrector was measured with to ONNX for Android, and
measure ONNX-vs-torch parity on the clips the evaluation used.

Derived from the corrector's script (kept verbatim as export-phoneme-onnx.original.py).
Corrections, each a fix rather than a change of intent:
 1. The model repo has no preprocessor_config.json, so Wav2Vec2Processor.from_pretrained
    raises; qlogits.py - the job that produced the evaluation logits - carries the same
    fallback. Use it, and record which path was taken.
 2. qlogits.py resampled non-16 kHz clips with librosa; this script dropped them. Resample
    and record the original rate.
 3. torch.onnx.export(..., dynamo=False): use the TorchScript exporter explicitly.
 4. Parity is measured over three sets, reported separately: the 110 clean clips
    (Annotation_phn == Reference_phn, edit distance 0; the id list is clean-ids.txt,
    generated from qmb-ayman.json where true_bad is empty and true_ins is 0), the first
    10 rows of the parquet for comparability with earlier numbers, and every per-clip row.
Nothing is claimed about generalisation here: this corpus is not source-disjoint, so the
only thing parity establishes is that ONNX reproduces torch on the same clips.
"""
import json
import os
import sys
import tempfile

import numpy as np
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2FeatureExtractor, Wav2Vec2CTCTokenizer

MODEL = os.environ.get('PHONEME_MODEL', 'AymanMansour/wav2vec2-arabic-Iqra-l40s-eadi-phoneme')
OUT_DIR = os.environ.get('OUT_DIR', '.')
FIRST_N = int(os.environ.get('PARITY_FIRST_N', '10'))
CLEAN_IDS = os.environ.get('CLEAN_IDS', 'clean-ids.txt')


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


def summarise(rows):
    ok = [x for x in rows if 'argmax_agreement_fp32' in x]
    if not ok:
        return {'clips': 0, 'errors': len(rows)}
    out = {'clips': len(ok), 'errors': len(rows) - len(ok),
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


def main():
    proc, real_processor = load_processor()
    model = Wav2Vec2ForCTC.from_pretrained(MODEL).eval()
    torch.set_num_threads(4)
    vocab = proc.tokenizer.get_vocab()
    blank = model.config.pad_token_id
    report = dict(model=MODEL, vocab_size=len(vocab), blank_id=blank,
                  processor_from_pretrained=real_processor, torch=torch.__version__,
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

        sess32 = ort.InferenceSession(fp32, providers=['CPUExecutionProvider'])
        sess8 = ort.InferenceSession(int8, providers=['CPUExecutionProvider']) if int8 else None

        def measure(df, label):
            rows = []
            for i, (_, r) in enumerate(df.iterrows()):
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
                try:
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
                except Exception as e:  # noqa: BLE001
                    rows.append(dict(id=str(r['ID']), error=repr(e)[:200]))
                if i % 20 == 0:
                    print(label, i, 'of', len(df), flush=True)
            return rows

        df_all = pd.read_parquet(pq, columns=['ID', 'audio'])
        idcol = df_all['ID'].astype(str)
        clean = [x.strip() for x in open(CLEAN_IDS, encoding='utf-8') if x.strip()]
        present = set(idcol)
        missing = [c for c in clean if c not in present]
        report['clean_ids_file'] = CLEAN_IDS
        report['clean_ids_count'] = len(clean)
        report['clean_ids_found_in_parquet'] = len(clean) - len(missing)
        report['clean_ids_missing'] = missing[:20]
        report['parquet_rows'] = int(len(df_all))
        print('clean ids', len(clean), 'found', len(clean) - len(missing), 'parquet rows', len(df_all), flush=True)

        rows_clean = measure(df_all[idcol.isin(set(clean))], 'clean')
        rows_first = measure(df_all.head(FIRST_N), 'first')
        parity['clean'] = rows_clean
        parity['first_n'] = rows_first
        parity['summary_clean'] = summarise(rows_clean)
        parity['summary_first_n'] = summarise(rows_first)
    report['parity'] = parity

    with open(os.path.join(OUT_DIR, 'export-report.json'), 'w') as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k not in ('vocab',)}, indent=1)[:4000])


if __name__ == '__main__':
    sys.exit(main())
