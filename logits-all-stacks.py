"""Per-clip phoneme log-softmax for three stacks, one npz per stack.

Files are shaped like qlogits-ayman.npz: L_<clip id> -> float16 [frames, 73]
log-softmax, plus vocab (index order) and pad inside the file.

Input is normalised per clip exactly as qlogits.py does it: through
Wav2Vec2FeatureExtractor with do_normalize=True. Feeding the graph raw
samples is what produced the withdrawn 0.8723/0.8588 figures; do not repeat it.
"""
import argparse
import io
import os
import time

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from transformers import (Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor,
                          Wav2Vec2ForCTC)

MODEL = 'AymanMansour/wav2vec2-arabic-Iqra-l40s-eadi-phoneme'
PQ = os.environ.get('TEST_PARQUET', '/tmp/qmb/test.parquet')
OUT = os.environ.get('OUT_DIR', 'out')
CLEAN_IDS = os.environ.get('CLEAN_IDS', 'clean-ids.txt')
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(4)

FP32 = os.path.join(OUT, 'ayman-phoneme-fp32.onnx')
INT8 = os.path.join(OUT, 'ayman-phoneme-int8.onnx')
FP16 = os.path.join(OUT, 'ayman-phoneme-fp16.onnx')


def log_softmax(v):
    v = v.astype(np.float32)
    m = v.max(axis=-1, keepdims=True)
    return v - m - np.log(np.exp(v - m).sum(axis=-1, keepdims=True))


def build():
    fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000,
                                  padding_value=0.0, do_normalize=True,
                                  return_attention_mask=False)
    tk = Wav2Vec2CTCTokenizer.from_pretrained(MODEL)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL).eval()
    vocab = tk.get_vocab()          # token -> id
    inv = {int(v): k for k, v in vocab.items()}
    vocab_list = [inv.get(i, '') for i in range(max(inv) + 1)]
    return fe, model, vocab_list, int(tk.pad_token_id)


def ensure_onnx(model):
    if not os.path.exists(FP32):
        dummy = torch.zeros(1, 32000 * 6)
        torch.onnx.export(model, dummy, FP32, input_names=['input_values'],
                          output_names=['logits'],
                          dynamic_axes={'input_values': {0: 'batch', 1: 'samples'},
                                        'logits': {0: 'batch', 1: 'frames'}},
                          opset_version=17, do_constant_folding=True, dynamo=False)
        print('exported fp32 %d bytes' % os.path.getsize(FP32), flush=True)
    if not os.path.exists(INT8):
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(FP32, INT8, weight_type=QuantType.QInt8)
        print('quantised int8 %d bytes' % os.path.getsize(INT8), flush=True)


def ensure_fp16(model):
    # fp16 whole-graph conversion of the same fp32 export. keep_io_types stays True, so the graph
    # still takes float32 samples and casts inside: weights and arithmetic are fp16, the interface
    # is unchanged, and the same normalised input feeds every graph.
    if os.path.exists(FP16):
        return
    ensure_onnx(model)
    import onnx
    m = onnx.load(FP32)
    try:
        from onnxconverter_common import float16 as oc16
        m16 = oc16.convert_float_to_float16(m, keep_io_types=True)
    except Exception:  # noqa: BLE001
        from onnxruntime.transformers.float16 import convert_float_to_float16
        m16 = convert_float_to_float16(m, keep_io_types=True)
    onnx.save(m16, FP16)
    print('converted fp16 %d bytes (fp32 %d)'
          % (os.path.getsize(FP16), os.path.getsize(FP32)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['clean110', 'full', 'fp16full'])
    a = ap.parse_args()

    fe, model, vocab_list, pad = build()
    if a.stage == 'fp16full':
        ensure_fp16(model)
        import onnxruntime as ort
        s32 = ort.InferenceSession(FP32, providers=['CPUExecutionProvider'])
        s16 = ort.InferenceSession(FP16, providers=['CPUExecutionProvider'])
        s8 = None
        print('fp16 graph %d bytes, fp32 graph %d bytes'
              % (os.path.getsize(FP16), os.path.getsize(FP32)), flush=True)
    else:
        ensure_onnx(model)
        import onnxruntime as ort
        s32 = ort.InferenceSession(FP32, providers=['CPUExecutionProvider'])
        s8 = ort.InferenceSession(INT8, providers=['CPUExecutionProvider'])
        s16 = None
    try:
        import librosa
    except Exception:  # noqa: BLE001
        librosa = None

    rows = pq.read_table(PQ, columns=['ID', 'audio']).to_pylist()
    by_id = {str(r['ID']): r for r in rows}
    clean = [l.strip() for l in open(CLEAN_IDS, encoding='utf-8') if l.strip()]
    order = clean if a.stage == 'clean110' else [str(r['ID']) for r in rows]
    tag = a.stage
    if a.stage == 'fp16full':
        stacks = {'onnx-fp32': {}, 'onnx-fp16': {}}
    else:
        stacks = {'torch': {}, 'onnx-fp32': {}, 'onnx-int8': {}}
    t0 = time.time()
    errors = 0
    for i, cid in enumerate(order):
        r = by_id.get(cid)
        if r is None:
            errors += 1
            continue
        data = r['audio']['bytes'] if isinstance(r['audio'], dict) else r['audio']
        wav, sr = sf.read(io.BytesIO(data), dtype='float32')
        if wav.ndim > 1:
            wav = wav.mean(1)
        if sr != 16000:
            if librosa is None:
                errors += 1
                continue
            wav = librosa.resample(wav, orig_sr=sr, target_sr=16000).astype('float32')
        x = fe(wav, sampling_rate=16000, return_tensors='np')['input_values'][0].astype(np.float32)
        o32 = s32.run(None, {'input_values': x[None, :]})[0][0]
        stacks['onnx-fp32'][cid] = log_softmax(o32).astype(np.float16)
        if a.stage == 'fp16full':
            o16 = s16.run(None, {'input_values': x[None, :]})[0][0]
            stacks['onnx-fp16'][cid] = log_softmax(o16).astype(np.float16)
        else:
            with torch.no_grad():
                lt = model(torch.from_numpy(x)[None, :]).logits.numpy()[0]
            o8 = s8.run(None, {'input_values': x[None, :]})[0][0]
            stacks['torch'][cid] = log_softmax(lt).astype(np.float16)
            stacks['onnx-int8'][cid] = log_softmax(o8).astype(np.float16)
        if i % 50 == 0:
            print('%s %d of %d %.0fs' % (tag, i, len(order), time.time() - t0), flush=True)

    if a.stage == 'fp16full':
        ag = []
        for cid in order:
            if cid in stacks['onnx-fp16'] and cid in stacks['onnx-fp32']:
                ag.append(float((stacks['onnx-fp16'][cid].argmax(1) ==
                                 stacks['onnx-fp32'][cid].argmax(1)).mean()))
        print('crosscheck onnx-fp16 vs onnx-fp32 clips %d mean %.6f min %.6f'
              % (len(ag), float(np.mean(ag)), float(np.min(ag))), flush=True)
        stacks = {'onnx-fp16': stacks['onnx-fp16']}
    for name, d in stacks.items():
        path = os.path.join(OUT, 'logits-%s-%s.npz' % (name, tag))
        ids = [c for c in order if c in d]
        np.savez_compressed(path, vocab=np.array(vocab_list, dtype=object),
                            pad=pad, ids=np.array(ids),
                            **{'L_' + k: v for k, v in d.items()})
        print('wrote %s clips %d bytes %d' % (path, len(ids), os.path.getsize(path)), flush=True)

    if a.stage == 'clean110' and os.path.exists('qlogits-ayman.npz'):
        ref = np.load('qlogits-ayman.npz', allow_pickle=True)
        for name in ('torch', 'onnx-fp32', 'onnx-int8'):
            ag, mm = [], 0
            for cid, arr in stacks[name].items():
                k = 'L_' + cid
                if k not in ref.files:
                    continue
                r = ref[k].astype(np.float32)
                if r.shape[0] != arr.shape[0]:
                    mm += 1
                    continue
                ag.append(float((r.argmax(1) == arr.argmax(1)).mean()))
            print('crosscheck %s vs qlogits-ayman.npz (normalised input): clips %d '
                  'mean %.6f min %.6f frame_mismatch %d'
                  % (name, len(ag), float(np.mean(ag)), float(np.min(ag)), mm), flush=True)
    print('errors %d' % errors, flush=True)


if __name__ == '__main__':
    main()
