"""spk_check.py model.onnx a.spk [b.spk ...]
1) reads the .spk (CRC), compares the tensors with the ONNX;
2) puts the decoded weights into the ONNX and compares the embeddings of LibriSpeech (12 speakers x 10);
3) EER for whole files and for 2 s crops (original against .spk)."""
import sys, glob, os, itertools
import numpy as np, onnx, onnxruntime as ort
from onnx import numpy_helper
import kaldi_native_fbank as knf
import spkfile

ONNX = sys.argv[1]; SPKS = sys.argv[2:]
m0 = onnx.load(ONNX)
orig = {i.name: numpy_helper.to_array(i) for i in m0.graph.initializer}

def fbank(pcm):
    o = knf.FbankOptions(); o.frame_opts.samp_freq = 16000; o.frame_opts.dither = 0.0
    o.frame_opts.window_type = "hamming"; o.mel_opts.num_bins = 80
    fb = knf.OnlineFbank(o); fb.accept_waveform(16000, pcm.astype(np.float32).tolist()); fb.input_finished()
    f = np.array([fb.get_frame(i) for i in range(fb.num_frames_ready)], np.float32)
    return f - f.mean(0, keepdims=True)

files = sorted(glob.glob("/root/spk/data/ls_eval/*.s16"))
labels = [int(os.path.basename(f).split("_")[0]) for f in files]
pcms = [np.fromfile(f, np.int16) for f in files]
full = [fbank(p) for p in pcms]
# a 2 s crop from the middle of the file
crop = [fbank(p[max(0, len(p)//2 - 16000): max(0, len(p)//2 - 16000) + 32000]) for p in pcms]
print(f"files: {len(files)}, speakers: {len(set(labels))}, mean length {np.mean([len(p) for p in pcms])/16000:.1f} s")

def session(weights=None):
    m = onnx.ModelProto(); m.CopyFrom(m0)
    if weights:
        for init in m.graph.initializer:
            if init.name in weights:
                init.CopyFrom(numpy_helper.from_array(weights[init.name].astype(np.float32), init.name))
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    return ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])

def embs(sess, feats):
    e = np.stack([sess.run(None, {"feats": f[None]})[0][0] for f in feats])
    return e / np.linalg.norm(e, axis=1, keepdims=True)

def eer(E):
    tgt, non = [], []
    for i, j in itertools.combinations(range(len(E)), 2):
        (tgt if labels[i] == labels[j] else non).append(float(E[i] @ E[j]))
    tgt, non = np.array(tgt), np.array(non)
    for th in np.sort(np.concatenate([tgt, non])):
        frr = (tgt < th).mean(); far = (non >= th).mean()
        if frr >= far: return (frr + far) / 2 * 100, th
    return 0.0, 0.0

s0 = session()
E0f, E0c = embs(s0, full), embs(s0, crop)
e, th = eer(E0f); ec, thc = eer(E0c)
print(f"{'original ONNX f32':26} EER whole {e:5.2f}% (threshold {th:.3f})  EER 2 s {ec:5.2f}% (threshold {thc:.3f})")

for p in SPKS:
    mid, crc, t = spkfile.read(p)
    worst_rel = 0.0; missing = set(orig) - set(t)
    for name, (dt, a) in t.items():
        o = orig[name]
        assert a.shape == o.shape, name
        if dt == spkfile.DT_F32: assert np.array_equal(a, o), name
        else: worst_rel = max(worst_rel, float(np.abs(a - o).max() / (np.abs(o).max() + 1e-12)))
    s = session({k: v[1] for k, v in t.items()})
    Ef, Ec = embs(s, full), embs(s, crop)
    cf = (Ef * E0f).sum(1); cc = (Ec * E0c).sum(1)
    e, th = eer(Ef); ec, thc = eer(Ec)
    print(f"{os.path.basename(p):26} crc {crc:08x} id {mid}, missing {len(missing)}, max. rel. error in a weight {worst_rel:.2e}")
    print(f"{'':26} cos to the original: whole min {cf.min():.5f} mean {cf.mean():.5f} | 2 s min {cc.min():.5f} mean {cc.mean():.5f}")
    print(f"{'':26} EER whole {e:5.2f}% (threshold {th:.3f})  EER 2 s {ec:5.2f}% (threshold {thc:.3f})")
