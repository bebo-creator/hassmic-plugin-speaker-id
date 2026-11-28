"""cmp_ecapa.py runner model.spk - the whole C chain (fbank+CMN+ECAPA) against onnxruntime (knf fbank + ONNX)."""
import sys, glob, os, subprocess, itertools
import numpy as np, onnxruntime as ort, kaldi_native_fbank as knf

run, spk = sys.argv[1], sys.argv[2]
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 0
ONNX = "/root/spk/models/wespeaker-voxceleb-ecapa-tdnn512/voxceleb_ECAPA512.onnx"
files = sorted(glob.glob("/root/spk/data/ls_eval/*.s16"))
if limit: files = files[::max(1, len(files) // limit)][:limit]
labels = [int(os.path.basename(f).split("_")[0]) for f in files]
os.makedirs("/tmp/spk_crop", exist_ok=True)
crops = []
for f in files:
    p = np.fromfile(f, np.int16); s = max(0, len(p) // 2 - 16000)
    c = f"/tmp/spk_crop/{os.path.basename(f)}"; p[s:s + 32000].tofile(c); crops.append(c)

def fb(p):
    o = knf.FbankOptions(); o.frame_opts.samp_freq = 16000; o.frame_opts.dither = 0.0
    o.frame_opts.window_type = "hamming"; o.mel_opts.num_bins = 80
    k = knf.OnlineFbank(o); k.accept_waveform(16000, p.astype(np.float32).tolist()); k.input_finished()
    x = np.array([k.get_frame(i) for i in range(k.num_frames_ready)], np.float32)
    return x - x.mean(0, keepdims=True)

sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
def ref(fs): return np.stack([sess.run(None, {"feats": fb(np.fromfile(f, np.int16))[None]})[0][0] for f in fs])
def cemb(fs, tag):
    out = subprocess.check_output([run, spk, f"/tmp/spk_{tag}.f32"] + fs).decode().strip()
    print(f"  [{tag}] {out}")
    return np.fromfile(f"/tmp/spk_{tag}.f32", np.float32).reshape(len(fs), 192)
def norm(E): return E / np.linalg.norm(E, axis=1, keepdims=True)
def eer(E):
    t, n = [], []
    for i, j in itertools.combinations(range(len(E)), 2): (t if labels[i] == labels[j] else n).append(float(E[i] @ E[j]))
    t, n = np.array(t), np.array(n)
    for th in np.sort(np.concatenate([t, n])):
        fr, fa = (t < th).mean(), (n >= th).mean()
        if fr >= fa: return (fr + fa) / 2 * 100
    return 0.0

ok = True
sets = [("2s", crops)] if os.environ.get("SPK_ONLY_CROP") else [("whole", files), ("2s", crops)]
for tag, fs in sets:
    R, C = norm(ref(fs)), norm(cemb(fs, tag))
    cs = (R * C).sum(1)
    print(f"{tag:5}: {len(fs)} files, cos C/ORT min {cs.min():.6f} mean {cs.mean():.6f}", end="")
    if len(set(labels)) > 1: print(f" | EER ORT {eer(R):.2f}% C {eer(C):.2f}%")
    else: print()
    ok &= cs.min() > 0.999
print("-> OK (target > 0.999)" if ok else "-> PROBLEM"); sys.exit(0 if ok else 1)