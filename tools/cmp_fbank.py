"""Compares the C fbank with kaldi-native-fbank (the reference) and checks the ECAPA embedding of both."""
import subprocess, sys, os
import numpy as np
import kaldi_native_fbank as knf
import onnxruntime as ort

BIN = sys.argv[1]
MODEL = "/root/spk/models/wespeaker-voxceleb-ecapa-tdnn512/voxceleb_ECAPA512.onnx"
TMP = "/tmp/spk_fb"
os.makedirs(TMP, exist_ok=True)
rng = np.random.default_rng(1234)
SR = 16000

def speechlike(sec):
    n = int(sec * SR); t = np.arange(n) / SR
    f0 = 120 + 40 * np.sin(2 * np.pi * 3 * t)
    ph = 2 * np.pi * np.cumsum(f0) / SR
    x = sum(np.sin(k * ph) / k for k in range(1, 30))
    env = (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)) ** 2
    x = x * env + 0.05 * rng.standard_normal(n)
    return x / np.abs(x).max() * 12000

sigs = {
    "noise_2s": rng.standard_normal(2 * SR) * 3000,
    "quiet_noise_1.3s": rng.standard_normal(int(1.3 * SR) + 37) * 20,
    "sweep_3s": 10000 * np.sin(2 * np.pi * np.cumsum(np.linspace(50, 7900, 3 * SR)) / SR),
    "speechlike_2.5s": speechlike(2.5),
    "speechlike_6s": speechlike(6.0),
    "silence_1s": np.zeros(SR),
    "clipped_1s": np.clip(rng.standard_normal(SR) * 40000, -32768, 32767),
}

def ref_fbank(pcm):
    o = knf.FbankOptions()
    o.frame_opts.samp_freq = SR
    o.frame_opts.dither = 0.0
    o.frame_opts.window_type = "hamming"
    o.frame_opts.frame_length_ms = 25
    o.frame_opts.frame_shift_ms = 10
    o.frame_opts.snip_edges = True
    o.mel_opts.num_bins = 80
    fb = knf.OnlineFbank(o)
    fb.accept_waveform(SR, pcm.astype(np.float32).tolist())
    fb.input_finished()
    return np.array([fb.get_frame(i) for i in range(fb.num_frames_ready)], dtype=np.float32)

sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0].name
def emb(f):
    f = f - f.mean(0, keepdims=True)
    return sess.run(None, {inp: f[None].astype(np.float32)})[0][0]

worst = 0.0; ok = True
print(f"{'signal':18} {'frames':>6} {'max|d|':>9} {'mean|d|':>9} {'cos emb':>10}")
for name, x in sigs.items():
    pcm = np.round(x).astype(np.int16)
    raw = f"{TMP}/{name}.s16"; out = f"{TMP}/{name}.f32"
    pcm.tofile(raw)
    nf = int(subprocess.check_output([BIN, raw, out]).decode().strip())
    c = np.fromfile(out, dtype=np.float32).reshape(nf, 80)
    r = ref_fbank(pcm)
    if r.shape != c.shape:
        print(name, "A DIFFERENT NUMBER OF FRAMES", r.shape, c.shape); ok = False; continue
    d = np.abs(r - c)
    if name == "silence_1s":
        cs = float("nan")
    else:
        a, b = emb(r), emb(c)
        cs = float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    print(f"{name:18} {nf:5d} {d.max():9.2e} {d.mean():9.2e} {cs:10.7f}")
    worst = max(worst, d.max())
    if d.max() > 1e-3 or (cs == cs and cs < 0.99999): ok = False
print("LARGEST DIFFERENCE:", f"{worst:.2e}", "-> OK" if ok else "-> PROBLEM")
sys.exit(0 if ok else 1)
