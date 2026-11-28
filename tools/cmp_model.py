"""cmp_model.py runner model.spk: the C decoding against Python, and a check of a damaged file."""
import sys, subprocess, numpy as np, spkfile, shutil
run, path = sys.argv[1], sys.argv[2]
out = subprocess.check_output([run, path, "/tmp/spk_dump.f32"]).decode().strip(); print(out)
_, _, t = spkfile.read(path)
ref = np.concatenate([a.reshape(-1) for _, a in t.values()]).astype(np.float32)
c = np.fromfile("/tmp/spk_dump.f32", np.float32)
assert c.shape == ref.shape, (c.shape, ref.shape)
d = np.abs(c - ref).max(); print(f"C against Python: max. difference {d:.3e}")
ok = d == 0.0
for pos, what in [(100, "table"), (len(open(path,'rb').read()) - 5, "data"), (3, "magic")]:
    shutil.copy(path, "/tmp/spk_bad.spk")
    with open("/tmp/spk_bad.spk", "r+b") as f:
        f.seek(pos); b = f.read(1); f.seek(pos); f.write(bytes([b[0] ^ 0x40]))
    r = subprocess.run([run, "/tmp/spk_bad.spk"], capture_output=True, text=True)
    print(f"damaged byte ({what}): code {r.returncode}, {r.stdout.strip()}")
    ok &= r.returncode != 0
print("-> OK" if ok else "-> PROBLEM"); sys.exit(0 if ok else 1)
