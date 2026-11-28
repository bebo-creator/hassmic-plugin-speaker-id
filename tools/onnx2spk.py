"""onnx2spk.py model.onnx out.spk --mode int8|fp16|f32
The large weights (ndim >= 2, >= 1000 elements) are written in the chosen form, the rest as f32."""
import argparse, os, onnx
from onnx import numpy_helper
import spkfile

ap = argparse.ArgumentParser()
ap.add_argument("onnx"); ap.add_argument("out")
ap.add_argument("--mode", choices=["int8", "fp16", "f32"], default="int8")
ap.add_argument("--model-id", default="wespeaker-voxceleb-ecapa-tdnn512")
a = ap.parse_args()
big_dt = {"int8": spkfile.DT_I8, "fp16": spkfile.DT_F16, "f32": spkfile.DT_F32}[a.mode]
m = onnx.load(a.onnx)
ts = []
for init in m.graph.initializer:
    arr = numpy_helper.to_array(init).astype("float32")
    if init.data_type != onnx.TensorProto.FLOAT: continue
    dt = big_dt if (arr.ndim >= 2 and arr.size >= 1000) else spkfile.DT_F32
    ts.append((init.name, arr, dt))
crc = spkfile.write(a.out, ts, a.model_id)
nq = sum(1 for t in ts if t[2] != spkfile.DT_F32)
print(f"{a.out}: {len(ts)} tensors ({nq} {a.mode}), {os.path.getsize(a.out)/1e6:.2f} MB, crc32 {crc:08x}")
