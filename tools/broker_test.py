#!/usr/bin/env python3
"""speaker-id against a stand-in broker on a socketpair, written from sdk/PROTOCOL.md (not hassmic itself).

    tools/broker_test.py PROGRAM MODEL.spk [--qemu QEMU] [--quick] [--seconds S] [--data DIR]

Voices of LibriSpeech (CC BY 4.0; DIR, default tests/data: <speaker>_<id>.s16, 4 s each) talk to it with no learning
step: three of them must become Voice 1..3 by themselves, a fourth must stay unknown while the places are taken,
Forget (two presses) must free a place, the statistics row must count, everything must survive a restart, and the
stored voices of 0.1 (DIR/v1_profile.f32: a learned voice as 0.1 kept it) and of 0.2/0.3 must be kept."""
import argparse, array, glob, json, os, re, select, socket, struct, subprocess, sys, time, zlib
import numpy as np

HELLO, WELCOME, CONFIG, READY, STOP, OK, ERR = 1, 2, 4, 5, 8, 10, 11
FILES, FILE_OPEN = 20, 21
STORE_GET, STORE_VALUE, STORE_PUT, STORE_DEL = 40, 41, 42, 43
ENTITY_STATE, EVENT, ACTION = 90, 91, 93
REQ_START, REQ_END = 110, 111

def s(t): b = t if isinstance(t, bytes) else t.encode(); return struct.pack("<H", len(b)) + b
def msg(kind, mid, body=b""): return struct.pack("<HHI", kind, 0, mid) + body
def rs(b, at): n, = struct.unpack_from("<H", b, at); return b[at + 2:at + 2 + n], at + 2 + n

ap = argparse.ArgumentParser()
ap.add_argument("program"); ap.add_argument("model")
ap.add_argument("--qemu"); ap.add_argument("--quick", action="store_true")
ap.add_argument("--data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "data"))
ap.add_argument("--seconds", type=float, default=4.0)
a = ap.parse_args()
REQUIRES = list(json.load(open(os.path.join(os.path.dirname(__file__), "..", "manifest.json")))["requires"].items())

def clip(path, sec):
    x = np.fromfile(path, np.int16); n = int(sec * 16000); st = max(0, len(x) // 2 - n // 2)
    return x[st:st + n]
by = {}
for f in sorted(glob.glob(os.path.join(a.data, "*.s16"))):
    by.setdefault(int(os.path.basename(f).split("_")[0]), []).append(f)
spk = sorted(by)
A, B, C, D = spk[0], spk[1], spk[2], spk[3]
NAMES = [("voice_1_name", "Anna"), ("voice_2_name", "Ben"), ("voice_3_name", "Carl")]
ok_all = True
def say(good, what):
    global ok_all
    print(("ok   " if good else "FAIL ") + what); ok_all = ok_all and bool(good)

class Plugin:
    def __init__(self, store):
        self.store = store; self.states = {}; self.log = []
        self.b, p = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        fd = p.fileno()
        argv = ([a.qemu] if a.qemu else []) + [a.program]
        # the plugin's end as its descriptor 3, as the launcher gives it (bash: sh redirects only 0..9)
        self.proc = subprocess.Popen(["bash", "-c", f'exec "$@" 3<&{fd} {fd}<&-', "bash"] + argv, pass_fds=(fd,),
                                     stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        p.close(); self.b.settimeout(30); os.set_blocking(self.proc.stderr.fileno(), False)
        k, mid, body = self.recv(); assert k == HELLO, k
        self.b.send(msg(WELCOME, mid, struct.pack("<I", 1) + s("Echo Dot (5th Gen)") + s("echo-test") + s("Test Echo") + s("Europe/Istanbul")
                        + struct.pack("<H", len(REQUIRES)) + b"".join(s(n) + struct.pack("<H", v) for n, v in REQUIRES)))
        sets = NAMES + [("threshold", "50"), ("learn_threshold", "60"), ("max_seconds", "4"), ("unknown", "unknown")]
        self.b.send(msg(CONFIG, 0, struct.pack("<H", len(sets)) + b"".join(s(k) + s(v) for k, v in sets)))
        item = s("ecapa512_fp16") + bytes([1]) + s("ECAPA TDNN 512 fp16") + struct.pack("<HH", 0, 1) + s(".spk") + struct.pack("<I", os.path.getsize(a.model))
        self.b.send(msg(FILES, 0, s("model") + struct.pack("<H", 1) + item))
        self.wait(lambda k, b: k == READY, 20, "READY")

    def recv(self):
        data, _, _, _ = self.b.recvmsg(40000, socket.CMSG_SPACE(4))
        if not data: raise EOFError
        k, _, mid = struct.unpack_from("<HHI", data); return k, mid, data[8:]

    def drain_log(self):
        try:
            x = self.proc.stderr.read()
            if x: self.log += x.decode(errors="replace").splitlines()
        except Exception: pass

    def handle(self, k, mid, body):
        if k == STORE_GET:
            key, _ = rs(body, 0); v = self.store.get(key.decode())
            self.b.send(msg(STORE_VALUE, mid, s(v)) if v is not None else msg(ERR, mid, struct.pack("<H", 6)))
        elif k == STORE_PUT:
            key, at = rs(body, 0); v, _ = rs(body, at); self.store[key.decode()] = v; self.b.send(msg(OK, mid))
        elif k == STORE_DEL:
            key, _ = rs(body, 0); self.store.pop(key.decode(), None); self.b.send(msg(OK, mid))
        elif k == FILE_OPEN:
            fd = os.open(a.model, os.O_RDONLY)
            self.b.sendmsg([msg(OK, mid)], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [fd]))]); os.close(fd)
        elif k == ENTITY_STATE:
            n, at = rs(body, 0); v, _ = rs(body, at); self.states[n.decode()] = v.decode()
        elif k == EVENT:
            raise AssertionError("0.2 sends no events")

    def wait(self, pred, timeout, what):
        end = time.time() + timeout
        while time.time() < end:
            r, _, _ = select.select([self.b], [], [], max(0.01, end - time.time()))
            self.drain_log()
            if not r: continue
            k, mid, body = self.recv(); self.handle(k, mid, body)
            if pred(k, body): return
        raise TimeoutError(what)

    def settle(self, sec=0.3):
        try: self.wait(lambda k, b: False, sec, "")
        except TimeoutError: pass

    def count(self):
        m = re.match(r"(\d+) requests", self.states.get("statistics", "")); return int(m.group(1)) if m else -1

    def voice(self):
        on = [i + 1 for i in range(3) if self.states.get(f"voice_{i + 1}") == "on"]
        return on[0] if len(on) == 1 else (0 if not on else on)

    def action(self, act):
        self.b.send(msg(ACTION, 0, s(act) + bytes([2]) + s("") + struct.pack("<H", 0))); self.settle(0.3)

    def request(self, pcm, run, timeout):
        x, y = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.b.sendmsg([msg(REQ_START, 0, struct.pack("<IBB", run, 1, 0) + s("Alexa"))],
                       [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [y.fileno()]))]); y.close()
        audio = np.concatenate([np.zeros(12800, np.int16), pcm.astype(np.int16)])
        x.setblocking(False)                  # a plugin that waits for an answer (a storage write) reads no audio meanwhile
        for off in range(0, len(audio), 2048):
            pkt = struct.pack("<II", run, off) + audio[off:off + 2048].tobytes()
            while True:
                try: x.send(pkt); break
                except BlockingIOError: self.settle(0.01)
            self.settle(0)
        x.close()
        n0 = self.count()
        self.b.send(msg(REQ_END, 0, struct.pack("<IBII", run, 1, len(audio), 0)))
        self.wait(lambda k, b: self.count() > n0, timeout, f"result of run {run}")
        self.settle(0.05)
        return self.voice()

    def stop(self):
        self.b.send(msg(STOP, 0))
        try: self.wait(lambda k, b: False, 5, "")
        except (TimeoutError, EOFError, ConnectionError, OSError): pass
        try: rc = self.proc.wait(5)
        except subprocess.TimeoutExpired: self.proc.kill(); rc = "killed"
        self.drain_log(); return rc

per = 60 if a.qemu else 15
sec = a.seconds
t0 = time.time()
run = 1
def req(p, f):
    global run
    v = p.request(clip(f, sec), run, per); run += 1; return v

# ---- 1: an empty plugin learns three voices by itself
store = {}
p = Plugin(store)
p.wait(lambda k, b: p.states.get("statistics", "").startswith("0 requests"), 120 if a.qemu else 20, "model loaded")
say(True, f"started: '{p.states['statistics']}'")
for slot, (spkr, name) in enumerate([(A, "Anna"), (B, "Ben"), (C, "Carl")], 1):
    got = [req(p, f) for f in by[spkr][:3]]
    say(got[:2] == [0, 0] and got[2] == slot, f"{name}: first two unknown, the third makes Voice {slot}: {got}")
st = p.states["statistics"]
say("Anna 3" in st and "Ben 3" in st and "Carl 3" in st, f"statistics: '{st}'")

hits = wrong = total = 0
ntest = 1 if a.quick else 4
for slot, spkr in [(1, A), (2, B), (3, C)]:
    for f in by[spkr][3:3 + ntest]:
        v = req(p, f); total += 1; hits += v == slot; wrong += v not in (slot, 0)
        print(f"     voice {slot} -> {v}   ({p.states['statistics'].split('| last: ')[-1]})")
say(wrong == 0 and hits >= total - (0 if a.quick else 2), f"told apart: {hits} of {total} right, {wrong} wrong")

if not a.quick:
    got = [req(p, f) for f in by[D][:3]]
    say(got == [0, 0, 0], f"a fourth voice while all places are taken stays unknown: {got}")
    p.action("forget_2")
    say("press Forget Ben again" in p.states["statistics"], f"Forget voice 2, first press: '{p.states['statistics'].split('| ')[-1]}'")
    p.action("forget_2")
    say("Ben forgotten" in p.states["statistics"] and "Ben free" in p.states["statistics"], f"second press: '{p.states['statistics']}'")
    say("unknown kept" not in p.states["statistics"], "Forget clears the unknown kept too")
    got = [req(p, f) for f in by[D][3:6]]
    say(got == [0, 0, 2], f"the fourth voice takes the free place after three requests of its own: {got}")

v = p.request((np.random.default_rng(1).standard_normal(16000) * 3).astype(np.int16), run, per); run += 1
say(v == 0 and "too short" in p.states["statistics"], f"silence: all off, '{p.states['statistics']}'")
probe = by[A][-1]
v0 = req(p, probe)
stats0 = p.states["statistics"].split(" | last")[0]
rc = p.stop(); say(rc == 0, f"STOP: exit {rc}")

p = Plugin(store)
p.wait(lambda k, b: p.states.get("statistics", "")[:1].isdigit(), 120 if a.qemu else 20, "model loaded again")
say(p.states["statistics"].split(" | last")[0] == stats0, f"after a restart the statistics are the same: '{stats0}'")
v = req(p, probe)
say(v == v0 == 1, f"the same Anna request before and after the restart: Voice {v0} -> Voice {v}")
rc = p.stop(); say(rc == 0, f"STOP: exit {rc}")

# ---- 2: the learned voice of 0.1.0 becomes Voice 1
# (the sum of the voice prints of B's first three requests, as 0.1 kept a learned voice)
summ = np.fromfile(os.path.join(a.data, "v1_profile.f32"), np.float32)
assert summ.shape == (192,)
crc = int.from_bytes(open(a.model, "rb").read()[24:28], "little")
v1 = struct.pack("<IIII", 0x50504b53, 1, crc, 1) + bytes([5]) + b"user1" + struct.pack("<H", 3) + summ.tobytes()
store2 = {"profiles": v1}
p = Plugin(store2)
p.wait(lambda k, b: p.states.get("statistics", "")[:1].isdigit(), 120 if a.qemu else 20, "model loaded (0.1 data)")
say("Anna 3" in p.states["statistics"] and "profiles" not in store2 and "voices" in store2, f"0.1's user1 became Voice 1: '{p.states['statistics']}'")
v = req(p, by[B][3])
say(v == 1, f"a request of that voice -> Voice {v}")
rc = p.stop(); say(rc == 0, f"STOP: exit {rc}")

# ---- 3: the voices of 0.2/0.3 (one center each, "SPV2") are kept: each center becomes the voice's first sample
z = np.zeros(192, np.float32).tobytes()
v2 = struct.pack("<9I", 0x32565053, 2, crc, 3, 0, 5, 3, 2, 0) + struct.pack("<II", 3, 3) + summ.tobytes() + (struct.pack("<II", 0, 0) + z) * 2
store3 = {"voices": v2}
p = Plugin(store3)
p.wait(lambda k, b: p.states.get("statistics", "")[:1].isdigit(), 120 if a.qemu else 20, "model loaded (0.3 data)")
say(p.states["statistics"].startswith("5 requests") and "Anna 3" in p.states["statistics"], f"0.3's voices kept: '{p.states['statistics']}'")
v = req(p, by[B][3])
say(v == 1, f"a request of that voice -> Voice {v}")
rc = p.stop(); say(rc == 0, f"STOP: exit {rc}")
say(store3["voices"][:4] == struct.pack("<I", 0x33565053), "saved again in the new form (SPV3) at STOP")
print("plugin log:"); [print("   ", l) for l in p.log[-6:]]
print("-> OK" if ok_all else "-> FAIL", f"({time.time() - t0:.0f} s)")
sys.exit(0 if ok_all else 1)