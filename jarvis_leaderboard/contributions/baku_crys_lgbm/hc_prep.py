"""Fetch JARVIS dft_3d (jdft_3d-12-12-2022.json zip, ~41 MB) into RAM only, stream-decode the JSON array object by object,
keep ONLY the `atoms` field (+jid) of ids that appear in the requested benchmark split files. Nothing is unzipped to disk.
Other DFT properties are deliberately NOT kept (they are labels of other boards, not legitimate inputs).
usage: hc_prep.py <out.pkl> <bench.json.zip> [<bench.json.zip> ...]"""
import sys, io, json, zipfile, pickle, urllib.request, time, hashlib
URL = "https://ndownloader.figshare.com/files/38521619"; MEMBER = "jdft_3d-12-12-2022.json"
out, benches = sys.argv[1], sys.argv[2:]
need = set()
for b in benches:
    z = zipfile.ZipFile(b); s = json.loads(z.read(z.namelist()[0]))
    for part in s: need |= set(s[part])
print("ids needed", len(need), flush=True)
t0 = time.time(); raw = urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "python-urllib"}), timeout=300).read()
print("downloaded bytes", len(raw), "sha256", hashlib.sha256(raw).hexdigest(), round(time.time() - t0), "s", flush=True)
zf = zipfile.ZipFile(io.BytesIO(raw)); print("members", zf.namelist(), flush=True)
import re
dec = json.JSONDecoder(); keep = {}; n = 0; buf = ""; WS = re.compile(r"[\s,]*")
with zf.open(MEMBER) as fh:
    txt = io.TextIOWrapper(fh, encoding="utf-8"); started = False
    while True:
        chunk = txt.read(1 << 22)
        buf += chunk
        if not started:
            buf = buf.lstrip(); assert buf[0] == "[", buf[:20]; buf = buf[1:]; started = True
        i = 0
        while True:
            i = WS.match(buf, i).end()
            if i >= len(buf) or buf[i] == "]": break
            try: obj, end = dec.raw_decode(buf, i)
            except json.JSONDecodeError: break          # incomplete object, need more text
            i = end; n += 1
            if obj.get("jid") in need: keep[obj["jid"]] = obj["atoms"]
        buf = buf[i:]
        if not chunk: break
print("parsed objects", n, "kept", len(keep), "missing", len(need - set(keep)), round(time.time() - t0), "s", flush=True)
del raw, zf
pickle.dump(keep, open(out, "wb")); print("saved", out, flush=True)
