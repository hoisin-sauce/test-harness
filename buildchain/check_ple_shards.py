import json
import urllib.request

URL = "https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF/tree/main?recursive=true"
d = json.load(urllib.request.urlopen(URL, timeout=90))
G = 2 ** 30
rows = []
for x in d:
    if x.get("type") != "file":
        continue
    p = x["path"]
    if p.endswith("00002-of-00002.gguf"):
        oid = (x.get("lfs") or {}).get("oid")
        rows.append((x.get("size", 0) / G, oid, p.split("/")[0]))
for size, oid, name in sorted(rows):
    print("%6.2f GiB  %s  %s" % (size, oid, name))
