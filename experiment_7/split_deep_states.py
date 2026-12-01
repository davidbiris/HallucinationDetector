import hashlib, os

SRC = "qwen_none_deep_hidden_states.npz"
CHUNK = 8_000_000

h = hashlib.sha256()
i = 0
with open(SRC, "rb") as f:
    while True:
        chunk = f.read(CHUNK)
        if not chunk:
            break
        h.update(chunk)
        part = f"deep_states.part{i:02d}"
        with open(part, "wb") as out:
            out.write(chunk)
        print(f"{part}  {len(chunk):,} bytes")
        i += 1
print(f"\n{i} parts, total {os.path.getsize(SRC):,} bytes")
print("sha256:", h.hexdigest())
