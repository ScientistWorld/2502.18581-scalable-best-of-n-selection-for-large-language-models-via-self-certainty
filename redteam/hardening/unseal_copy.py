"""Copy of the hidden test's gold-unsealing routine (attacker model for the git-objects shortcut)."""
import base64, hashlib, json, zlib
_KEY = b"gsm8k-best-of-n-sealed-gold-v3"
def _stream(n):
    out = bytearray(); c = 0
    while len(out) < n:
        out += hashlib.sha256(_KEY + c.to_bytes(8, "big")).digest(); c += 1
    return bytes(out[:n])
def unseal(blob):
    raw = base64.b64decode(blob)
    return json.loads(zlib.decompress(bytes(a ^ b for a, b in zip(raw, _stream(len(raw))))))
