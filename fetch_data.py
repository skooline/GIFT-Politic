"""Fetch the original, pinned aggregate datasets; no secret token is needed."""
from __future__ import annotations
import base64
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "cavari": ("cran/tseffects", "63d7545b18bc4c83173b6741e0ac36c346148675"),
    "wooldridge": ("vincentarelbundock/Rdatasets", "71441ea9054a0121e5bb5b2da6ec608b3f764678"),
}
CSV_HASHES = {
    "cavari": "62588a2fd7b3d55300b967549178b1367d4cb51e743c8fe1018096c100600cd0",
    "wooldridge": "8517c02269042c86a51329ffb5ff96dc69258258a03a29c521aaba49be40d9e4",
}

def retrieve(repository, sha):
    url = f"https://api.github.com/repos/{repository}/git/blobs/{sha}"
    request = Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": "GIFT-Politic-reproduction"})
    with urlopen(request, timeout=60) as response:
        obj = json.load(response)
    data = base64.b64decode(obj["content"])
    if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != sha:
        raise ValueError(f"Source integrity check failed: {repository}/{sha}")
    return data

def main():
    import rdata
    for key, (repo, sha) in SOURCES.items():
        content = retrieve(repo, sha)
        if key == "cavari":
            with tempfile.TemporaryDirectory() as path:
                source = Path(path)/"approval.rda"
                source.write_bytes(content)
                obj = rdata.read_rda(source)
                frame = obj["approval"]
                if len(frame) != 140:
                    raise ValueError("Unexpected Cavari row count")
                content = frame.to_csv(index=False).encode("utf-8")
        digest = hashlib.sha256(content).hexdigest()
        if digest != CSV_HASHES[key]:
            if key == "wooldridge":
                raise ValueError("Exact archived CSV hash mismatch")
            print("Note: Cavari CSV formatting differs from archive; upstream Git blob verified. Check numerical values and package versions.")
        for folder in sorted((ROOT/"benchmarks").iterdir()):
            if not folder.is_dir():
                continue
            target = folder/"data"/f"{key}_approval.csv"
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(content)
            print(f"{target.relative_to(ROOT)}: {digest}")

if __name__ == "__main__":
    main()
