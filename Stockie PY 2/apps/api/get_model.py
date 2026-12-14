"""Optional one-time download for local headline classification."""

import hashlib
from pathlib import Path

import httpx

REV = "8f269abebfdd9009d7d9b5e96af7e5c6bfe50b20"
URL = f"https://huggingface.co/Xenova/finbert/resolve/{REV}/"
ROOT = Path(__file__).resolve().parent / "models" / REV
SHA = "56cd19c7068ca5670c326816845bb7d7edda508b68a228697a1460d0e821ce76"


def install():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "tokenizer.json", "onnx/model_quantized.onnx"):
        path = ROOT / Path(name).name
        with httpx.stream("GET", URL + name, timeout=60, follow_redirects=True) as r:
            if not r.is_success:
                raise RuntimeError(f"Download failed for {name} ({r.status_code})")
            temp = path.with_suffix(".part")
            with temp.open("wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        if (
            name.endswith("onnx")
            and hashlib.sha256(temp.read_bytes()).hexdigest() != SHA
        ):
            raise ValueError("Unexpected model checksum")
        temp.replace(path)
        print(path.name, path.stat().st_size)


if __name__ == "__main__":
    install()
