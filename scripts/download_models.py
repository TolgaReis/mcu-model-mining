"""Download models listed in data/manifest.csv into data/raw/."""
import csv
import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifest.csv"
RAW_DIR = ROOT / "data" / "raw"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            target = RAW_DIR / f"{row['name']}.tflite"
            if not target.exists():
                print(f"downloading {row['name']} ...")
                urllib.request.urlretrieve(row["url"], target)
            digest = sha256_of(target)
            expected = row["sha256"].strip()
            if expected and digest != expected:
                print(f"MISMATCH {row['name']}: {digest}")
            else:
                print(f"ok {row['name']} {target.stat().st_size} bytes sha256={digest}")


if __name__ == "__main__":
    main()