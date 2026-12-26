"""Download the PhiUSIIL Phishing URL Dataset (UCI Machine Learning Repository #967).

Licence: CC BY 4.0. Citation: Prasad, A. & Chandra, S. (2024). PhiUSIIL: A diverse
security profile empowered phishing URL detection framework based on similarity
index and incremental learning. Computers & Security, 136, 103545.
https://doi.org/10.1016/j.cose.2023.103545

Usage:  python tools/download_dataset.py
"""

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
CSV = "PhiUSIIL_Phishing_URL_Dataset.csv"
DATA = Path(__file__).resolve().parent.parent / "data"


def main():
    DATA.mkdir(exist_ok=True)
    target = DATA / CSV
    if target.exists():
        print(f"Already downloaded: {target}")
        return
    print(f"Downloading {URL} ...")
    request = urllib.request.Request(URL, headers={"User-Agent": "urlguard-dataset-download/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = response.read()
    print(f"  {len(payload) / 1e6:.1f} MB, SHA-256 {hashlib.sha256(payload).hexdigest()}")
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        # Extract only the expected file, by name: never trust paths inside an archive.
        with z.open(CSV) as src:
            target.write_bytes(src.read())
    print(f"Saved {target} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
