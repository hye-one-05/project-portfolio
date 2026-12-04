"""Download the two official UCI inputs and verify the archived SHA-256 values."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
URL = (
    "https://archive.ics.uci.edu/static/public/759/"
    "glioma%2Bgrading%2Bclinical%2Band%2Bmutation%2Bfeatures%2Bdataset.zip"
)


def main():
    expected = json.loads(Path(__file__).with_name("uci_checksums.json").read_text(encoding="utf-8"))
    destination = ROOT / "data/raw"
    pending = []
    for name, checksum in expected.items():
        target = destination / name
        if target.exists():
            if sha256(target.read_bytes()).hexdigest() != checksum:
                raise ValueError(f"Existing input differs from the archived input: {target}")
            print(f"Verified existing input: {name}")
        else:
            pending.append(name)
    if not pending:
        return

    request = Request(URL, headers={"User-Agent": "Glioma-XAI-Analysis/1.0"})
    with urlopen(request, timeout=60) as response:
        archive_bytes = response.read()
    verified = {}
    with ZipFile(BytesIO(archive_bytes)) as archive:
        for name in pending:
            matches = [item for item in archive.infolist()
                       if not item.is_dir() and Path(item.filename).name == name]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one official CSV named {name}")
            content = archive.read(matches[0])
            if sha256(content).hexdigest() != expected[name]:
                raise ValueError(f"Downloaded input differs from the archived SHA-256: {name}")
            verified[name] = content
    destination.mkdir(parents=True, exist_ok=True)
    for name, content in verified.items():
        with (destination / name).open("xb") as output:
            output.write(content)
        print(f"Downloaded and verified: {name}")


if __name__ == "__main__":
    main()
