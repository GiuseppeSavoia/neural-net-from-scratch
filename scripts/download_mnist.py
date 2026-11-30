"""Download the original MNIST IDX files and verify their SHA-256 hashes.

Usage:
    python scripts/download_mnist.py [--data-dir data]

Files are kept gzipped; nn/data.py reads them directly. Files that already exist
and pass the hash check are not downloaded again.
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

MIRRORS = [
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
]

# SHA-256 of the gzipped files. Their MD5 match the values published by torchvision.
FILES = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name: str, expected: str, data_dir: Path) -> None:
    target = data_dir / name
    if target.exists() and sha256(target) == expected:
        print(f"ok        {name}")
        return
    tmp = target.with_suffix(target.suffix + ".part")
    for mirror in MIRRORS:
        try:
            urllib.request.urlretrieve(mirror + name, tmp)
        except OSError as e:
            print(f"failed    {name} from {mirror}: {e}", file=sys.stderr)
            continue
        if sha256(tmp) == expected:
            tmp.replace(target)
            print(f"download  {name}")
            return
        print(f"bad hash  {name} from {mirror}", file=sys.stderr)
    tmp.unlink(missing_ok=True)
    raise SystemExit(f"could not download a valid copy of {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        download(name, expected, args.data_dir)


if __name__ == "__main__":
    main()
