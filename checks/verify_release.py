"""Compare the Git checkout with the numerical archive and archived hashes."""
import hashlib
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def verify_manifest(directory):
    manifest = directory / "SHA256SUMS"
    seen = set()
    for line in manifest.read_text(encoding="utf8").splitlines():
        digest, name = line.split("  ", 1)
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or path in seen or path == manifest:
            raise ValueError(f"Invalid manifest entry: {name}")
        seen.add(path)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch: {path}")
    if not seen:
        raise ValueError(f"Empty manifest: {manifest}")
    print(f"{manifest.relative_to(ROOT)}: {len(seen)} hashes matched")


def verify_zip(filename, folder, expected):
    with zipfile.ZipFile(ROOT / filename) as archive:
        names = archive.namelist()
        if len(names) != expected or len(set(names)) != expected:
            raise ValueError(f"Unexpected member list in {filename}")
        base = ROOT / folder
        for name in names:
            path = (base / name).resolve()
            if not path.is_relative_to(base) or not path.is_file():
                raise ValueError(f"Invalid archive path: {name}")
            if archive.read(name) != path.read_bytes():
                raise ValueError(f"Archive mismatch: {name}")
    print(f"{filename}: {expected} files identical to {folder}/")


if __name__ == "__main__":
    for base in (ROOT, ROOT / "reproduction", ROOT / "reproduction/baseline"):
        verify_manifest(base)
    verify_zip("reproduction.zip", "reproduction", 101)
