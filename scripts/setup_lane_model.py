"""Install pinned Polar R-CNN source and DLA34 weights under checkpoints/."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zipfile

import yaml

COMMIT = "7cc0c094ebd187992ab475d93baf4a4469ffdddc"
ARCHIVE_URL = f"https://codeload.github.com/ShqWW/PolarRCNN/zip/{COMMIT}"
WEIGHT_BASE = "https://github.com/ShqWW/PolarRCNN/releases/download/v0.0"
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "checkpoints" / "m3_segmentation"
SOURCE = CACHE / "PolarRCNN" / COMMIT


def download(url: str, target: Path, expected_size: int | None = None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    attempts = 0
    while True:
        start = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": "2DUPS-assignment4/1.0"}
        if start:
            headers["Range"] = f"bytes={start}-"
        request = Request(url, headers=headers)
        try:
            with urlopen(request, timeout=180) as response:
                status = getattr(response, "status", response.getcode())
                content_range = response.headers.get("Content-Range", "")
                if start and (status != 206 or not content_range.startswith(f"bytes {start}-")):
                    part.unlink(missing_ok=True)
                    start = 0
                    continue
                mode = "ab" if start else "wb"
                with part.open(mode) as out:
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        out.write(block)
                if expected_size is None or part.stat().st_size == expected_size:
                    part.replace(target)
                    return
                if part.stat().st_size > expected_size:
                    part.unlink(missing_ok=True)
                    raise RuntimeError(f"download larger than expected: {target.name}")
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            attempts += 1
            if attempts >= 5:
                raise RuntimeError(
                    f"Could not finish {target.name}. Partial download remains at {part}") from exc
            time.sleep(min(2 ** attempts, 20))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def install_source() -> None:
    marker = SOURCE / ".2dups-source-commit"
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == COMMIT:
        return
    archive = CACHE / f"polarrcnn-{COMMIT}.zip"
    download(ARCHIVE_URL, archive)
    if not zipfile.is_zipfile(archive):
        raise RuntimeError(f"Downloaded source archive is incomplete: {archive}")
    temp_root = SOURCE.with_name(SOURCE.name + ".tmp")
    if temp_root.exists():
        import shutil
        shutil.rmtree(temp_root)
    temp_root.mkdir(parents=True)
    allowed = {".py", ".md", ".txt", ".yaml", ".yml", ".css"}
    with zipfile.ZipFile(archive) as zf:
        corrupt = zf.testzip()
        if corrupt:
            raise RuntimeError(f"Corrupt file in source archive: {corrupt}")
        members = [n for n in zf.namelist()
                   if n.count("/") > 1 and not n.endswith("/")
                   and Path(n).suffix.lower() in allowed
                   and "__pycache__" not in Path(n).parts]
        if not members:
            raise RuntimeError("Source archive has no Python files")
        top = members[0].split("/", 1)[0] + "/"
        for name in members:
            if not name.startswith(top):
                continue
            relative = Path(name[len(top):])
            if relative.is_absolute() or ".." in relative.parts:
                raise RuntimeError(f"Unsafe source archive path: {name}")
            dest = temp_root / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(name))
    (temp_root / ".2dups-source-commit").write_text(COMMIT + "\n", encoding="utf-8")
    if SOURCE.exists():
        import shutil
        shutil.rmtree(SOURCE)
    temp_root.rename(SOURCE)


def install_nms_free_shim() -> None:
    package = CACHE / "nmsfree_shim" / "FastNMS"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "fastnms.py").write_text(
        "def nms(*args, **kwargs):\n"
        "    raise RuntimeError('FastNMS was called in a configured NMS-free run')\n",
        encoding="utf-8")


def install_weight(dataset: str) -> None:
    filename = "m3_segmentation_llamas.yaml" if dataset == "llamas" else "m3_segmentation.yaml"
    config = yaml.safe_load((ROOT / "configs" / filename).read_text(encoding="utf-8"))
    model = config["params"]["model"]
    target = ROOT / model["checkpoint"]
    size = model["checkpoint_size"]
    if not target.is_file() or target.stat().st_size != size:
        download(f"{WEIGHT_BASE}/{target.name}", target, expected_size=size)
    digest = sha256(target)
    if digest != model["checkpoint_sha256"]:
        raise RuntimeError(f"SHA-256 mismatch for {target.name}")
    target.with_suffix(".pth.sha256").write_text(
        f"{digest}  {target.name}\n", encoding="utf-8")
    print(f"Polar R-CNN checkpoint {target}")
    print(f"Weight SHA-256 {digest}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("culane", "llamas"), default="culane")
    parser.add_argument("--source-only", action="store_true",
                        help="download the pinned source and NMS-free shim without weights")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    install_source()
    install_nms_free_shim()
    if not args.source_only:
        install_weight(args.dataset)
    print(f"Polar R-CNN source {SOURCE}")


if __name__ == "__main__":
    main()
