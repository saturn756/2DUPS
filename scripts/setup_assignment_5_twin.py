"""Fetch only the pinned TwinLiteNet+ source, license and released checkpoints."""
import yaml
from prepare_assignment_5 import ROOT, fetch


def main():
    config = yaml.safe_load((ROOT / "configs/assignment_5_twin.yaml").read_text())
    base = "https://raw.githubusercontent.com/chequanghuy/TwinLiteNetPlus/" + config["source"]
    folder = ROOT / config["root"]
    for path, digest in config["files"].items():
        fetch(f"{base}/{path}", folder / path, digest)
    for row in config["variants"].values():
        url = f"https://drive.usercontent.google.com/download?id={row['id']}&export=download&confirm=t"
        fetch(url, folder / row["file"], row["sha256"])
    print("TwinLiteNet+ source and both checkpoints verified")


if __name__ == "__main__":
    main()
