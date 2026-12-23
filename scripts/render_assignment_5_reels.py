"""Assemble verified replays at 30, 10 or 5 fps, one output frame per input frame."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import tempfile

SETS = {
    10: [("orfd1", "乡间窄路"), ("orfd2", "乡间土路"), ("orfd3", "林地小路")],
    30: [("urban", "城市快速路"), ("passing", "阴天车流"), ("jq264", "高速缓弯"),
         ("coach", "傍晚客车并行"), ("jq249", "高速跟车"), ("jq309", "驶入隧道"), ("jq267", "隧道出口逆光")],
    5: [("dj12304", "夜间灯控路口"), ("dj13708", "城市车流与行人"),
        ("dj16722", "雨天跟车"), ("dj14948", "夜市人车混行")],
}


def probe(path):
    record = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames",
        "-of", "json", str(path)]))["streams"][0]
    if (record["width"], record["height"]) != (1280, 720):
        raise ValueError(f"Unexpected frame size in {path}")
    return int(record["nb_read_frames"]), Fraction(record["avg_frame_rate"])


def render(folder, rate):
    command = ["ffmpeg", "-v", "error", "-nostdin", "-n"]
    total = 0
    metadata = [";FFMETADATA1", "title=2DUPS · 国内道路感知"]
    parts = SETS[rate]
    filters = []
    for i, (sid, title) in enumerate(parts):
        clip = folder / sid / "perception.mp4"
        count, fps = probe(clip)
        info = json.loads((clip.parent / "summary.json").read_text())
        if (info["failed_frames"] or info["frames"] != count or abs(float(fps)-rate) > .04
                or info["sample_id"] != sid or info.get("twin") not in ("medium", "large")):
            raise ValueError(f"Invalid clip {clip}")
        command.extend(["-i", str(clip)])
        filters.append(f"[{i}:v]settb=1/{rate},setpts=N,setsar=1[v{i}]")
        metadata.extend(["[CHAPTER]", f"TIMEBASE=1/{rate}", f"START={total}",
                         f"END={total + count}", "title=" + title])
        total += count
    filters.append("".join(f"[v{i}]" for i in range(len(parts))) +
                   f"concat=n={len(parts)}:v=1:a=0,settb=1/{rate},setpts=N[out]")
    target = folder / {30:"国内道路_30帧.mp4", 5:"夜间与雨天_原速5帧.mp4",
                       10:"非结构化道路_10帧回放.mp4"}[rate]
    with tempfile.TemporaryDirectory() as tmp:
        chapters = Path(tmp) / "chapters.txt"
        chapters.write_text("\n".join(metadata) + "\n")
        subprocess.run(command + [
            "-f", "ffmetadata", "-i", str(chapters), "-filter_complex", ";".join(filters),
            "-map", "[out]", "-map_metadata", str(len(parts)), "-map_chapters", str(len(parts)),
            "-an", "-c:v", "libx264", "-crf", "17", "-preset", "fast", "-g", str(rate*2),
            "-r", str(rate), "-fps_mode", "cfr", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(target)], check=True)
    if probe(target) != (total, rate):
        raise ValueError(f"Frame or rate mismatch in {target}")
    print(target, total, "frames")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--terrain", action="store_true", help="Assemble the three 10 Hz ORFD replays")
    args = ap.parse_args()
    for rate in ((10,) if args.terrain else (30,5)):
        render(args.folder, rate)
