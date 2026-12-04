"""Downloads the online (OVD) external-test clips listed in planned_sources.csv.

For every row with a URL this fetches only the annotated time range with
yt-dlp, re-encodes it to H.264 yuv420p (mirrored when `mirror` is 1, so the
cow walks left to right as in all training footage), and extracts every frame
as PNG. The yt-dlp and ffmpeg settings match the ones used to build the test
set.

Annotations refer to frame indices of the clip as it was cut. Online sources
can be re-encoded or removed by their host, so the script reports any clip
that yields fewer frames than the `n_frames` annotated in it; do not use such
a clip with the released annotations.

Requires yt-dlp (pip) and ffmpeg (system package).

Typical usage example:

    python data/download_ovd.py --out-dir data/ovd
    python data/download_ovd.py --dry-run
"""

import argparse
import csv
import pathlib
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
SOURCES_CSV = HERE / "planned_sources.csv"
FORMAT_SELECTOR = "bv*[vcodec^=avc1]+ba[ext=m4a]/bv*+ba/b"
CRF = 20


def safe_name(source_key: str) -> str:
    """Turns a source key such as p9::OTHER::online_1 into a file stem."""
    return source_key.replace("::", "__").replace(" ", "_")


def run(cmd: list[str], dry_run: bool) -> None:
    """Prints and (unless dry_run) executes a command."""
    print("  $", " ".join(cmd))
    if not dry_run:
        subprocess.run(cmd, check=True)


def fetch_clip(row: dict, out_dir: pathlib.Path, dry_run: bool) -> pathlib.Path:
    """Downloads and normalizes one clip; returns the finished mp4 path."""
    video = out_dir / "videos" / f"{safe_name(row['source_key'])}.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw = pathlib.Path(tmp) / "clip.mp4"
        run(["yt-dlp", "--no-playlist",
             "--download-sections", f"*{row['start']}-{row['end']}",
             "--force-keyframes-at-cuts", "-f", FORMAT_SELECTOR,
             "--merge-output-format", "mp4", "-o", str(raw), row["url"]],
            dry_run)
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw)]
        if row["mirror"] == "1":
            cmd += ["-vf", "hflip"]
        cmd += ["-c:v", "libx264", "-crf", str(CRF), "-preset", "veryfast",
                "-pix_fmt", "yuv420p", "-an", str(video)]
        run(cmd, dry_run)
    return video


def extract_frames(video: pathlib.Path, frame_dir: pathlib.Path,
                   dry_run: bool) -> int:
    """Writes every frame as frame_000000.png, ...; returns the count."""
    if frame_dir.exists() and not dry_run:
        shutil.rmtree(frame_dir)
    frame_dir.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-loglevel", "error", "-i", str(video),
         "-start_number", "0", str(frame_dir / "frame_%06d.png")], dry_run)
    return len(list(frame_dir.glob("*.png")))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=pathlib.Path, default=HERE / "ovd")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the commands without running them")
    args = ap.parse_args()

    with open(SOURCES_CSV, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["set"] == "test_ovd"]
    ready = [r for r in rows if r["url"] and r["start"]]
    print(f"{len(ready)} of {len(rows)} OVD sources have a URL and time range")

    mismatched = []
    for row in ready:
        print(row["source_key"])
        video = fetch_clip(row, args.out_dir, args.dry_run)
        frame_dir = args.out_dir / "frames" / safe_name(row["source_key"])
        n = extract_frames(video, frame_dir, args.dry_run)
        if not args.dry_run and n < int(row["n_frames"]):
            mismatched.append((row["source_key"], n, row["n_frames"]))

    for key, got, want in mismatched:
        print(f"MISMATCH {key}: {got} frames extracted, "
              f"annotations cover {want}", file=sys.stderr)
    sys.exit(1 if mismatched else 0)


if __name__ == "__main__":
    main()
