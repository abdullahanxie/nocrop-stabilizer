"""Top/bottom comparison (original above, stabilised below, each 1920x1080) for finished previews.
usage: compare_vstack.py [SHOT ...]   (default: every shot with a preview)"""
import os, re, subprocess, sys
ROOT, PREV = "D:/stab_work", "D:/stabilized/previews"
src = open(f"{ROOT}/tools/batch.py", encoding="utf-8").read()
ns = {}; exec(src.split("role = sys.argv[1]")[0], ns); shots = {s[0]: s for s in ns["SHOTS"]}
names = sys.argv[1:] or sorted(f.split("_")[0] for f in os.listdir(PREV) if f.endswith("_stabilized_preview_1080p.mp4"))
FONT = "C\:/Windows/Fonts/arialbd.ttf"
lab = "x=30:y=30:fontsize=46:fontcolor=white:box=1:boxcolor=black@0.55"
for n in names:
    out = f"{PREV}/{n}_compare_top_bottom.mp4"
    prev = f"{PREV}/{n}_stabilized_preview_1080p.mp4"
    if not os.path.exists(prev): continue
    m = re.findall(r"@ ([\d.]+); stabilising frames (\d+)-(\d+)", open(f"{ROOT}/{n}/pipeline.log", encoding="utf-8").read())
    fps, a0, a1 = float(m[-1][0]), int(m[-1][1]), int(m[-1][2])
    srcf = shots[n][1]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a0 / fps:.6f}", "-i", srcf, "-i", prev, "-filter_complex",
                    f"[0:v]trim=end_frame={a1 - a0 + 1},setpts=PTS-STARTPTS,scale=1920:1080:flags=lanczos,drawtext=fontfile='{FONT}':text='ORIGINAL':{lab}[a];"
                    f"[1:v]drawtext=fontfile='{FONT}':text='STABILIZED':{lab}[b];[a][b]vstack",
                    "-map", "1:a?", "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "copy",
                    "-movflags", "+faststart", out], check=True)
    print("made", out, flush=True)
