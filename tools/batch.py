"""Overnight batch: all 25 timeline cuts from the user's list, previews only (finals after approval).
Two workers so CPU and GPU both stay busy:
  cpu: gyro render + analysis + real-pixel fill   (stab_shot.py --upto-fill)
  gpu: ProPainter edge fill + preview            (stab_shot.py, runs once the shot's real-pixel fill is done)
usage: batch.py cpu|gpu
"""
import os, subprocess, sys, time
ROOT = "D:/stab_work"
SK = "F:/abdullah data/skardu/SKARDU/CLIP"; DA = "F:/abdullah data/skardu/data/CLIP"; NF = "F:/New folder"
SHOTS = [  # name, source used for stabilising (full-frame, graded), camera original (gyro), timeline cuts (s)
    ("C0416", f"{NF}/V1-0060_C0416.mov", f"{SK}/C0416.MP4", "0-3.36"),        # timeline uses D:/RE copy (pre-cropped 1.17x)
    ("C0415", f"{NF}/V1-0059_C0415.mov", f"{SK}/C0415.MP4", "0-3.84"),        # timeline uses D:/RE copy (pre-cropped 1.37x)
    ("C0422", "D:/RE/V1-0063_C0422.mov", f"{SK}/C0422.MP4", "0-5.36"),
    ("C0423", "D:/RE/V1-0064_C0423.mov", f"{SK}/C0423.MP4", "0-2.88"),
    ("C0435", f"{NF}/V1-0079_C0435.mov", f"{SK}/C0435.MP4", "2.72-9.44,11.96-36.04"),
    ("C0438", f"{NF}/V1-0083_C0438.mov", f"{SK}/C0438.MP4", "2.44-40.08"),
    ("C0445", "D:/RE/a/V1-0087_C0445.mov", f"{SK}/C0445.MP4", "11.72-47.1"),
    ("C0471", f"{NF}/V1-0103_C0471.mov", f"{SK}/C0471.MP4", "0-11.94"),       # timeline uses D:/RE/last copy (pre-cropped 1.27x)
    ("C0476", f"{NF}/V1-0108_C0476.mov", f"{SK}/C0476.MP4", "1.32-12.18"),
    ("C0477", f"{NF}/V1-0109_C0477.mov", f"{SK}/C0477.MP4", "0-7.46"),
    ("C0480", f"{NF}/V1-0112_C0480.mov", f"{SK}/C0480.MP4", "0.44-19.86"),
    ("C0482", f"{NF}/V1-0113_C0482.mov", f"{SK}/C0482.MP4", "0-10.78"),
    ("C0484", f"{NF}/V1-0115_C0484.mov", f"{SK}/C0484.MP4", "0.92-6.14"),
    ("C0486", f"{NF}/V1-0116_C0486.mov", f"{SK}/C0486.MP4", "7.62-12.94"),
    ("C0487", f"{NF}/V1-0117_C0487.mov", f"{SK}/C0487.MP4", "14.84-20.3,25.84-28.8"),
    ("C0489", f"{NF}/V1-0119_C0489.mov", f"{SK}/C0489.MP4", "0-7.2"),
    ("C0490", f"{NF}/V1-0120_C0490.mov", f"{SK}/C0490.MP4", "0-5.28"),
    ("C0491", f"{NF}/V1-0121_C0491.mov", f"{DA}/C0491.MP4", "3.06-69.34"),
    ("C0492", f"{NF}/V1-0122_C0492.mov", f"{DA}/C0492.MP4", "0-18.62"),
    ("C0493", f"{NF}/V1-0123_C0493.mov", f"{DA}/C0493.MP4", "27.6-35.2"),
    ("C0495", f"{NF}/V1-0125_C0495.mov", f"{DA}/C0495.MP4", "12.9-19.48"),
    ("C0496", f"{NF}/V1-0126_C0496.mov", f"{DA}/C0496.MP4", "0-45.36,49.52-56.44"),
]
SELFIE = {"C0435", "C0438", "C0445", "C0480", "C0482", "C0484", "C0487", "C0491", "C0492", "C0496"}  # camera held at arm's length, face in frame
role = sys.argv[1]
log = open(f"{ROOT}/batch_{role}.log", "a", encoding="utf-8")
def say(m):
    log.write(f"{time.strftime('%H:%M:%S')} {m}\n"); log.flush(); print(m, flush=True)
for name, src, mp4, cuts in SHOTS:
    if role == "gpu":
        if os.path.exists(f"D:/stabilized/previews/{name}_compare_original_vs_stabilized.mp4"):
            continue
        while not os.path.exists(f"{ROOT}/{name}/fill1080/done"):
            if os.path.exists(f"{ROOT}/{name}/FAILED"): break
            time.sleep(30)
        if os.path.exists(f"{ROOT}/{name}/FAILED"):
            say(f"{name}: skipped (cpu stage failed)"); continue
    say(f"{name}: start {role}")
    args = [sys.executable, "-I", f"{ROOT}/tools/stab_shot.py", name, src, mp4, cuts, "--wb", "0.7" if name in SELFIE else "1.0"] + (["--upto-fill"] if role == "cpu" else [])
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode:
        say(f"{name}: FAILED in {role}: {(r.stdout + r.stderr)[-600:]}")
        if role == "cpu": open(f"{ROOT}/{name}/FAILED", "w").write("see pipeline.log")
    else:
        say(f"{name}: {role} done")
say(f"{role} worker finished")
