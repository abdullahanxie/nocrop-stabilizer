"""Redo the real-pixel fill (tone-harmonised version) for every shot the GPU hasn't processed yet, staying ahead of
the GPU queue; then the already-previewed C0438/C0445. The gpu workers wait for fill1080/done, so this is safe."""
import os, shutil, subprocess, sys, time
ROOT = "D:/stab_work"
src = open(f"{ROOT}/tools/batch.py", encoding="utf-8").read()
ns = {}; exec(src.split("role = sys.argv[1]")[0], ns)
shots = {s[0]: s for s in ns["SHOTS"]}
ORDER = ["C0471", "C0476", "C0477", "C0480", "C0482", "C0484", "C0486", "C0487", "C0489", "C0490", "C0491", "C0492",
         "C0493", "C0495", "C0496", "C0416", "C0415", "C0422", "C0423", "C0435", "C0438", "C0445"]
log = open(f"{ROOT}/batch_rerun.log", "a", encoding="utf-8")
def say(m): log.write(f"{time.strftime('%H:%M:%S')} {m}\n"); log.flush()
gpu_log = lambda: open(f"{ROOT}/batch_gpu.log", encoding="utf-8").read()
for name in ORDER:
    if name in ("C0438", "C0445"):
        while f"{name}: gpu done" not in gpu_log() and f"{name}: FAILED in gpu" not in gpu_log():
            time.sleep(30)
    elif f"{name}: start gpu" in gpu_log():
        say(f"{name}: refill skipped (gpu already started)"); continue
    shutil.rmtree(f"{ROOT}/{name}/fill1080", ignore_errors=True)
    for f in os.listdir("D:/stabilized/previews"):
        if f.startswith(name + "_"): os.remove(f"D:/stabilized/previews/{f}")
    nm, s, mp4, cuts = shots[name]
    r = subprocess.run([sys.executable, "-I", f"{ROOT}/tools/stab_shot.py", nm, s, mp4, cuts, "--wb",
                        "0.7" if name in ns["SELFIE"] else "1.0", "--upto-fill"], capture_output=True, text=True)
    say(f"{name}: refill {'done' if r.returncode == 0 else 'FAILED: ' + (r.stdout + r.stderr)[-300:]}")
say("refill finished")
