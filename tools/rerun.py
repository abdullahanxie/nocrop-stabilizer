"""Redo shots that ran before the latest fixes (fringe, strip sizing) or failed.
usage: rerun.py cpu   -> now: reset + real-pixel fill (--upto-fill)
       rerun.py gpu   -> after the main gpu worker finishes: AI fill + preview"""
import os, shutil, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = "D:/stab_work"
REDO = ["C0416", "C0415", "C0422", "C0423", "C0435", "C0438", "C0445"]
log = open(f"{ROOT}/batch_rerun.log", "a", encoding="utf-8")
def say(m):
    log.write(f"{time.strftime('%H:%M:%S')} {m}\n"); log.flush()
def finished(role):
    try: return f"{role} worker finished" in open(f"{ROOT}/batch_{role}.log", encoding="utf-8").read()
    except FileNotFoundError: return False
role = sys.argv[1]
while not finished("cpu") or (role == "gpu" and not (finished("gpu") and finished("rerun_cpu") and "refill finished" in open(f"{ROOT}/batch_rerun.log", encoding="utf-8").read())):
    time.sleep(60)
src = open(f"{ROOT}/tools/batch.py", encoding="utf-8").read()
ns = {}; exec(src.split("role = sys.argv[1]")[0], ns)        # SHOTS and SELFIE without running the worker
shots = {s[0]: s for s in ns["SHOTS"]}
for name in REDO:
    nm, srcf, mp4, cuts = shots[name]
    if role == "cpu":
        shutil.rmtree(f"{ROOT}/{name}/fill1080", ignore_errors=True)
        for f in os.listdir("D:/stabilized/previews"):
            if f.startswith(name + "_"): os.remove(f"D:/stabilized/previews/{f}")
        try: os.remove(f"{ROOT}/{name}/FAILED")
        except FileNotFoundError: pass
    say(f"{name}: rerun {role} start")
    r = subprocess.run([sys.executable, "-I", f"{ROOT}/tools/stab_shot.py", nm, srcf, mp4, cuts, "--wb",
                        "0.7" if name in ns["SELFIE"] else "1.0"] + (["--upto-fill"] if role == "cpu" else []), capture_output=True, text=True)
    say(f"{name}: rerun {role} {'done' if r.returncode == 0 else 'FAILED: ' + (r.stdout + r.stderr)[-400:]}")
say(f"rerun {role} finished")
if role == "cpu": open(f"{ROOT}/batch_rerun_cpu.log", "a").write("rerun_cpu worker finished\n")
