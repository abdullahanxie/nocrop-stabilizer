"""Run many shots through stab_shot.py from a JSON shot list.

usage:
  batch.py SHOTS.json cpu            gyro + analysis + real-pixel fill, shot after shot
  batch.py SHOTS.json gpu            inpainting + preview, as soon as each shot's fill is done
  batch.py SHOTS.json gpu --final    4K finals (after you have checked the previews)
  options: --only=NAME,NAME          run only these shots

Run the cpu and gpu workers in two terminals at the same time: the gpu worker waits for each shot's fill.
See shots.example.json for the format.
"""
import json, os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

if len(sys.argv) < 3 or sys.argv[2] not in ("cpu", "gpu"):
    print(__doc__); sys.exit(0)
SHOTS = json.load(open(sys.argv[1], encoding="utf-8"))["shots"]
role = sys.argv[2]; final = "--final" in sys.argv
only = next((x.split("=", 1)[1].split(",") for x in sys.argv if x.startswith("--only=")), None)
if only: SHOTS = [s for s in SHOTS if s["name"] in only]
WORK = config.WORK; os.makedirs(WORK, exist_ok=True)
log = open(f"{WORK}/batch_{role}{'_final' if final else ''}.log", "a", encoding="utf-8")


def say(m):
    log.write(f"{time.strftime('%H:%M:%S')} {m}\n"); log.flush(); print(m, flush=True)


for s in SHOTS:
    name = s["name"]
    if role == "gpu":
        while not os.path.exists(f"{WORK}/{name}/fill1080/done") and not os.path.exists(f"{WORK}/{name}/FAILED"): time.sleep(30)
        if os.path.exists(f"{WORK}/{name}/FAILED"): say(f"{name}: skipped (cpu stage failed)"); continue
    say(f"{name}: start {role}")
    args = [sys.executable, os.path.join(config.TOOLS, "stab_shot.py"), name, s["source"], s["original"], s["cuts"],
            "--wb", str(s.get("background_weight", 1.0))]
    args += ["--upto-fill"] if role == "cpu" else (["--final"] if final else [])
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode:
        say(f"{name}: FAILED in {role}: {(r.stdout + r.stderr)[-500:]}")
        if role == "cpu": os.makedirs(f"{WORK}/{name}", exist_ok=True); open(f"{WORK}/{name}/FAILED", "w").write("see pipeline.log")
    else:
        say(f"{name}: {role} done")
say(f"{role} worker finished")
