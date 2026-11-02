"""Residual L1 camera path on top of the gyro stabilisation. usage: path.py WORKDIR [bound_frac=0.03]"""
import sys, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0].rsplit("\\", 1)[0])
from l1path import l1_path
work = sys.argv[1]; bf = float(sys.argv[2]) if len(sys.argv) > 2 else 0.03
wbv = float(sys.argv[3]) if len(sys.argv) > 3 else 0.7   # background weight (rest: subject)
zoom = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0  # constant output zoom (1.03 = 3%)
m = np.load(f"{work}/motion2.npz"); db, df = m["db"], m["df"]
PW, PH = 960, 540
wb = np.array([wbv, wbv, .9, .9])
traj = wb * np.cumsum(db, 0) + (1 - wb) * np.cumsum(df, 0)
B = [bf * PW, bf * PH, np.deg2rad(1.5), np.log(1.01)]
p = np.stack([l1_path(traj[:, i], B[i]) for i in range(4)], 1)
corr = p - traj
corr[:, 3] += np.log(zoom)
np.save(f"{work}/corr.npy", corr)
dc = np.diff(corr, axis=0, prepend=corr[:1])
j0 = np.abs(np.diff(db[:, :2], axis=0)).mean(0); j1 = np.abs(np.diff((db + dc)[:, :2], axis=0)).mean(0)
f0 = np.abs(np.diff(df[:, :2], axis=0)).mean(0); f1 = np.abs(np.diff((df + dc)[:, :2], axis=0)).mean(0)
print(f"after gyro: bg jitter {j0.round(2)} -> {j1.round(2)} ; subject jitter {f0.round(2)} -> {f1.round(2)} ; max extra shift % {(np.abs(corr[:, :2]).max(0) / [PW, PH] * 100).round(1)}")
