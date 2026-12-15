"""Proxy (960x540 gray) + per-frame validity masks (Gyroflow key border) for a segment.
usage: prep.py SEG.mov WORKDIR"""
import sys, subprocess, numpy as np, cv2
src, out = sys.argv[1], sys.argv[2]
W, H = 960, 540
g = subprocess.run(["ffmpeg", "-v", "error", "-i", src, "-vf", f"scale={W}:{H}:flags=area,format=gray", "-f", "rawvideo", "-"], capture_output=True).stdout
P = np.frombuffer(g, np.uint8).reshape(-1, H, W)
b = subprocess.run(["ffmpeg", "-v", "error", "-i", src, "-vf", f"scale={W}:{H}:flags=neighbor,format=yuv444p10le", "-f", "rawvideo", "-"], capture_output=True).stdout
A = np.frombuffer(b, np.uint16).reshape(-1, 3, H, W)
key = (np.abs(A[:, 0].astype(np.int16) - 942) < 60) & (np.abs(A[:, 1].astype(np.int16) - 962) < 40) & (np.abs(A[:, 2].astype(np.int16) - 962) < 40)
edge = np.zeros((H, W), bool); e = int(0.3 * H); edge[:e] = edge[-e:] = True; edge[:, :e] = edge[:, -e:] = True
def border_key(k):   # key regions connected to the frame border (gyro borders can reach past the 30% band on fast swings)
    n, lab = cv2.connectedComponents(k.astype(np.uint8), connectivity=8)
    if n <= 1: return k
    keep = np.zeros(n, bool); keep[np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))] = True; keep[0] = False
    return keep[lab] | (k & edge)
valid = np.stack([~cv2.dilate(border_key(k).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) for k in key])
np.save(f"{out}/proxy.npy", P); np.save(f"{out}/valid.npy", valid)
print("frames", len(P), "mean border (key) %", round(100 * (1 - valid.mean()), 2), "max %", round(100 * (1 - valid.reshape(len(valid), -1).mean(1)).max(), 2))
