"""Find where a (graded / trimmed) clip starts inside its camera original by structural frame matching.
usage: match_offset.py CLIP ORIGINAL   -> prints offset_frames, offset_ms, score"""
import sys, subprocess, numpy as np, cv2
W, H = 160, 90
def frames(p, maxn=None):
    cmd = ["ffmpeg", "-v", "error", "-i", p, "-vf", f"scale={W}:{H}:flags=area,format=gray", "-f", "rawvideo", "-"]
    if maxn: cmd[3:3] = []
    b = subprocess.run(cmd, capture_output=True).stdout
    f = np.frombuffer(b, np.uint8).reshape(-1, H, W).astype(np.float32)
    out = []
    for x in f:
        g = cv2.Laplacian(cv2.GaussianBlur(x, (0, 0), 1.0), cv2.CV_32F)
        g = (g - g.mean()) / (g.std() + 1e-6); out.append(g.ravel())
    return np.array(out)
a, b = frames(sys.argv[1]), frames(sys.argv[2])
n = min(len(a), 25)          # match the first second of the clip
best = (-1, 0)
for lag in range(0, len(b) - n + 1):
    s = np.mean(np.sum(a[:n] * b[lag:lag + n], 1) / a.shape[1])
    if s > best[0]: best = (s, lag)
s, lag = best
# verify at the clip end too
m = min(len(a), len(b) - lag)
tail = np.mean(np.sum(a[m - 10:m] * b[lag + m - 10:lag + m], 1) / a.shape[1])
print(f"offset_frames={lag} clip_frames={len(a)} orig_frames={len(b)} score_head={s:.3f} score_tail={tail:.3f}")
