"""Estimate similarity transform (scale/rotation/shift) between a clip frame and its camera-original frame.
usage: geom_check.py CLIP ORIG FRAME [ORIG_FRAME]"""
import sys, subprocess, numpy as np, cv2
def grab(p, n):
    b = subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-vf", f"select=eq(n\,{n}),scale=1920:1080,format=gray", "-frames:v", "1", "-f", "rawvideo", "-"], capture_output=True).stdout
    return cv2.createCLAHE(3.0, (8, 8)).apply(np.frombuffer(b, np.uint8).reshape(1080, 1920))
n = int(sys.argv[3]); m = int(sys.argv[4]) if len(sys.argv) > 4 else n
a, b = grab(sys.argv[1], n), grab(sys.argv[2], m)
sift = cv2.SIFT_create(4000)
ka, da = sift.detectAndCompute(a, None); kb, db = sift.detectAndCompute(b, None)
mt = cv2.BFMatcher().knnMatch(da, db, k=2)
good = [x for x, y in mt if x.distance < 0.75 * y.distance]
pa = np.float32([ka[g.queryIdx].pt for g in good]); pb = np.float32([kb[g.trainIdx].pt for g in good])
M, inl = cv2.estimateAffinePartial2D(pb, pa, method=cv2.RANSAC, ransacReprojThreshold=3)
s = np.hypot(M[0, 0], M[1, 0]); ang = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
print(f"matches {len(good)} inliers {int(inl.sum())}  orig->clip scale {s:.4f} rot {ang:.2f}deg shift ({M[0,2]:.1f},{M[1,2]:.1f}) px@1080p")
