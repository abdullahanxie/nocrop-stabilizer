"""Person masks for every frame (proxy res) via MediaPipe selfie segmenter -> masks.npy (uint8 0..255)."""
import subprocess, sys, numpy as np, cv2, mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

SRC, OUT, MODEL = sys.argv[1:4]
W, H = 960, 540
seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
    base_options=BaseOptions(model_asset_path=MODEL), output_confidence_masks=True,
    running_mode=vision.RunningMode.VIDEO))
cmd = ["ffmpeg", "-v", "error", "-i", SRC, "-vf", f"scale={W}:{H}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=W * H * 3 * 4)
masks, t = [], 0
while True:
    b = p.stdout.read(W * H * 3)
    if len(b) < W * H * 3:
        break
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.frombuffer(b, np.uint8).reshape(H, W, 3).copy())
    r = seg.segment_for_video(img, int(t * 40))
    m = r.confidence_masks[0].numpy_view()
    m = cv2.resize(m, (W, H))
    masks.append((np.clip(m, 0, 1) * 255).astype(np.uint8))
    t += 1
p.wait()
masks = np.stack(masks)
np.save(f"{OUT}/masks.npy", masks)
print("masks", masks.shape, "mean person coverage", round(float((masks > 127).mean()), 3))
