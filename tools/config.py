"""Paths and external tools. Every value can be overridden with an environment variable."""
import os, sys

TOOLS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TOOLS)


def _env(name, default):
    return os.environ.get(name) or default


WORK = _env("STAB_WORK", os.path.join(ROOT, "work"))                     # per-shot working data
PREV_DIR = _env("STAB_PREV", os.path.join(ROOT, "output", "previews"))  # 1080p previews + comparisons
FINAL_DIR = _env("STAB_FINAL", os.path.join(ROOT, "output", "final"))   # 4K ProRes deliverables
PRESET = _env("STAB_PRESET", os.path.join(ROOT, "presets", "nocrop_magenta.gyroflow"))
SEG_MODEL = _env("STAB_SEG_MODEL", os.path.join(ROOT, "models", "selfie_segmenter.tflite"))

GYROFLOW = _env("GYROFLOW", "gyroflow")                                        # Gyroflow CLI (1.6+)
PROPAINTER_DIR = _env("PROPAINTER_DIR", os.path.join(ROOT, "third_party", "ProPainter"))
PROPAINTER_PYTHON = _env("PROPAINTER_PYTHON", sys.executable)                  # Python env with PyTorch + CUDA


def _default_font():
    for f in ("C:/Windows/Fonts/arialbd.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(f):
            return f
    return ""


FONT = _env("STAB_FONT", _default_font())                                       # label font for the comparison video


def ffmpeg_font(path=FONT):
    """Font path escaped for ffmpeg's drawtext filter."""
    return path.replace("\\", "/").replace(":", "\\:")
