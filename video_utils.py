"""Video helpers for the video pipeline: frame sampling, layout detection, slide segmentation, audio and transcription.

The functions here do no model calls, so they can be tested on synthetic frames. Frames are decoded by the ffmpeg binary that ships with
`imageio-ffmpeg` (no system install needed) and read as raw pixels from a pipe: one sequential pass over a file is much faster than seeking
with OpenCV, and works on files that a cloud sync folder only provides on demand.

Coordinates: boxes are (x0, y0, x1, y1) in the pixels of the frame they refer to; `Layout` keeps them as fractions of the frame so that the
same layout applies to thumbnails and to full-resolution frames.
"""
from __future__ import annotations

import json
import re
import logging
import subprocess
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ── tunable constants ────────────────────────────────────────────────────────────────────────
THUMB_W, THUMB_H = 320, 180       # size of the sampled grey thumbnails
CV_VERSION = 2                    # raise when layout or segmentation changes: cached layouts, slides and pages are redone
SAMPLE_FPS = 1.0                  # thumbnails per second of video
PIX_DIFF = 18                     # grey-level difference that counts as a changed pixel (after blur)
STABLE_FRAC = 0.004               # two samples whose changed share is below this are "the same picture" (laser dot, cursor, noise)
CUT_FRAC = 0.02                   # a changed share above this between stable pictures is a real change (new slide, build, or cut)
BUILD_KEEP = 0.88                 # a change that keeps this share of the old slide's own edges only adds to it: a build step
BUILD_INK = 0.30                  # ... and changes under this share of the old ink in place (another table in the same layout: 0.5 and more)
DECISIONS: Optional[list] = None  # set to a list to record the build decisions (time, keep_old, keep_new, ink) for tuning
SAME_SLIDE = 0.92                 # two slide pictures whose edges agree to this degree are the same slide (a revisit)
MIN_SLIDE_SECONDS = 2.0           # a picture shown for less than this is a transition, not a slide
DYNAMIC_SECONDS = 8.0             # a slide area that never settles for this long (an embedded video) still gives one page
KEY_FRAMES = 3                    # at most this many frames are kept from a video or animation playing on a slide
KEY_DIFF = 6.0                    # ... and only frames that differ from each other by this mean grey level


# ── ffmpeg ───────────────────────────────────────────────────────────────────────────────────
def ffmpeg_exe() -> str:
    """Path of the ffmpeg binary bundled with imageio-ffmpeg."""
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def probe(video: Path) -> Dict[str, float]:
    """Duration (seconds), width and height of a video, read from ffmpeg's banner."""
    import re
    out = subprocess.run([ffmpeg_exe(), '-hide_banner', '-i', str(video)], capture_output=True, text=True,
                         encoding='utf-8', errors='replace').stderr
    dur = re.search(r'Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)', out)
    size = re.search(r'Video:.*?(\d{3,5})x(\d{3,5})', out)
    if not dur or not size:
        raise RuntimeError(f"ffmpeg could not read {video.name}")
    h, m, s = dur.groups()
    return {'duration': int(h) * 3600 + int(m) * 60 + float(s), 'width': int(size.group(1)), 'height': int(size.group(2))}


def sample_frames(video: Path, fps: float = SAMPLE_FPS, size: Tuple[int, int] = (THUMB_W, THUMB_H)) -> Tuple[np.ndarray, np.ndarray]:
    """Decode the whole video once and return (thumbnails, times): grey uint8 frames of `size` taken `fps` times a second.

    Damaged packets in the recording only make ffmpeg print warnings; the frames still come out, so its messages are discarded."""
    w, h = size
    cmd = [ffmpeg_exe(), '-hide_banner', '-loglevel', 'fatal', '-i', str(video), '-an',
           '-vf', f'fps={fps},scale={w}:{h}:flags=area,format=gray', '-f', 'rawvideo', 'pipe:1']
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    frame_bytes = w * h
    frames = []
    while True:
        buf = proc.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        frames.append(np.frombuffer(buf, np.uint8).reshape(h, w))
    proc.wait()
    if not frames:
        raise RuntimeError(f"no frames decoded from {video.name}")
    thumbs = np.stack(frames)
    times = (np.arange(len(thumbs)) + 0.5) / fps
    return thumbs, times


def _decode_at(video: Path, t: float, preroll: float, width: Optional[int]) -> Optional[np.ndarray]:
    vf = ['-vf', f'scale={width}:-2'] if width else []
    start = max(0.0, t - preroll)
    cmd = [ffmpeg_exe(), '-hide_banner', '-loglevel', 'fatal', '-ss', f'{start:.3f}', '-i', str(video), '-ss', f'{t - start:.3f}',
           '-frames:v', '1', *vf, '-f', 'image2pipe', '-vcodec', 'png', 'pipe:1']
    out = subprocess.run(cmd, capture_output=True).stdout
    if not out:
        return None
    import cv2
    img = cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_COLOR)
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def grey_share(img: np.ndarray) -> float:
    """Share of the picture that is the flat mid grey a decoder shows where a frame's reference picture is missing."""
    g = img.mean(axis=2) if img.ndim == 3 else img
    flat = np.abs(g.astype(np.int16) - 128) < 6
    return float(flat.mean())


def grab_frame(video: Path, t: float, width: Optional[int] = None) -> Optional[np.ndarray]:
    """One RGB frame at time t. `width` scales it down. None when nothing could be decoded.

    These recordings have long gaps between key frames and some damaged packets: a frame decoded straight after a seek can come out as
    flat grey because its reference pictures were never decoded. The frame is decoded again with a longer run-up when that happens."""
    img = None
    for preroll in (0.0, 30.0, 90.0):
        img = _decode_at(video, t, preroll, width)
        if img is not None and grey_share(img) < 0.25:
            return img
    return img


def grab_median(video: Path, times: List[float]) -> Optional[np.ndarray]:
    """The per-pixel median of the frames at `times`: anything that moves between them (a laser dot, the cursor) disappears."""
    frames = [f for f in (grab_frame(video, t) for t in times) if f is not None]
    if not frames:
        return None
    shape = frames[0].shape
    frames = [f for f in frames if f.shape == shape]
    return frames[0] if len(frames) == 1 else np.median(np.stack(frames), axis=0).astype(np.uint8)


def extract_audio(video: Path, wav: Path) -> Path:
    """16 kHz mono WAV of the video's sound, as the speech recogniser expects."""
    wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-y', '-i', str(video), '-vn', '-ac', '1', '-ar', '16000',
           '-c:a', 'pcm_s16le', str(wav)]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if res.returncode != 0 or not wav.exists():
        raise RuntimeError(f"audio extraction failed: {res.stderr[-300:]}")
    return wav


# ── layout ───────────────────────────────────────────────────────────────────────────────────
@dataclass
class Layout:
    """Where the slide and the speaker inset are, as fractions (x0, y0, x1, y1) of the frame. pip is None when there is no inset."""
    slide: Tuple[float, float, float, float]
    pip: Optional[Tuple[float, float, float, float]] = None
    pip_overlaps_slide: bool = False
    source: str = 'cv'

    def px(self, box, w: int, h: int) -> Tuple[int, int, int, int]:
        x0, y0, x1, y1 = box
        return int(round(x0 * w)), int(round(y0 * h)), int(round(x1 * w)), int(round(y1 * h))

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_json(d: Dict[str, Any]) -> 'Layout':
        return Layout(slide=tuple(d['slide']), pip=tuple(d['pip']) if d.get('pip') else None,
                      pip_overlaps_slide=bool(d.get('pip_overlaps_slide')), source=d.get('source', 'cv'))


def _blur(frames: np.ndarray) -> np.ndarray:
    import cv2
    if frames.ndim == 2:
        return cv2.GaussianBlur(frames, (5, 5), 0)
    return np.stack([cv2.GaussianBlur(f, (5, 5), 0) for f in frames])


def _largest_box(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    import cv2
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, _ = stats[i]
    return int(x), int(y), int(x + w), int(y + h)


def _edges(img: np.ndarray, lo: int = 40, hi: int = 120) -> np.ndarray:
    import cv2
    return cv2.Canny(cv2.GaussianBlur(img, (3, 3), 0), lo, hi) > 0


def persistent_edges(thumbs: np.ndarray, rounds: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """The lines of the recording's own frame (the borders of the slide area and of the speaker inset, the conference banner),
    and for every sample the share of them it shows.

    A camera shot of the stage hides that frame, so its share is low; a frame in the slide-and-inset layout shows it. The lines are
    first taken from all samples, then again from the samples that show them, which removes what the camera shots added."""
    import cv2
    n = len(thumbs)
    sub = np.arange(0, n, max(1, n // 400))
    sub_edges = np.stack([_edges(thumbs[i]) for i in sub])
    all_edges = None
    lines = sub_edges.mean(axis=0) >= 0.5
    share = np.ones(n)
    for _ in range(rounds):
        if lines.sum() < 20:
            break
        if all_edges is None:
            all_edges = [cv2.dilate(_edges(f).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0 for f in thumbs]
        share = np.array([e[lines].mean() for e in all_edges])
        keep = share[sub] >= 0.9
        if keep.sum() < 10:
            break
        lines = sub_edges[keep].mean(axis=0) >= 0.7
    return lines, share


def layout_frames(share: np.ndarray, lines: np.ndarray, threshold: float = 0.9) -> np.ndarray:
    """True for samples in the slide layout. When the recording has hardly any frame lines (a slide shown full screen with a small
    inset) every sample counts, and camera shots are left to the slide segmentation, which finds no stable slide in them."""
    if lines.sum() < 60:
        return np.ones(len(share), bool)
    return share >= threshold


def detect_pip(thumbs: np.ndarray, is_layout: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Where the speaker moves: the block of pixels that changes in most consecutive layout samples (a talking head), in thumbnail pixels.
    Slide changes are rare, so the 75th percentile of the frame-to-frame change is high only where something moves all the time."""
    import cv2
    idx = np.flatnonzero(is_layout[1:] & is_layout[:-1])
    if len(idx) < 20:
        return None
    idx = idx[:: max(1, len(idx) // 1500)]
    b = _blur(thumbs).astype(np.int16)
    motion = np.percentile(np.abs(b[idx + 1] - b[idx]), 75, axis=0)
    thr = max(3.0, 0.3 * float(np.percentile(motion, 99.9)))
    mask = cv2.morphologyEx((motion > thr).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    box = _largest_box(mask)
    if box is None:
        return None
    h, w = motion.shape
    x0, y0, x1, y1 = box
    if (x1 - x0) * (y1 - y0) < 0.002 * w * h:
        return None
    return box


def _line_near(lines: np.ndarray, axis: int, pos: int, span: Tuple[int, int], direction: int, reach: int,
               min_cover: float = 0.4) -> Optional[int]:
    """The first frame line at or beyond `pos`, moving in `direction`, that runs along at least `min_cover` of `span`.
    axis 1 = a vertical line (a column), axis 0 = a horizontal line (a row)."""
    a, b = span
    if b <= a:
        return None
    limit = lines.shape[1] if axis == 1 else lines.shape[0]
    for k in range(reach + 1):
        i = pos + direction * k
        if i < 0 or i >= limit:
            return None
        seg = lines[a:b, i] if axis == 1 else lines[i, a:b]
        # a line may be one pixel off along its length
        if axis == 1:
            seg = lines[a:b, max(0, i - 1):i + 2].any(axis=1)
        else:
            seg = lines[max(0, i - 1):i + 2, a:b].any(axis=0)
        if seg.mean() >= min_cover:
            return i
    return None


def snap_box(box: Tuple[int, int, int, int], lines: np.ndarray, inward: int, outward: int) -> Tuple[int, int, int, int]:
    """Move each side of `box` to the nearest frame line (searching `inward` pixels in and `outward` pixels out). A side with no line
    stays, or goes to the edge of the frame when that is within reach."""
    h, w = lines.shape
    x0, y0, x1, y1 = box
    res = []
    for side, (axis, pos, span, out_dir, edge) in enumerate([
            (1, x0, (y0, y1), -1, 0), (0, y0, (x0, x1), -1, 0), (1, x1 - 1, (y0, y1), 1, w), (0, y1 - 1, (x0, x1), 1, h)]):
        start = pos - out_dir * inward
        found = _line_near(lines, axis, start, span, out_dir, inward + outward)
        if found is not None:
            res.append(found + (1 if out_dir > 0 else 0))
        elif abs(edge - pos) <= outward:
            res.append(edge)
        else:
            res.append(pos if out_dir < 0 else pos + 1)
    nx0, ny0, nx1, ny1 = res
    if nx1 - nx0 < 0.5 * (x1 - x0) or ny1 - ny0 < 0.5 * (y1 - y0):
        return box
    return nx0, ny0, nx1, ny1


def grow_to_frame(box: Tuple[int, int, int, int], lines: np.ndarray, reach: int, min_cover: float = 0.85) -> Tuple[int, int, int, int]:
    """Move each side of an inset box out to the outermost frame line within `reach` that runs along nearly all of that side. Lines in
    the camera picture (a picture on the wall behind the speaker) can stop the first snap short of the inset's real border."""
    h, w = lines.shape
    x0, y0, x1, y1 = box
    def cover(axis, i, a, b):
        if b <= a:
            return 0.0
        seg = lines[a:b, max(0, i - 1):i + 2].any(axis=1) if axis == 1 else lines[max(0, i - 1):i + 2, a:b].any(axis=0)
        return float(seg.mean())
    nx0 = min([i for i in range(max(0, x0 - reach), x0 + 1) if cover(1, i, y0, y1) >= min_cover] or [x0])
    ny0 = min([i for i in range(max(0, y0 - reach), y0 + 1) if cover(0, i, x0, x1) >= min_cover] or [y0])
    nx1 = max([i + 1 for i in range(x1 - 1, min(w, x1 + reach)) if cover(1, i, y0, y1) >= min_cover] or [x1])
    ny1 = max([i + 1 for i in range(y1 - 1, min(h, y1 + reach)) if cover(0, i, x0, x1) >= min_cover] or [y1])
    return nx0, ny0, nx1, ny1


def detect_slide_box(thumbs: np.ndarray, is_layout: np.ndarray, pip: Optional[Tuple[int, int, int, int]],
                     lines: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """The slide area in thumbnail pixels: the largest block whose picture varies across the layout samples (slides change there),
    leaving out the speaker inset, snapped to the slide's border lines."""
    import cv2
    idx = np.flatnonzero(is_layout)
    if len(idx) < 5:
        return None
    idx = idx[:: max(1, len(idx) // 400)]
    sd = thumbs[idx].astype(np.float32).std(axis=0)
    h, w = sd.shape
    mask = sd > max(4.0, 0.35 * float(np.percentile(sd, 95)))
    if pip is not None:
        x0, y0, x1, y1 = pip
        mask[max(0, y0 - 4):y1 + 4, max(0, x0 - 4):x1 + 4] = False
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    box = _largest_box(mask)
    if box is None or (box[2] - box[0]) * (box[3] - box[1]) < 0.03 * w * h:
        return None
    snapped = snap_box(box, lines, inward=int(0.04 * w), outward=int(0.08 * w))
    # a box that is still small after snapping (a recording whose slides change little at their edges) is grown to the frame lines
    # around it
    if (snapped[2] - snapped[0]) * (snapped[3] - snapped[1]) < 0.2 * w * h:
        framed = enclosing_frame(box, lines, pip)
        if framed is not None:
            return framed
    return snapped


def enclosing_frame(box: Tuple[int, int, int, int], lines: np.ndarray, pip: Optional[Tuple[int, int, int, int]] = None,
                    min_cover: float = 0.6) -> Optional[Tuple[int, int, int, int]]:
    """The tightest rectangle of frame lines around `box`: on each side, the nearest line outside the box that runs along most of
    that side. The search on a side stops at the frame edge (then the edge is the border) and never crosses into the speaker inset.
    None when the result is not a plausible slide (it must hold the box and be at least a fifth of the frame)."""
    h, w = lines.shape
    x0, y0, x1, y1 = box
    L = lines.copy()
    if pip is not None:
        px0, py0, px1, py1 = pip
        L[max(0, py0 - 2):py1 + 2, max(0, px0 - 2):px1 + 2] = False

    def cover_col(x, a, b):
        return float(L[a:b, max(0, x - 1):x + 2].any(axis=1).mean()) if b > a else 0.0

    def cover_row(y, a, b):
        return float(L[max(0, y - 1):y + 2, a:b].any(axis=0).mean()) if b > a else 0.0
    # iterate: the sides found so far bound the span along which the other sides are measured
    left, top, right, bottom = x0, y0, x1, y1
    for _ in range(3):
        nl = next((x for x in range(left, -1, -1) if cover_col(x, top, bottom) >= min_cover), 0)
        nr = next((x for x in range(right - 1, w) if cover_col(x, top, bottom) >= min_cover), w - 1) + 1
        nt = next((y for y in range(top, -1, -1) if cover_row(y, nl, nr) >= min_cover), 0)
        nb = next((y for y in range(bottom - 1, h) if cover_row(y, nl, nr) >= min_cover), h - 1) + 1
        if (nl, nt, nr, nb) == (left, top, right, bottom):
            break
        left, top, right, bottom = nl, nt, nr, nb
    if (right - left) * (bottom - top) < 0.2 * w * h:
        return None
    if pip is not None and boxes_overlap(pip, (left, top, right, bottom)) and not boxes_overlap(pip, box):
        return None
    return left, top, right, bottom


def boxes_overlap(a, b) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def fit_aspect(box: Tuple[int, int, int, int], thumbs: np.ndarray, is_layout: np.ndarray, w: int, h: int,
               aspects: Tuple[float, ...] = (16 / 9, 4 / 3)) -> Tuple[int, int, int, int]:
    """Slides are 16:9 or 4:3. A detected box that is clearly wider than that has lost a strip without lines (often the slide's own
    banner at the top): it is made taller, on the side where the picture has the stronger edge at the new border."""
    import cv2
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    ratio = (bw * (thumbs.shape[2] / w)) / max(1, bh * (thumbs.shape[1] / h))
    target = min(aspects, key=lambda a: abs(a - ratio))
    if ratio <= target * 1.03:
        return box
    need = int(round(bw / target)) - bh
    idx = np.flatnonzero(is_layout)[:: max(1, int(is_layout.sum() // 50))]
    med = np.median(thumbs[idx], axis=0).astype(np.float32)
    gy = np.abs(cv2.Sobel(med, cv2.CV_32F, 0, 1, ksize=3))

    def strength(row):
        return float(gy[row, x0:x1].mean()) if 0 <= row < h else -1.0
    options = []
    for up in range(0, need + 1):
        down = need - up
        ny0, ny1 = y0 - up, y1 + down
        if ny0 < 0 or ny1 > h:
            continue
        options.append((strength(ny0) + strength(ny1 - 1), ny0, ny1))
    if not options:
        return box
    _, ny0, ny1 = max(options)
    return x0, ny0, x1, ny1


def detect_layout(thumbs: np.ndarray) -> Tuple[Optional[Layout], np.ndarray]:
    """Find the slide area and the speaker inset. Returns (layout or None, per-sample layout flags)."""
    lines, share = persistent_edges(thumbs)
    is_layout = layout_frames(share, lines)
    h, w = thumbs.shape[1:]
    pip = detect_pip(thumbs, is_layout)
    if pip is not None:
        pip = snap_box(pip, lines, inward=2, outward=int(0.12 * w))
    slide = detect_slide_box(thumbs, is_layout, pip, lines)
    if slide is None:
        return None, is_layout
    slide = fit_aspect(slide, thumbs, is_layout, w, h)
    frac = lambda b: (b[0] / w, b[1] / h, b[2] / w, b[3] / h)
    overlap = pip is not None and boxes_overlap(pip, slide)
    if overlap:
        # on a full-screen slide the only frame lines are the inset's own, so the outermost one is its border
        pip = grow_to_frame(pip, lines, int(0.12 * w))
    layout = Layout(slide=frac(slide), pip=frac(pip) if pip else None, pip_overlaps_slide=overlap)
    # The inset's own border is the surest sign of the layout: a camera shot replaces the whole frame, while a title slide that hides the
    # slide area's usual frame lines still sits beside the inset. Its share is either near 0 or near 1.
    if pip is not None and not overlap:
        band = border_band(Layout(slide=layout.pip), w, h, lines)
        if band.sum() >= 40:
            is_layout = is_layout | (border_scores(thumbs, band) >= 0.8)
    elif overlap and lines.sum() >= 60:
        # a full-screen slide with the inset on top: the only frame lines are the inset's few, and a dark or busy slide (a photo) hides
        # some of them. A camera shot hides nearly all, so a lower share still tells the two apart.
        is_layout = is_layout | (share >= 0.7)
    return layout, is_layout


# ── slide segmentation ───────────────────────────────────────────────────────────────────────
def crop_slide(thumbs: np.ndarray, layout: Layout) -> Tuple[np.ndarray, np.ndarray]:
    """The slide area of each thumbnail and a mask of its usable pixels (False where the speaker inset covers it)."""
    n, h, w = thumbs.shape
    x0, y0, x1, y1 = layout.px(layout.slide, w, h)
    crops = thumbs[:, y0:y1, x0:x1]
    usable = np.ones(crops.shape[1:], bool)
    if layout.pip is not None and layout.pip_overlaps_slide:
        px0, py0, px1, py1 = layout.px(layout.pip, w, h)
        pad = 3
        usable[max(0, py0 - y0 - pad):max(0, py1 - y0 + pad), max(0, px0 - x0 - pad):max(0, px1 - x0 + pad)] = False
    return crops, usable


def edge_map(img: np.ndarray) -> np.ndarray:
    """Boolean edges of a grey picture (Canny on a lightly blurred copy)."""
    import cv2
    return cv2.Canny(cv2.GaussianBlur(img, (3, 3), 0), 60, 150) > 0


def _dilate(mask: np.ndarray, k: int = 3) -> np.ndarray:
    import cv2
    return cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8)) > 0


def kept_share(old_edges: np.ndarray, new_edges: np.ndarray) -> float:
    """Share of `old_edges` that is still present (within a pixel) in `new_edges`. 1.0 when the old picture had no edges."""
    total = old_edges.sum()
    if total == 0:
        return 1.0
    return float((old_edges & _dilate(new_edges)).sum()) / float(total)


def edge_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric agreement of two edge maps (1.0 = the same picture)."""
    return min(kept_share(a, b), kept_share(b, a))


def ink_change(old_pic: np.ndarray, new_pic: np.ndarray, old_edges: np.ndarray, new_edges: np.ndarray,
               mask: Optional[np.ndarray] = None) -> float:
    """Share of the old picture's ink (the pixels around its edges) whose grey value changed in the new picture. A build step leaves the
    old content as it was (low), a new slide in the same layout (another table, another chart) changes the old text in place (high),
    even when the edges of the two still overlap a lot."""
    ink = _dilate(old_edges, 3)
    if mask is not None:
        ink &= mask
    total = ink.sum()
    if total == 0:
        return 0.0
    diff = np.abs(_blur(old_pic[None])[0].astype(np.int16) - _blur(new_pic[None])[0].astype(np.int16)) > PIX_DIFF
    return float((diff & ink).sum()) / float(total)


@dataclass
class SlideSegment:
    """One slide as shown in the video. `visits` are the (start, end) times it was on screen; the page image is taken at `final_times`."""
    index: int
    visits: List[Tuple[float, float]] = field(default_factory=list)
    final_times: List[float] = field(default_factory=list)
    builds: int = 0
    dynamic: bool = False
    key_times: List[float] = field(default_factory=list)   # frames of a video or animation playing on the slide

    @property
    def start(self) -> float:
        return self.visits[0][0]

    @property
    def end(self) -> float:
        return self.visits[-1][1]

    @property
    def shown_seconds(self) -> float:
        return sum(b - a for a, b in self.visits)

    def to_json(self) -> Dict[str, Any]:
        return {'index': self.index, 'visits': [list(v) for v in self.visits], 'final_times': self.final_times,
                'builds': self.builds, 'dynamic': self.dynamic, 'key_times': self.key_times}

    @staticmethod
    def from_json(d: Dict[str, Any]) -> 'SlideSegment':
        return SlideSegment(index=d['index'], visits=[tuple(v) for v in d['visits']], final_times=list(d['final_times']),
                            builds=d.get('builds', 0), dynamic=d.get('dynamic', False), key_times=list(d.get('key_times', [])))


def stable_runs(crops: np.ndarray, usable: np.ndarray, is_slide: np.ndarray) -> List[Tuple[int, int]]:
    """Runs [i, j) of consecutive slide-layout samples whose slide area does not change (beyond a laser dot or cursor)."""
    b = _blur(crops).astype(np.int16)
    area = float(usable.sum())
    runs, start = [], None
    for i in range(len(crops)):
        if not is_slide[i]:
            if start is not None:
                runs.append((start, i))
                start = None
            continue
        if start is None:
            start = i
            continue
        frac = float((np.abs(b[i] - b[i - 1]) > PIX_DIFF)[usable].sum()) / area
        if frac > STABLE_FRAC:
            runs.append((start, i))
            start = i
    if start is not None:
        runs.append((start, len(crops)))
    return runs


def segment_slides(crops: np.ndarray, usable: np.ndarray, times: np.ndarray, is_slide: np.ndarray,
                   fps: float = SAMPLE_FPS) -> List[SlideSegment]:
    """Turn the slide-area thumbnails into slides.

    Each stable run is one picture. A picture that only adds to the current slide (keeps its edges) is a build step: the slide goes on and
    its page image moves to the later picture. A picture that only removes from it (an overlay going away) also stays the same slide, with
    the fuller picture kept. A picture that matches an earlier slide is a revisit of that slide. Anything else starts a new slide.
    Short-lived pictures (transitions, fades) are skipped; a slide area that never settles (an embedded video) gives one page."""
    runs = stable_runs(crops, usable, is_slide)
    step = 1.0 / fps
    min_len = max(1, int(round(MIN_SLIDE_SECONDS * fps)))
    dyn_len = int(round(DYNAMIC_SECONDS * fps))

    # template edges: lines present in most slide pictures (the conference frame of every slide) are not content
    sample_idx = np.flatnonzero(is_slide)[:: max(1, int(is_slide.sum() // 300))]
    if len(sample_idx):
        template = np.mean([edge_map(crops[i]) for i in sample_idx], axis=0) > 0.6
    else:
        template = np.zeros(crops.shape[1:], bool)
    content = usable & ~_dilate(template, 3)

    pictures = []   # (start_idx, end_idx, edges, dynamic)
    i_prev_end = None
    pending_dynamic = None
    for (a, b) in runs:
        if b - a >= min_len:
            mid = list(range(max(a, b - 5), b))
            pic = np.median(crops[mid], axis=0).astype(np.uint8)
            pictures.append([a, b, edge_map(pic) & content, False, pic])
    # long unsettled stretches between pictures: one page each
    filled = np.zeros(len(crops), bool)
    for p in pictures:
        filled[p[0]:p[1]] = True
    i = 0
    while i < len(crops):
        if is_slide[i] and not filled[i]:
            j = i
            while j < len(crops) and is_slide[j] and not filled[j]:
                j += 1
            if j - i >= dyn_len:
                mid = (i + j) // 2
                pictures.append([i, j, edge_map(crops[mid]) & content, True, crops[mid]])
            i = j
        else:
            i += 1
    pictures.sort(key=lambda p: p[0])

    slides: List[SlideSegment] = []
    slide_edges: List[np.ndarray] = []
    slide_pics: List[np.ndarray] = []
    current = None
    for a, b, edges, dynamic, pic in pictures:
        t0, t1 = float(times[a] - step / 2), float(times[b - 1] + step / 2)
        final = [float(times[k]) for k in range(max(a, b - 3), b)]
        if dynamic:
            final = [float(times[(a + b) // 2])]
        if current is not None and not dynamic and not slides[current].dynamic:
            old = slide_edges[current]
            keep_old = kept_share(old, edges)           # the new picture keeps what was there: a build
            keep_new = kept_share(edges, old)           # the new picture is contained in the old: an overlay went away
            # edges that mostly agree are not enough: the old content must also be left as it was (same layout, other table: new slide)
            ink = ink_change(slide_pics[current], pic, old, edges, content) if keep_old >= BUILD_KEEP else                 ink_change(pic, slide_pics[current], edges, old, content)
            if DECISIONS is not None:
                DECISIONS.append((float(times[a]), round(keep_old, 3), round(keep_new, 3), round(ink, 3), slide_pics[current], pic))
            if (keep_old >= BUILD_KEEP or keep_new >= BUILD_KEEP) and ink < BUILD_INK:
                s = slides[current]
                s.visits[-1] = (s.visits[-1][0], t1) if abs(s.visits[-1][1] - t0) < 3 * step + 1 else s.visits[-1]
                if abs(s.visits[-1][1] - t1) > 1e-6:
                    s.visits.append((t0, t1))
                if keep_old >= BUILD_KEEP and edges.sum() > old.sum() * 1.02:
                    s.final_times = final
                    slide_edges[current] = edges
                    slide_pics[current] = pic
                    s.builds += 1
                continue
        # a revisit of an earlier slide?
        match = None
        if not dynamic:
            for k, e in enumerate(slide_edges):
                if k != current and not slides[k].dynamic and edge_similarity(e, edges) >= SAME_SLIDE                         and ink_change(slide_pics[k], pic, e, edges, content) < BUILD_INK:
                    match = k
                    break
        if match is not None:
            slides[match].visits.append((t0, t1))
            current = match
            continue
        seg = SlideSegment(index=len(slides), visits=[(t0, t1)], final_times=final, dynamic=dynamic)
        slides.append(seg)
        slide_edges.append(edges)
        slide_pics.append(pic)
        current = seg.index
    return merge_slides(slides, crops, times, content)


def _final_picture(seg: 'SlideSegment', crops: np.ndarray, times: np.ndarray) -> np.ndarray:
    idx = [int(np.argmin(np.abs(times - t))) for t in seg.final_times]
    return np.median(crops[idx], axis=0).astype(np.uint8)


def _join_visits(visits: List[Tuple[float, float]], gap: float = 3.0) -> List[Tuple[float, float]]:
    """Join visits that follow each other within `gap` seconds."""
    out: List[Tuple[float, float]] = []
    for a, b in visits:
        if out and a - out[-1][1] <= gap:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def merge_slides(slides: List['SlideSegment'], crops: np.ndarray, times: np.ndarray, content: np.ndarray) -> List['SlideSegment']:
    """Clean-up pass on the final pictures: slides whose final pictures are the same slide are merged (an animation or a short video
    on the slide can break one slide into several), and pictures with almost no content (a blank screen between talks) are dropped."""
    if not slides:
        return slides
    pics = [_final_picture(s, crops, times) for s in slides]
    edges = [edge_map(p) & content for p in pics]
    counts = np.array([e.sum() for e in edges], float)
    typical = float(np.median(counts)) if len(counts) else 0.0
    merged: List[SlideSegment] = []
    merged_edges: List[np.ndarray] = []
    merged_pics: List[np.ndarray] = []
    for s, e, c, pic in zip(slides, edges, counts, pics):
        if not s.dynamic and c < max(0.0005 * content.sum(), 0.12 * typical):
            continue
        target = None
        for k in range(len(merged) - 1, -1, -1):
            # a slide with a moving part (an embedded video or animation) is only merged with the slide right before it
            if (s.dynamic or merged[k].dynamic) and k != len(merged) - 1:
                continue
            # the slide just before needs a little less agreement than one further back
            need = SAME_SLIDE if k == len(merged) - 1 else 0.95
            if edge_similarity(merged_edges[k], e) >= need and (s.dynamic or merged[k].dynamic or
                                                                ink_change(merged_pics[k], pic, merged_edges[k], e, content) < BUILD_INK):
                target = k
                break
        if target is None:
            merged.append(s)
            merged_edges.append(e)
            merged_pics.append(pic)
            continue
        t = merged[target]
        t.visits = _join_visits(sorted(t.visits + s.visits))
        t.builds += s.builds
        # keep a still picture for the page where there is one
        if (t.dynamic and not s.dynamic) or (t.dynamic == s.dynamic and e.sum() > merged_edges[target].sum()):
            t.final_times, merged_edges[target], merged_pics[target] = s.final_times, e, pic
        t.dynamic = t.dynamic and s.dynamic
    for n, s in enumerate(merged):
        s.index = n
    return merged


def key_frames(slides: List['SlideSegment'], crops: np.ndarray, usable: np.ndarray, times: np.ndarray,
               min_moving: float = DYNAMIC_SECONDS, frames: int = KEY_FRAMES, diff: float = KEY_DIFF) -> None:
    """For a slide on which a video or an animation plays, the times of up to `frames` frames that show it at clearly different
    moments (set as `key_times`; the slide's page stays its still picture). A slide counts as playing when, for at least `min_moving`
    seconds in total, consecutive samples of its area differ although no new slide starts. Frames are picked by farthest-point
    selection over the moving samples, so they span what the video shows; frames closer than `diff` grey levels to a picked one
    are not picked."""
    for s in slides:
        idx = np.flatnonzero(np.any([(times >= a) & (times < b) for a, b in s.visits], axis=0)) if s.visits else np.array([], int)
        if len(idx) < 3:
            s.key_times = []
            continue
        import cv2
        blurred = np.stack([cv2.GaussianBlur(crops[i], (5, 5), 0) for i in idx]).astype(np.int16)
        changed = (np.abs(np.diff(blurred, axis=0)) > PIX_DIFF)[:, usable].mean(axis=1)
        moving = np.flatnonzero(changed > 0.01) + 1
        if len(moving) < max(min_moving, 0.25 * len(idx)) and not s.dynamic:
            s.key_times = []
            continue
        cand = idx[moving] if len(moving) else idx
        pics = crops[cand].astype(np.float32)
        # compare frames only where the picture moves (an embedded video is often a small part of the slide)
        region = usable & ((np.abs(np.diff(blurred, axis=0)) > PIX_DIFF).mean(axis=0) > 0.05)
        if region.sum() < 0.005 * usable.sum():
            region = usable
        picked = [len(cand) // 2]
        while len(picked) < frames:
            d = np.min([np.abs(pics - pics[k])[:, region].mean(axis=1) for k in picked], axis=0)
            far = int(np.argmax(d))
            if d[far] < diff:
                break
            picked.append(far)
        s.key_times = [float(times[cand[k]]) for k in sorted(picked)] if len(picked) > 1 else []


def border_band(layout: Layout, w: int, h: int, lines: np.ndarray, pad: int = 3) -> np.ndarray:
    """The frame lines on the border of the slide area (in thumbnail pixels)."""
    x0, y0, x1, y1 = layout.px(layout.slide, w, h)
    band = np.zeros((h, w), bool)
    band[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad] = True
    band[y0 + pad:y1 - pad, x0 + pad:x1 - pad] = False
    return lines & band


def border_scores(thumbs: np.ndarray, band: np.ndarray) -> np.ndarray:
    """Per sample: the share of the slide area's border lines it shows. Low when the recording switches to another layout
    (a title slide shown larger, a camera shot of the whole frame)."""
    import cv2
    if band.sum() < 20:
        return np.ones(len(thumbs))
    k = np.ones((3, 3), np.uint8)
    return np.array([(cv2.dilate(_edges(f).astype(np.uint8), k) > 0)[band].mean() for f in thumbs])


def find_rectangle(frame: np.ndarray, exclude: Optional[Tuple[int, int, int, int]] = None,
                   aspects: Tuple[float, ...] = (16 / 9, 4 / 3)) -> Optional[Tuple[int, int, int, int]]:
    """The largest slide-shaped rectangle in an RGB frame: two strong vertical and two strong horizontal edges, at least 40% of the
    frame apart, framing a 16:9 or 4:3 area. `exclude` (pixels) is a box to ignore (the speaker inset). None when there is no such shape."""
    import cv2
    g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), (3, 3), 0).astype(np.float32)
    h, w = g.shape
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    if exclude is not None:
        ex0, ey0, ex1, ey1 = exclude
        gx[max(0, ey0 - 4):ey1 + 4, max(0, ex0 - 4):ex1 + 4] = 0
        gy[max(0, ey0 - 4):ey1 + 4, max(0, ex0 - 4):ex1 + 4] = 0

    def peaks(profile, n=6, gap=8):
        order = np.argsort(profile)[::-1]
        chosen = []
        for i in order:
            if all(abs(int(i) - c) > gap for c in chosen):
                chosen.append(int(i))
            if len(chosen) == n:
                break
        return chosen
    best, best_area = None, 0
    cols = peaks(gx.mean(axis=0))
    rows = peaks(gy.mean(axis=1))
    for x0 in cols:
        for x1 in cols:
            if x1 - x0 < 0.4 * w:
                continue
            for y0 in rows:
                for y1 in rows:
                    if y1 - y0 < 0.4 * h:
                        continue
                    ratio = (x1 - x0) / float(y1 - y0)
                    if min(abs(ratio - a) / a for a in aspects) > 0.06:
                        continue
                    # the four sides must each be a real line along most of their length
                    sides = [gx[y0:y1, max(0, x0 - 1):x0 + 2].max(axis=1), gx[y0:y1, max(0, x1 - 1):x1 + 2].max(axis=1),
                             gy[max(0, y0 - 1):y0 + 2, x0:x1].max(axis=0), gy[max(0, y1 - 1):y1 + 2, x0:x1].max(axis=0)]
                    if min(float((sd > 40).mean()) for sd in sides) < 0.6:
                        continue
                    area = (x1 - x0) * (y1 - y0)
                    if area > best_area:
                        best, best_area = (x0, y0, x1 + 1, y1 + 1), area
    return best


# ── slide image ──────────────────────────────────────────────────────────────────────────────
def slide_image(frame: np.ndarray, layout: Layout):
    """Crop the slide out of a full-resolution RGB frame. Where the speaker inset covers the slide, it is painted over with the
    slide's own background colour (what is underneath cannot be recovered). Returns a PIL image."""
    from PIL import Image
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = layout.px(layout.slide, w, h)
    img = frame[y0:y1, x0:x1].copy()
    if layout.pip is not None and layout.pip_overlaps_slide:
        px0, py0, px1, py1 = layout.px(layout.pip, w, h)
        pad = max(2, int(0.004 * w))
        ax0, ay0 = max(0, px0 - x0 - pad), max(0, py0 - y0 - pad)
        ax1, ay1 = min(img.shape[1], px1 - x0 + pad), min(img.shape[0], py1 - y0 + pad)
        if ax1 > ax0 and ay1 > ay0:
            ring = np.concatenate([img[max(0, ay0 - 6):ay0, ax0:ax1].reshape(-1, 3), img[ay1:ay1 + 6, ax0:ax1].reshape(-1, 3),
                                   img[ay0:ay1, max(0, ax0 - 6):ax0].reshape(-1, 3), img[ay0:ay1, ax1:ax1 + 6].reshape(-1, 3)])
            colour = np.median(ring, axis=0) if len(ring) else np.array([255, 255, 255])
            img[ay0:ay1, ax0:ax1] = colour.astype(np.uint8)
    return Image.fromarray(img)


def dhash(img, size: int = 16) -> int:
    """Difference hash of a PIL image (used to name and compare slide images)."""
    g = np.asarray(img.convert('L').resize((size + 1, size)), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int(''.join('1' if b else '0' for b in bits), 2)


# ── transcription ────────────────────────────────────────────────────────────────────────────
def _read_wav(wav: Path) -> Tuple[np.ndarray, int]:
    import wave
    with wave.open(str(wav), 'rb') as w:
        rate, n = w.getframerate(), w.getnframes()
        data = np.frombuffer(w.readframes(n), np.int16)
    return data, rate


def detect_language(wav: Path, model_size: str = 'small', windows: int = 5, window_seconds: float = 30.0,
                    default: str = 'en', min_confidence: float = 0.6) -> Tuple[str, float]:
    """The language spoken in a recording: the recogniser's language probabilities for `windows` stretches of `window_seconds`
    spread over the middle of the audio (a title jingle or a silent opening says nothing), summed per language. Returns
    (language code, mean probability), or (`default`, probability) when no language reaches `min_confidence` or no stretch has speech."""
    from faster_whisper import WhisperModel
    import os
    audio, rate = _read_wav(wav)
    total = len(audio) / float(rate)
    model = WhisperModel(model_size, device='cpu', compute_type='int8', cpu_threads=max(1, (os.cpu_count() or 4) - 1))
    sums: Dict[str, float] = {}
    used = 0
    for k in range(windows):
        centre = total * (0.15 + 0.7 * (k + 0.5) / windows)
        lo = int(max(0.0, centre - window_seconds / 2) * rate)
        piece = audio[lo:lo + int(window_seconds * rate)].astype(np.float32) / 32768.0
        if len(piece) < rate * 5:
            continue
        try:
            _, _, probs = model.detect_language(audio=piece, vad_filter=True)
        except Exception:        # a stretch without speech: the voice filter leaves nothing to listen to
            continue
        used += 1
        for lang, p in probs:
            sums[lang] = sums.get(lang, 0.0) + float(p)
    if not used or not sums:
        return default, 0.0
    best = max(sums, key=sums.get)
    prob = sums[best] / used
    return (best, prob) if prob >= min_confidence else (default, prob)


def transcribe(wav: Path, model_size: str = 'small', initial_prompt: Optional[str] = None, language: Optional[str] = 'en',
               chunk_seconds: float = 180.0, overlap_seconds: float = 2.0,
               terms_for: Optional[Callable[[float, float], str]] = None) -> List[Dict[str, Any]]:
    """Speech to text with faster-whisper on the CPU. Returns segments [{start, end, text, words}] in seconds, where `words` is a list
    of [start, end, word, probability] (word time stamps, used to cut the speech at sentences, and the recogniser's confidence).

    The audio is recognised in chunks of `chunk_seconds`, for two reasons: the recogniser computes the spectrogram of everything it is
    given at once (a 90 minute session would need several GB of memory), and each chunk can be given its own vocabulary:
    `terms_for(start, end)` returns the terms on the slides shown in that stretch, which go into the prompt so the recogniser spells
    the drug codes, genes and names the speaker is talking about (as prompt text, not as hotwords: hotwords made it write whole lines
    in capitals). A stretch that still comes out broken is redone without the terms. The next chunk starts where the last kept segment ended, so no speech is recognised twice.
    The voice-activity filter skips silence and music, which also keeps the recogniser from inventing text in quiet stretches."""
    from faster_whisper import WhisperModel
    import os
    threads = max(1, (os.cpu_count() or 4) - 1)
    model = WhisperModel(model_size, device='cpu', compute_type='int8', cpu_threads=threads)
    audio, rate = _read_wav(wav)
    total = len(audio) / float(rate)
    out: List[Dict[str, Any]] = []
    start, logged, redone, began = 0.0, 0, 0, time.time()
    while start < total - 0.5:
        end = min(total, start + chunk_seconds)
        lo, hi = int(start * rate), int(min(total, end + overlap_seconds) * rate)
        piece = audio[lo:hi].astype(np.float32) / 32768.0
        terms = terms_for(start, end) if terms_for else ''
        base = initial_prompt or ''
        tail = ' '.join(s['text'] for s in out[-3:])

        def run(with_terms: bool) -> List[Dict[str, Any]]:
            # the vocabulary first, then the terms on the slides shown in this stretch, then the last words before the chunk (they keep
            # the style and the spelling going; the recogniser keeps the end of a long prompt, so the most local text goes last)
            label = 'Terms on the slides: ' if language == 'en' else ''     # the label is English text
            parts = [base] + ([f'{label}{terms}.'] if with_terms and terms else []) + ([tail[-300:]] if tail else [])
            prompt = ' '.join(p for p in parts if p)[-800:] or None
            segments, _ = model.transcribe(piece, language=language, vad_filter=True, beam_size=5, initial_prompt=prompt,
                                           condition_on_previous_text=False, word_timestamps=True)
            kept = []
            for seg in segments:
                a = start + seg.start
                if a >= end and end < total:
                    break
                text = seg.text.strip()
                if text:
                    words = [[round(start + w.start, 2), round(start + w.end, 2), w.word, round(float(w.probability), 3)]
                             for w in (seg.words or [])]
                    kept.append({'start': round(a, 2), 'end': round(start + seg.end, 2), 'text': text, 'words': words})
            return kept
        chunk = run(True)
        if terms and degraded(chunk):
            # slide words can push the recogniser into writing capitals or repeating them: redo the stretch without them
            logger.info(f"    {fmt_time(start)} to {fmt_time(end)} came out broken with the slide terms: recognised again without them")
            redone += 1
            chunk = run(False)
        out.extend(chunk)
        last_end = chunk[-1]['end'] if chunk else None
        # a segment that ran past the chunk end was kept whole: the next chunk starts after it
        start = max(end, last_end) if last_end is not None and last_end > end else end
        if int(start // 600) > logged:
            logged = int(start // 600)
            logger.info(f"    transcribed {int(start // 60)} of {int(total // 60)} min")
    took = time.time() - began
    logger.info(f"    {int(total // 60)} min of audio in {int(took // 60)} min ({took / max(total, 1):.2f} of real time), {redone} stretches redone")
    return out


def degraded(segments: List[Dict[str, Any]]) -> bool:
    """Whether recognised speech looks broken: a line of more than 20 letters that is mostly capitals (speech is not written so),
    or one word said three times in a row ("medicine medicine medicine", a slide's words repeated by the recogniser)."""
    for s in segments:
        letters = [c for c in s['text'] if c.isalpha()]
        if len(letters) > 20 and sum(c.isupper() for c in letters) > 0.6 * len(letters):
            return True
        if re.search(r'\b(\w{3,})\b(?:\W+\1\b){2}', s['text'], re.I):
            return True
    return False


_ABBREV = {'dr.', 'prof.', 'e.g.', 'i.e.', 'vs.', 'et', 'al.', 'fig.', 'no.', 'approx.', 'mr.', 'ms.', 'mrs.', 'st.'}


def sentences(segments: List[Dict[str, Any]], pause: float = 1.5, longest: float = 40.0) -> List[Dict[str, Any]]:
    """The transcript as sentences [{start, end, text}], from the word time stamps: a sentence ends at a full stop, question or
    exclamation mark, or at a pause of `pause` seconds. A sentence longer than `longest` seconds is cut at its longest pause.
    Segments without word times count as one sentence each."""
    out: List[Dict[str, Any]] = []
    cur: List[List[Any]] = []

    def flush():
        if not cur:
            return
        pieces = [cur]
        while any(p[-1][1] - p[0][0] > longest and len(p) > 1 for p in pieces):
            p = next(p for p in pieces if p[-1][1] - p[0][0] > longest and len(p) > 1)
            k = max(range(1, len(p)), key=lambda j: p[j][0] - p[j - 1][1])
            i = pieces.index(p)
            pieces[i:i + 1] = [p[:k], p[k:]]
        for p in pieces:
            text = ''.join(w[2] for w in p).strip()
            if text:
                out.append({'start': float(p[0][0]), 'end': float(p[-1][1]), 'text': text})
        cur.clear()

    for s in segments:
        words = s.get('words') or []
        if not words:
            flush()
            out.append({'start': float(s['start']), 'end': float(s['end']), 'text': s['text']})
            continue
        for w in words:
            if cur and w[0] - cur[-1][1] >= pause:
                flush()
            cur.append(w)
            token = w[2].strip().lower()
            if token[-1:] in '.?!' and token not in _ABBREV and not re.fullmatch(r'[a-z]\.', token):
                flush()
    flush()
    return out


_COMMON = set("""THE AND FOR WITH FROM THIS THAT ARE WAS WERE NOT BUT ALL ANY CAN HAS HAVE HAD OUR YOU ITS INTO OVER PER VS
NEW USE ONE TWO KEY END AIM WHY HOW WHAT WHO TOP LOW HIGH DAY DAYS NOTE TABLE FIGURE BASELINE SUMMARY RESULTS METHODS
CONCLUSION CONCLUSIONS BACKGROUND OBJECTIVE DESIGN STUDY PATIENTS TOTAL MEDIAN MEAN RATE DATA YES""".split())


def slide_terms(text: str, limit: int = 40) -> List[str]:
    """Technical terms on a slide, as vocabulary for the speech recogniser: drug and compound codes (ARV-806, PSMA-617, 177Lu),
    gene and protein names in capitals (KRAS, CAIX), drug names by their suffix, and cited author names ("Morello et al")."""
    words = []
    words += re.findall(r'\b(?=[A-Za-z0-9-]*\d)(?=[A-Za-z0-9-]*[A-Za-z])[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b', text)
    words += re.findall(r'\b[A-Z][A-Z]{2,9}\b', text)
    words += re.findall(r'\b[a-z]{3,}(?:mab|nib|tinib|parib|cept|rasib|tide|cel|stat|platin|taxel|rubicin)\b', text, re.I)
    words += re.findall(r'\b([A-Z][a-z]{2,})(?: [A-Z]{1,2})?,? et al', text)
    seen, out = set(), []
    for w in words:
        w = w.strip('-')
        if len(w) < 3 or w.upper() in _COMMON or re.fullmatch(r'\d+[a-z]{0,2}', w) or re.fullmatch(r'(19|20)\d\d', w):
            continue
        if w.lower() not in seen:
            seen.add(w.lower())
            out.append(w)
    return out[:limit]


def text_between(segments: List[Dict[str, Any]], t0: float, t1: float) -> str:
    """The transcript spoken between t0 and t1 (a segment counts where its middle falls)."""
    return ' '.join(s['text'] for s in segments if t0 <= (s['start'] + s['end']) / 2 < t1).strip()


def confidence(segments: List[Dict[str, Any]], t0: float, t1: float) -> Optional[float]:
    """How sure the speech recogniser was of the words spoken between t0 and t1: the mean probability it gave its words (0 to 1).
    Low values mean poor audio, a strong accent or crosstalk, so a note written from that stretch rests on a weak transcript.
    None when the transcript holds no word probabilities (made before they were recorded)."""
    probs = [w[3] for s in segments for w in (s.get('words') or []) if len(w) > 3 and t0 <= w[0] < t1]
    return round(float(np.mean(probs)), 2) if probs else None


def fmt_time(t: float) -> str:
    """Seconds as h:mm:ss, or m:ss under an hour."""
    t = int(max(0, t))
    h, m, s = t // 3600, (t % 3600) // 60, t % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def save_json(path: Path, data) -> None:
    """Write JSON through a temporary file, so an interrupted run never leaves a broken cache file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)
