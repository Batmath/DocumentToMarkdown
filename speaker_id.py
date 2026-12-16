"""Who speaks when, from the voice: a local speaker-embedding model turns short windows of speech into voice prints, the prints are
grouped into speakers, and each transcript line gets a speaker label. The talk segmentation uses this to find where a presenter's own
speech begins and ends (a presenter talks for many minutes in one voice; the chair and the people asking questions speak briefly),
independently of when the title slide goes up.

The model is WeSpeaker ResNet34 (VoxCeleb), an ONNX file of 26 MB downloaded once from Hugging Face and run with onnxruntime on the CPU.
The audio never leaves the machine.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MODEL_REPO = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
MODEL_FILE = "voxceleb_resnet34_LM.onnx"
SR = 16000
WIN = 1.5            # seconds of speech per voice print
HOP = 0.75           # seconds between voice prints
SAME_VOICE = 0.55    # cosine similarity above which two prints are taken as the same voice when clustering


def _fbank(wave: np.ndarray) -> np.ndarray:
    """80 log mel filterbank features at 25 ms / 10 ms, as Kaldi computes them (the features the model was trained on), with the mean
    over the window removed."""
    frame, shift, n_fft = 400, 160, 512
    if len(wave) < frame:
        wave = np.pad(wave, (0, frame - len(wave)))
    n = 1 + (len(wave) - frame) // shift
    idx = np.arange(frame)[None, :] + shift * np.arange(n)[:, None]
    frames = wave[idx].astype(np.float32) * 32768.0
    frames -= frames.mean(axis=1, keepdims=True)
    frames = np.concatenate([frames[:, :1], frames[:, 1:] - 0.97 * frames[:, :-1]], axis=1)       # pre-emphasis
    frames *= np.power(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(frame) / (frame - 1)), 0.85)    # povey window
    power = np.abs(np.fft.rfft(frames, n_fft)) ** 2
    mel = _mel_bank(n_fft)
    feats = np.log(np.maximum(power @ mel.T, 1.1920929e-07))
    return (feats - feats.mean(axis=0, keepdims=True)).astype(np.float32)


_MEL: Optional[np.ndarray] = None


def _mel_bank(n_fft: int, n_mels: int = 80, low: float = 20.0, high: float = SR / 2) -> np.ndarray:
    global _MEL
    if _MEL is not None:
        return _MEL
    mel = lambda f: 1127.0 * np.log(1.0 + f / 700.0)
    lo, hi = mel(low), mel(high)
    centers = np.linspace(lo, hi, n_mels + 2)
    freqs = mel(np.arange(n_fft // 2 + 1) * SR / n_fft)
    bank = np.zeros((n_mels, n_fft // 2 + 1), np.float32)
    for m in range(n_mels):
        l, c, r = centers[m], centers[m + 1], centers[m + 2]
        up = (freqs - l) / (c - l)
        down = (r - freqs) / (r - c)
        bank[m] = np.maximum(0, np.minimum(up, down))
    _MEL = bank
    return bank


class VoicePrints:
    """The speaker-embedding model (loaded on first use)."""

    def __init__(self):
        self._session = None

    def session(self):
        if self._session is None:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(MODEL_REPO, MODEL_FILE)
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            self._session = ort.InferenceSession(path, opts, providers=['CPUExecutionProvider'])
        return self._session

    def embed(self, chunks: List[np.ndarray], batch: int = 32) -> np.ndarray:
        """One unit-length voice print per audio chunk (all chunks the same length)."""
        sess = self.session()
        out = []
        for k in range(0, len(chunks), batch):
            feats = np.stack([_fbank(c) for c in chunks[k:k + batch]])
            out.append(sess.run(None, {'feats': feats})[0])
        if not out:
            return np.zeros((0, 256), np.float32)
        e = np.concatenate(out)
        return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)


def speech_windows(segments: List[Dict[str, Any]], duration: float) -> List[Tuple[float, float, int]]:
    """Windows of WIN seconds, every HOP seconds, inside the transcript's speech segments (silence and music have no transcript line).
    Returns (start, end, segment index)."""
    out = []
    for i, s in enumerate(segments):
        a, b = float(s['start']), min(float(s['end']), duration)
        if b - a < 0.8:
            continue
        t = a
        while t + WIN <= b + 1e-6 or t == a:
            out.append((t, min(t + WIN, b), i))
            t += HOP
    return out


def cluster(prints: np.ndarray, threshold: float = SAME_VOICE) -> np.ndarray:
    """Agglomerative clustering of voice prints by cosine similarity (average linkage). Returns a label per print."""
    from scipy.cluster.hierarchy import fcluster, linkage
    if len(prints) < 2:
        return np.zeros(len(prints), int)
    z = linkage(prints, method='average', metric='cosine')
    return fcluster(z, t=1.0 - threshold, criterion='distance') - 1


def label_segments(wav: Path, segments: List[Dict[str, Any]], duration: float,
                   model: Optional[VoicePrints] = None) -> List[Optional[int]]:
    """A speaker label (0, 1, ...; the speaker with most speech is 0) for every transcript segment, or None where it has too little
    speech to tell. Labels are only comparable within one recording."""
    from video_utils import _read_wav
    audio, sr = _read_wav(wav)
    if sr != SR:
        raise ValueError(f"expected {SR} Hz audio, got {sr}")
    wins = speech_windows(segments, duration)
    if not wins:
        return [None] * len(segments)
    n = int(WIN * SR)
    chunks = []
    for a, b, _ in wins:
        c = audio[int(a * SR):int(a * SR) + n]
        chunks.append(np.pad(c, (0, n - len(c))) if len(c) < n else c)
    model = model or VoicePrints()
    prints = model.embed(chunks)
    # cluster a sample when there are very many windows, then assign every window to the nearest cluster centre
    idx = np.arange(len(prints))
    if len(idx) > 4000:
        idx = idx[:: int(np.ceil(len(idx) / 4000))]
    labels_s = cluster(prints[idx])
    centres = np.stack([prints[idx][labels_s == k].mean(axis=0) for k in range(labels_s.max() + 1)])
    centres /= np.maximum(np.linalg.norm(centres, axis=1, keepdims=True), 1e-9)
    labels = np.argmax(prints @ centres.T, axis=1)
    # rank speakers by total speech so labels are stable and readable
    order = np.argsort(-np.bincount(labels, minlength=len(centres)))
    rank = {int(k): r for r, k in enumerate(order)}
    votes: Dict[int, List[int]] = {}
    for (a, b, si), lab in zip(wins, labels):
        votes.setdefault(si, []).append(rank[int(lab)])
    out: List[Optional[int]] = []
    for i in range(len(segments)):
        v = votes.get(i)
        out.append(int(np.bincount(v).argmax()) if v else None)
    return out


def speaker_turns(segments: List[Dict[str, Any]], labels: List[Optional[int]], min_gap: float = 8.0) -> List[Dict[str, Any]]:
    """Runs of one voice: consecutive segments with the same label, where a few seconds of another label inside a long run (a brief
    misread) do not break it. Returns [{'speaker', 'start', 'end', 'seconds'}]."""
    runs: List[Dict[str, Any]] = []
    for s, lab in zip(segments, labels):
        if lab is None:
            continue
        if runs and runs[-1]['speaker'] == lab:
            runs[-1]['end'] = float(s['end'])
            runs[-1]['seconds'] += float(s['end']) - float(s['start'])
        else:
            runs.append({'speaker': lab, 'start': float(s['start']), 'end': float(s['end']),
                         'seconds': float(s['end']) - float(s['start'])})
    # absorb short runs that sit between two runs of the same voice
    changed = True
    while changed:
        changed = False
        for i in range(1, len(runs) - 1):
            if runs[i - 1]['speaker'] == runs[i + 1]['speaker'] and runs[i]['seconds'] < min_gap:
                runs[i - 1]['end'] = runs[i + 1]['end']
                runs[i - 1]['seconds'] += runs[i]['seconds'] + runs[i + 1]['seconds']
                del runs[i:i + 2]
                changed = True
                break
    return runs


def segment_prints(wav: Path, segments: List[Dict[str, Any]], duration: float,
                   model: Optional[VoicePrints] = None) -> np.ndarray:
    """One voice print per transcript segment (the mean of its windows, unit length), NaN where a segment is too short to tell."""
    from video_utils import _read_wav
    audio, sr = _read_wav(wav)
    if sr != SR:
        raise ValueError(f"expected {SR} Hz audio, got {sr}")
    wins = speech_windows(segments, duration)
    out = np.full((len(segments), 256), np.nan, np.float32)
    if not wins:
        return out
    n = int(WIN * SR)
    chunks = []
    for a, b, _ in wins:
        c = audio[int(a * SR):int(a * SR) + n]
        chunks.append(np.pad(c, (0, n - len(c))) if len(c) < n else c)
    prints = (model or VoicePrints()).embed(chunks)
    acc: Dict[int, List[np.ndarray]] = {}
    for (_, _, si), p in zip(wins, prints):
        acc.setdefault(si, []).append(p)
    for si, ps in acc.items():
        m = np.mean(ps, axis=0)
        out[si] = m / max(float(np.linalg.norm(m)), 1e-9)
    return out


def voice_centre(prints: np.ndarray, rows: List[int]) -> Optional[np.ndarray]:
    ok = [r for r in rows if not np.isnan(prints[r, 0])]
    if len(ok) < 3:
        return None
    m = np.nanmean(prints[ok], axis=0)
    return m / max(float(np.linalg.norm(m)), 1e-9)


def presenter_start(segments: List[Dict[str, Any]], prints: np.ndarray, presenter: np.ndarray, others: List[np.ndarray],
                    lo: float, hi: float, settle: float = 30.0, share: float = 0.7) -> Optional[float]:
    """The start of the first segment in [lo, hi) from which the presenter's voice holds: the segment is theirs (more like the presenter
    than like any other known voice) and at least `share` of the speech in the next `settle` seconds is theirs too."""
    rows = [i for i, s in enumerate(segments) if lo <= s['start'] < hi and not np.isnan(prints[i, 0])]
    if not rows:
        return None
    sims_p = prints[rows] @ presenter
    sims_o = np.max(np.stack([prints[rows] @ o for o in others]), axis=0) if others else np.full(len(rows), -1.0)
    mine = sims_p > sims_o
    durs = np.array([segments[i]['end'] - segments[i]['start'] for i in rows])
    starts = np.array([segments[i]['start'] for i in rows])
    for k, i in enumerate(rows):
        if not mine[k]:
            continue
        win = (starts >= starts[k]) & (starts < starts[k] + settle)
        if durs[win].sum() and durs[win & mine].sum() / durs[win].sum() >= share:
            return float(segments[i]['start'])
    return None


def _votes(prints: np.ndarray, rows: List[int], presenter: np.ndarray, others: List[np.ndarray],
           margin: float) -> Tuple[np.ndarray, np.ndarray]:
    """Per segment: clearly the presenter's voice, and clearly another voice. A segment that is neither (two voices in one line, noise,
    applause) is left out of the vote."""
    sims_p = prints[rows] @ presenter
    sims_o = np.max(np.stack([prints[rows] @ o for o in others]), axis=0) if others else np.full(len(rows), -1.0)
    mine = (sims_p - sims_o > margin) & (sims_p > 0.3)
    other = (sims_o - sims_p > margin) | (sims_p < 0.15)
    return mine, other & ~mine


def presenter_span(segments: List[Dict[str, Any]], prints: np.ndarray, presenter: np.ndarray, others: List[np.ndarray],
                   start_window: Tuple[float, float], end_window: Tuple[float, float], settle: float = 30.0, share: float = 0.7,
                   margin: float = 0.08, others_hold: float = 8.0) -> Tuple[Optional[float], Optional[float]]:
    """Where the presenter's own speech begins and ends.

    Start: the first segment in `start_window` that is the presenter's voice and from which their voice holds (at least `share` of the
    speech in the next `settle` seconds). End: in `end_window`, the end of the presenter's last segment before other voices (the chair
    inviting questions, a first question) speak for at least `others_hold` seconds. None where the voice gives no clear answer."""
    ok = lambda i: not np.isnan(prints[i, 0])
    start = None
    rows = [i for i, s in enumerate(segments) if start_window[0] <= s['start'] < start_window[1] and ok(i)]
    if rows:
        mine, other = _votes(prints, rows, presenter, others, margin)
        durs = np.array([segments[i]['end'] - segments[i]['start'] for i in rows])
        starts = np.array([segments[i]['start'] for i in rows])
        for k, i in enumerate(rows):
            if not mine[k]:
                continue
            win = (starts >= starts[k]) & (starts < starts[k] + settle)
            told = durs[win & (mine | other)].sum()
            if told and durs[win & mine].sum() / told >= share:
                start = float(segments[i]['start'])
                break
    end = None
    rows = [i for i, s in enumerate(segments) if end_window[0] <= s['start'] < end_window[1] and ok(i)]
    if rows:
        mine, other = _votes(prints, rows, presenter, others, margin)
        last_mine, other_run = None, 0.0
        for k, i in enumerate(rows):
            d = segments[i]['end'] - segments[i]['start']
            if mine[k]:
                if other_run >= others_hold and last_mine is not None:
                    break
                last_mine, other_run = float(segments[i]['end']), 0.0
            elif other[k]:
                other_run += d
                if other_run >= others_hold and last_mine is not None:
                    break
        if last_mine is not None and other_run >= others_hold:
            end = last_mine
    return start, end


def window_prints(wav: Path, a: float, b: float, model: Optional[VoicePrints] = None,
                  hop: float = 0.5) -> List[Tuple[float, np.ndarray]]:
    """Voice prints of WIN-second windows every `hop` seconds between a and b (to look inside one transcript line)."""
    from video_utils import _read_wav
    audio, sr = _read_wav(wav)
    n = int(WIN * SR)
    starts = list(np.arange(a, max(a, b - WIN) + 1e-6, hop))
    chunks = []
    for t in starts:
        c = audio[int(t * SR):int(t * SR) + n]
        chunks.append(np.pad(c, (0, n - len(c))) if len(c) < n else c)
    prints = (model or VoicePrints()).embed(chunks) if chunks else np.zeros((0, 256))
    return list(zip([float(t) for t in starts], prints))


def opens_with(windows: List[Tuple[float, np.ndarray]], presenter: np.ndarray, others: List[np.ndarray],
               margin: float = 0.08, need: int = 2) -> bool:
    """Whether a stretch begins in the presenter's voice: the first `need` windows that clearly belong to someone are the presenter's.
    Used on a transcript line just after a talk's end, where a presenter's closing thanks and the applause after it often form one long
    line whose mean voice print is too diluted to tell."""
    seen = 0
    for _, p in windows:
        sp = float(p @ presenter)
        so = max((float(p @ o) for o in others), default=-1.0)
        if sp - so > margin and sp > 0.3:
            seen += 1
            if seen >= need:
                return True
        elif so - sp > margin and so > 0.3:
            return False
    return False


def voice_onset(windows: List[Tuple[float, np.ndarray]], presenter: np.ndarray, others: List[np.ndarray],
                margin: float = 0.08, tolerate: float = 4.0) -> Optional[float]:
    """The start of the presenter's speech in a short stretch of windows: going back from the end, the earliest presenter window
    before another voice holds for more than `tolerate` seconds (a pause, applause or a word from the chair inside the presenter's
    opening does not end it)."""
    if not windows:
        return None
    hop = windows[1][0] - windows[0][0] if len(windows) > 1 else WIN
    onset, other_run = None, 0.0
    for t, p in reversed(windows):
        sp = float(p @ presenter)
        so = max((float(p @ o) for o in others), default=-1.0)
        if sp - so > margin and sp > 0.3:
            onset, other_run = t, 0.0
        elif so - sp > margin:
            other_run += hop
            if other_run > tolerate:
                break
    return onset
