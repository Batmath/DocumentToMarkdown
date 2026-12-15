"""
Conference Session Video Pipeline
Turns recorded conference sessions (MP4 with the slide large and the speaker in a picture-in-picture inset) into, per talk:
  * a PDF of the talk's slides (slide area only, one page per slide in its final build state, no camera shots, no laser-pointer duplicates),
  * a markdown note: what each slide shows (vision model) and what the speaker said about it (from a local transcript), plus the
    introduction, the Q&A, an executive summary and takeaways, and the published abstract when the abstract book has the talk,
and per session an overview note that links the talks and summarises moderation and panel discussion.

A session video usually holds several talks by different speakers. The talks are found from the slides (title slides, camera shots between
talks), the transcript (chair introductions, "thank you", questions) and the session's abstracts in the abstract book.

Stages, each cached under <output>/_work/<session>/ so that a run can resume and a later stage can be redone alone:
  1 sample      1 grey thumbnail per second (one sequential ffmpeg pass)
  2 layout      slide area and speaker inset
  3 slides      slide segmentation (builds collapsed, revisits merged, camera shots dropped) and full-resolution page images
  4 transcript  faster-whisper on the CPU (the audio never leaves the machine)
  5 talks       talk boundaries, speakers and titles (one model call), cached in the work folder
  6 read        per slide: vision reading plus a summary of what was said (one model call per slide)
  7 write       PDFs and markdown

Usage:
    python video_pipeline.py --input "<folder with session videos>" --recursive --abstract-book "<abstract book.pdf>"
    python video_pipeline.py --single "<video.mp4>" --abstract-book "<abstract book.pdf>" --debug
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import difflib
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import video_utils as vu
from abstract_index import AbstractIndex
from anthropic_helpers import first_text
from auth import LazyModel, get_anthropic_client as _get_shared_client
from pipeline_security import sanitize_filename, validate_output_path, validate_path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {'.mp4', '.m4v', '.mov', '.mkv', '.webm', '.avi'}


def no_dashes(text: str) -> str:
    """Replace the dashes models like to write: a range dash between numbers becomes "to", any other em or en dash a comma."""
    if not text:
        return text
    text = re.sub(r'(?<=\d)\s*[–—]\s*(?=[\d−-]?\d)', ' to ', text)
    text = re.sub(r'\s*[—–]\s*', ', ', text)
    # a double hyphen used as a dash (not part of a rule, a table line or an arrow such as "-->")
    text = re.sub(r'(?<![-<!|])\s*--\s*(?![->|])', ', ', text)
    text = re.sub(r'(?m)^, ', '', text)
    return text.replace(',,', ',')


def _yaml(value: Any) -> str:
    return '"' + str(value).replace('\\', '\\\\').replace('"', '\\"').replace('\n', ' ') + '"'


def _parse_json(text: str) -> Optional[Any]:
    """The JSON object or list in a model reply (it may come inside a code fence or with words around it)."""
    text = text.strip()
    fence = re.search(r'```(?:json)?\s*(.+?)```', text, re.S)
    if fence:
        text = fence.group(1)
    # a reply can hold more than one JSON block (an answer, then "Correction: ..." and a second answer): the last complete one counts
    decoder = json.JSONDecoder()
    blocks = []
    i = text.find('{')
    while i != -1:
        end = None
        for attempt in (text[i:], _repair_json(text[i:])):
            try:
                obj, length = decoder.raw_decode(attempt)
            except json.JSONDecodeError:
                continue
            blocks.append(obj)
            end = i + length if attempt is text[i:] else None
            break
        # continue after a decoded block (its inner objects are not blocks of their own), else at the next brace
        nxt = end if end is not None else i + 1
        if end is None and blocks and attempt is not text[i:]:
            nxt = text.find('}\n', i) + 1 or len(text)
        i = text.find('{', nxt)
    if len(blocks) > 1:
        # blocks with different keys are one answer given in pieces ({"key_points": ...} then {"unsupported": ...}): merged;
        # a block that repeats keys is a corrected answer and replaces what it repeats
        if all(isinstance(b, dict) for b in blocks):
            merged: Dict[str, Any] = {}
            for b in blocks:
                merged.update(b)
            return merged
        return blocks[-1]
    if blocks:
        return blocks[0]
    for opener, closer in (('{', '}'), ('[', ']')):
        a, b = text.find(opener), text.rfind(closer)
        if a != -1 and b > a:
            body = text[a:b + 1]
            for attempt in (body, _repair_json(body)):
                try:
                    return json.loads(attempt)
                except json.JSONDecodeError:
                    continue
    return None


def _repair_json(text: str) -> str:
    """Mend the small slips a model makes in long JSON: a number with letters after it ("end": 4huge), a trailing comma, a missing
    comma between two objects. A value that is not a number becomes null; the part's other fields keep it usable."""
    text = re.sub(r'(:\s*)-?\d+(?:\.\d+)?[A-Za-z_]+\b', r'\1null', text)
    text = re.sub(r'(:\s*)[A-Za-z_]+\d*[A-Za-z_]*(?=\s*[,}])', lambda m: m.group(0) if m.group(0).split(':')[-1].strip() in
                  ('null', 'true', 'false') else m.group(1) + 'null', text)
    text = re.sub(r',\s*([}\]])', r'\1', text)
    text = re.sub(r'}\s*{', '},{', text)
    return text


class VideoPipeline:
    """Session videos to per-talk slide PDFs and markdown."""

    VISION_MODEL = LazyModel("sonnet", "VISION_MODEL")
    CHECK_MODEL = LazyModel("sonnet", "CHECK_MODEL")       # the note check and its key points: reads the whole talk
    CHECK_STEPS = (8192, 16384)                           # reply limits of a check call (the model thinks before it answers)
    SUMMARY_MODEL = LazyModel("haiku", "SUMMARY_MODEL")    # intro, Q&A and moderation summaries: plain text, no image
    SAME_PERSON = 0.7                                      # voice prints of two talks this alike are one presenter
    READ_VERSION = 5                                       # part of the reading cache key: a prompt change rereads the slides
    DENSE_WORDS = 180                   # a slide with more OCR words than this is read from an enlarged image
    SIMPLE_WORDS = 40                   # a slide with fewer OCR words and no figure is read by the summary model (title, disclosure)
    SLIDE_WORKERS = 4
    MAX_IMAGE_DIMENSION = 1568          # long side of a slide image as sent (1568 px is about 1,400 tokens at 16:9)
    ZOOM_DIMENSION = 2576               # long side of an enlarged dense slide (the largest the model takes: about 4,800 tokens)
    RETRY_WAITS = (10, 30, 90)
    PAGE_WIDTH = 1920                   # width the page images are decoded at
    TRANSCRIPT_PER_SLIDE = 6000         # characters of speech sent with one slide
    SUMMARY_PART_CHARS = 40000

    SLIDE_REQUEST = """{context}
TRANSCRIPT WHILE THIS SLIDE WAS SHOWN:
\"\"\"{speech}\"\"\""""

    # the same for every slide, so it is sent as a cached system block (read from the cache at a small part of the input price)
    SLIDE_PROMPT = """You read slides from recorded scientific conference talks. Each request has one slide image, cropped from the video, and below it what the speaker said while the slide was on screen, from an automatic transcript (it may misspell names and drug codes; the slide's spelling is right). Some requests add the slide's OCR text, an enlarged copy of the slide, or frames from a video playing on it.

Answer in exactly this format, with nothing before or after it:

TEXT:
<Leave out what repeats on every slide of the conference: the conference name and banner, society logos (EORTC, NCI, AACR), hashtags, the slide number and running footers such as the speaker's name and date. Then ALL the text printed on the slide, corrected and complete, in reading order: title first, then every bullet, label, legend entry, axis title, footnote, citation and table cell, and every number printed on a chart (axis ticks, values on bars and points, n=, p-values, hazard ratios). Use "- " bullets and markdown tables. Group items with short labels such as "Title:", "Legend:", "X-axis:", "Table:", "Citation:". If a part is hidden or too blurred to read write [illegible]; do not guess.>

VISUAL:
<If the slide has a figure, chart, image, diagram or schematic: describe each one, its axes, groups, readable values and trends, and what it shows. If it has none beyond text and logos, write exactly: none>

KEY POINT:
<one sentence: what this slide communicates>

SPOKEN:
<Everything the speaker said about this slide, in plain prose: their explanation, interpretation and emphasis, and EVERY fact they added beyond what is printed: each number, percentage, sample size, dose, time, comparison, drug, target, trial, name, reason, caveat, opinion, anecdote and announcement. Leave none of them out; use as many sentences as that takes (usually 3 to 10). Use only the transcript; write "Nothing substantive was said about this slide." if the transcript has nothing about it. Do not repeat the slide text. Add nothing from your own knowledge: no background, explanation, identification (which drug or company a misheard name means, unless the slide prints it) or label (such as "preclinical" or "EGFR-independent") the speaker did not give. Keep the speaker's own qualifiers ("early", "may", "needs validation") and do not make a statement stronger than the speaker did.>

Exception: for a disclosure, conflict of interest or acknowledgements slide write only one TEXT line that summarises it (for example "Disclosures: consulting or research funding from 12 companies, including Pfizer and Roche." or "Acknowledgements: patients, families, investigators and the study team."), VISUAL: none, and keep KEY POINT and SPOKEN to one sentence each.
Spelling: the transcript is automatic and mishears technical words. Wherever the speech refers to something the slide prints (a drug or compound code, gene, protein, trial name, person, number), write it as the slide spells it, and correct other obvious mishearings of drug, gene and trial names. Do not mention the corrections.
Write plain punctuation: no em dashes or en dashes (use a comma, a colon or "to" for ranges)."""

    ZOOM_NOTE = "\nThe slide is sent enlarged, so that its small print (tables, axis ticks, footnotes, citations) can be read: read all of it."
    FRAMES_NOTE = "\nA video or animation plays on this slide. The {n} images after the slide are frames from it at different moments: describe in VISUAL what it shows and how it changes."

    QA_PROMPT = """Below is the automatic transcript of {what} in a recorded conference session ("{session}"){who}. Each turn starts with the speaker as recognised from their voice, in square brackets. The voice labels are usually right but can be wrong for a short turn; "another speaker" is a voice that is none of the chairs and presenters, usually an audience member at a microphone. A chair may read out questions sent in online.
---
{text}
---
{names}Write every question and its answer as markdown, in the order asked, with nothing before or after:
- **Q** (<who asked: "audience member" for another speaker; a chair by name only when the voice label or the transcript names them, else "the chair"; or the asker's name and affiliation if they give it; add "read by the chair" for an online question>): <the question, complete>
  **A** (<who answered, by name>): <the answer, complete: every number, drug, trial, reason and caveat given>
When several people answer one question, give each their own **A** line. Do not leave out any question or any fact from an answer. Use only what the transcript says; spell names as the list above gives them; when the transcript does not show which person spoke, give their role alone ("the chair", "audience member") and never guess or list possible names; refer to people by name or role, not by "he" or "she". No em dashes or en dashes. If the transcript holds no question at all, answer exactly: Nothing substantive."""

    IDENTITY_PROMPT = """Below is what the first slides of a recorded conference talk show (read by a vision model), and what the chair and the speaker said at the start of the talk (automatic transcript, which can mishear names). The talk was so far listed as: speaker "{speaker}", affiliation "{affiliation}", title "{title}".
---
{text}
---
From the title slide first, and from the introduction only where the slide does not say it, give the talk's exact title, the presenting speaker's name and affiliation, and the co-authors or contributors the title slide lists. Spell names as the slide does. Use null for anything not given. Answer with JSON only:
{{"title": "...", "speaker": "...", "affiliation": "...", "coauthors": ["..."]}}"""

    KEYPOINTS_PROMPT = """You list what a listener would want to keep from a recorded conference talk. The talk can be on any subject (science, technology, business, organisation). The transcript comes from an automatic speech recogniser and mishears names and technical words: judge meaning, never spelling.

TRANSCRIPT:
\"\"\"{transcript}\"\"\"

List the key points of what was said: the findings, results, numbers, arguments, examples, recommendations and conclusions (at most 30, fewer for a short talk; each one sentence). Leave out greetings, thanks and housekeeping. Answer with JSON only:
{{"key_points": ["..."]}}"""

    QUALITY_PROMPT = """You check a note written by a model from a recorded conference talk. The talk can be on any subject (science, technology, business, organisation). The transcript comes from an automatic speech recogniser and mishears names and technical words ("CTA4" for CTLA-4): judge meaning, never spelling.

TRANSCRIPT (what was said):
\"\"\"{transcript}\"\"\"

SOURCES (the text and figures read from the talk's slides, and the published abstract when there is one; trusted, do not check them):
\"\"\"{sources}\"\"\"

NOTE (written from the transcript and the sources; this is what you check):
\"\"\"{note}\"\"\"

KEY POINTS of the talk (listed from the transcript alone):
{points}

1. For each key point, decide whether the NOTE or the SOURCES give it, in any wording.
2. Find the NOTE's statements that may not be supported (at most 12). For each, first write what the TRANSCRIPT says about it and what the SOURCES say about it, then judge:
- "none": the transcript or the sources support it, in any wording. A number, name or result printed in the SOURCES supports it even when the speaker did not say it aloud; a misheard name written the way the slides spell it is supported. A statement the NOTE gives as coming from the abstract or a slide ("the abstract reports ...") is judged against that source alone, not against the speech.
- "not said": neither the transcript nor the sources say it (an explanation, label or background the speaker did not give).
- "stronger": stronger or more general than both (a hedge dropped, one subgroup made the whole, a question made a conclusion).
- "different": the transcript and sources say something else.

Answer with JSON only, "n" the key point's number, "claim" quoting the NOTE's words (at most 25 words):
{{"key_points": [{{"n": 1, "in_note": true}}], "unsupported": [{{"claim": "...", "transcript": "...", "sources": "...", "problem": "none"}}]}}"""

    CORRECT_PROMPT = """You correct a note written by a model from a recorded conference talk. The talk can be on any subject. A check found statements in the note that the talk does not support; each finding gives the claim as the check put it, "note_text" (the note's own sentence the claim is about, copied exactly), what the transcript and the sources say about it, and the problem.

TRANSCRIPT (what was said; an automatic transcript that mishears names):
\"\"\"{transcript}\"\"\"

SOURCES (read from the talk's slides, and the published abstract when there is one):
\"\"\"{sources}\"\"\"

NOTE:
\"\"\"{note}\"\"\"

FINDINGS:
{findings}

For each finding, change the smallest stretch of the NOTE so that it says only what the transcript or the sources say, as strongly as they say it: put back a qualifier that was dropped, narrow a statement made too general to what was said, remove an explanation, label or background the speaker did not give, or correct a number or a name. Keep every other fact and the note's style. Leave a finding alone if the transcript or the sources do support the statement after all. Write no em dashes or en dashes.

Answer with JSON only, one edit per finding you correct. "find" is copied character for character from the NOTE: usually the finding's "note_text" or a part of it (whole sentences, long enough to occur only once, never a heading such as "Slide 3:" or "Key point:", never the claim's or the transcript's wording); "replace" is the corrected text, empty to remove it. Add no fact that the transcript or the sources do not give:
{{"edits": [{{"find": "...", "replace": "..."}}]}}"""

    TALKS_PROMPT = """You are segmenting the recording of one conference session into its parts. The session is "{session}" ({duration}).

The video shows slides beside a small camera picture of the person speaking; at times it shows only the stage. Below are:
1. SLIDES: every slide detected in the video, with the time it first appears, the time it was last shown, and the text read from it by OCR (may be noisy). A title slide usually opens each talk.
2. NO-SLIDE STRETCHES: periods with no slide on screen (camera shots: chair introductions, transitions, Q&A, panel).
3. TRANSCRIPT: the speech, in timestamped lines (automatic transcript, names may be misspelled).
4. ABSTRACTS: the abstracts the abstract book lists for this session (number, title, authors). It may list none: invited talks have no abstract.

Split the whole session, from 0 to the end, into consecutive parts, each of one type:
- "moderation": the chair or moderator speaking (welcome, introductions of speakers, closing remarks) outside a talk
- "talk": one speaker presenting their slides
- "qa": questions and answers that follow one talk (belong to that talk)
- "panel": a discussion with several speakers that does not belong to a single talk. In a workshop, questions taken after all talks, to all speakers together, are a "panel", not the Q&A of the first talk; a "qa" part follows its own talk directly.

Answer with JSON only:
{{"session_title": "...", "chairs": ["..."], "parts": [
  {{"type": "moderation|talk|qa|panel", "start": <seconds>, "end": <seconds>,
    "talk": <talk number 1..N for talk and qa parts, else null>,
    "speaker": "...", "affiliation": "...", "title": "...", "abstract_number": "<number from ABSTRACTS or null>"}}]}}

Rules:
- Parts cover the session without gaps or overlaps, in time order. Every slide's time span lies inside one talk part (a talk ends after its last slide and its own Q&A).
- A talk starts with the presenter's first own words (greeting, thanks, "on behalf of my co-authors"), not at their first slide and not at the chair's introduction. The chair's words between two talks (thanks to the previous speaker, introduction of the next) are a short "moderation" part of their own.
- speaker, affiliation and title: as the title slide and the chair's introduction give them; spell names as the slide or the abstract does. null where unknown. For qa parts repeat the talk's speaker and title.
- abstract_number: only when a talk clearly is that abstract (same study, drug and presenting author); else null.
- session_title: the session's title as the chair or the slides state it, else the name given above.
- chairs: the session chairs or moderators if named, else []."""

    SECTION_PROMPT = """Below is the automatic transcript of {what} in a recorded scientific conference session ("{session}"){who}.
---
{text}
---
{names}Summarise it in {length} of plain prose, without em dashes or en dashes. Keep names, numbers, drugs, trials and conclusions that are said; say who asks and who answers where the transcript makes it clear (for example "An audience member asked ... The speaker answered ..."). Use only what the transcript says, and do not comment on what it lacks or where it is cut off. Refer to people by name or role, not by "he" or "she". Who is introduced or welcomed, and on what topic, counts as content. Only if the transcript is empty chatter (microphone checks, applause, "thank you" alone) answer exactly: Nothing substantive."""

    SUMMARY_PROMPT = """You are summarising a recorded scientific conference talk by {speaker}.
Talk title: "{title}"
Session: {session}
{abstract}
Below is, for every slide in order, what the slide shows and what the speaker said about it, then the speaker's introduction and the Q&A.
---
{content}
---

Produce TWO sections separated by the exact delimiter "---TAKEAWAYS---":

SECTION 1: Executive Summary (3 to 5 paragraphs of scientific prose): the question or topic, methods, the key results with their numbers, the speaker's interpretation and the clinical or scientific implications, and what came up in the Q&A if it adds something (if there was no Q&A, do not mention it). Use only the content above and stay as close to it as the speaker was: give each result with the speaker's own context (which study, cohort, dose or phase) and qualifiers, and do not generalise, strengthen or reinterpret it, or add anything from your own knowledge. A fact that only the published abstract gives is introduced as such ("the abstract reports ..."). No heading. No em dashes or en dashes.

---TAKEAWAYS---

SECTION 2: Key Takeaways: 4 to 7 markdown bullets ("- "), one sentence each, each one a point the speaker made or showed, as strongly as the speaker made it. No heading."""

    def __init__(self, input_path: str, output_dir: str = 'output_videos', abstract_book: Optional[str] = None,
                 recursive: bool = False, whisper_model: str = 'small', sample_fps: float = vu.SAMPLE_FPS,
                 debug: bool = False, language: Optional[str] = None):
        self.language = language            # spoken language forced by the user; None: detected for each video
        self.language_used: Optional[str] = None
        self.input_path = Path(input_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.work_root = self.output_dir / '_work'
        # the notes and the slide PDFs in two trees of the same shape, so the PDFs can be uploaded on their own
        self.notes_root = self.output_dir / 'notes'
        self.slides_root = self.output_dir / 'slides'
        self.recursive = recursive
        self.whisper_model = whisper_model
        self.sample_fps = sample_fps
        self.debug = debug
        self._client = None
        self.names: List[str] = []
        self.voice_of: Dict[int, str] = {}
        self.index: Optional[AbstractIndex] = None
        if abstract_book:
            try:
                self.index = AbstractIndex.load(Path(abstract_book), self.output_dir / 'abstract_index.json')
                logger.info(f"Abstract book: {len(self.index.abstracts)} abstracts in {len(self.index.sessions())} sessions")
            except Exception as exc:
                logger.warning(f"Abstract book could not be read ({exc}); talks are named from the video alone")
        self.processing_log_path = self.output_dir / 'processing_log.txt'
        if not self.processing_log_path.exists():
            self.processing_log_path.write_text('TIMESTAMP\tVIDEO\tMINUTES\tSLIDES\tTALKS\tSTATUS\tSECONDS\n', encoding='utf-8')

        conda_prefix = os.environ.get('CONDA_PREFIX')
        if conda_prefix and not os.environ.get('TESSDATA_PREFIX'):
            tessdata = os.path.join(conda_prefix, 'Library', 'share', 'tessdata')
            if os.path.exists(tessdata):
                os.environ['TESSDATA_PREFIX'] = tessdata

    # ── model access ─────────────────────────────────────────────────────────────────────────
    def client(self):
        if self._client is None:
            try:
                self._client = _get_shared_client()
            except RuntimeError:
                logger.error("API credentials not found")
        return self._client

    def _call(self, content: List[Dict], max_tokens_steps: Tuple[int, ...] = (2048, 4096, 8192),
              model: Optional[str] = None, system: Optional[str] = None) -> Tuple[str, bool]:
        """One model call, retried after a wait when the service fails and with a larger limit when the reply is cut off.
        `system` is instructions shared by many calls: sent as a cached block, so that after the first call it is read from the cache.
        Returns (text, complete)."""
        extra = {'system': [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]} if system else {}
        if model is not None and 'haiku' in str(model):
            # the summary model thinks before it answers unless told not to: on a long talk the thinking used most of the reply
            # limit, so the answer was cut off (and paid for as output). Its tasks (summaries, Q&A, checks) need no thinking.
            extra['thinking'] = {'type': 'disabled'}
        client = self.client()
        if client is None:
            return '', False
        message = None
        for max_tokens in max_tokens_steps:
            message = None
            for wait in (0,) + self.RETRY_WAITS:
                if wait:
                    time.sleep(wait)
                try:
                    message = client.messages.create(model=model or self.VISION_MODEL, max_tokens=max_tokens,
                                                     messages=[{"role": "user", "content": content}], **extra)
                    break
                except Exception as exc:
                    logger.warning(f"Model call failed: {type(exc).__name__}: {str(exc)[:160]}")
            if message is None:
                return '', False
            if getattr(message, 'stop_reason', None) != 'max_tokens':
                break
        try:
            return no_dashes(first_text(message)), getattr(message, 'stop_reason', None) != 'max_tokens'
        except Exception:
            return '', False

    def _image_block(self, image, size: Optional[int] = None) -> Dict[str, Any]:
        """An image for the model, scaled so its long side is at most MAX_IMAGE_DIMENSION, or exactly `size` (enlarged if needed)."""
        import base64
        from io import BytesIO
        from PIL import Image
        w, h = image.size
        target = size or min(max(w, h), self.MAX_IMAGE_DIMENSION)
        if max(w, h) != target:
            s = target / max(w, h)
            image = image.resize((int(w * s), int(h * s)), Image.Resampling.LANCZOS)
        buf = BytesIO()
        image.convert('RGB').save(buf, format='JPEG', quality=88)
        return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                            "data": base64.b64encode(buf.getvalue()).decode()}}

    # ── files ────────────────────────────────────────────────────────────────────────────────
    def list_videos(self) -> List[Path]:
        if self.input_path.is_file():
            return [self.input_path]
        pattern = self.input_path.rglob('*') if self.recursive else self.input_path.glob('*')
        return sorted(p for p in pattern if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)

    def session_dirs(self, video: Path) -> Tuple[Path, Path]:
        """(notes folder, work folder) of a video. The notes (and transcript) go to notes/<sub-folder>/<session>/ and the slide PDFs
        to the same tree under slides/ (see pdf_dir), the sub-folder (Day1, Day2 ...) being the video's below the input folder. A
        session written in the earlier layout (notes and PDFs together in <sub-folder>/<session>/) is moved over."""
        try:
            rel = video.parent.relative_to(self.input_path) if self.input_path.is_dir() else Path(video.parent.name)
        except ValueError:
            rel = Path(video.parent.name)
        name = sanitize_filename(video.stem, 120)
        out = self.notes_root / rel / name
        work = self.work_root / rel / name
        out.mkdir(parents=True, exist_ok=True)
        work.mkdir(parents=True, exist_ok=True)
        self.pdf_dir(out)
        legacy = self.output_dir / rel / name
        if legacy.is_dir():
            for f in legacy.iterdir():
                if f.is_file():
                    dest = (self.pdf_dir(out) if f.suffix.lower() == '.pdf' else out) / f.name
                    f.replace(dest)
            for d in (legacy, legacy.parent):
                if d != self.output_dir and d.is_dir() and not any(d.iterdir()):
                    try:
                        d.rmdir()
                    except OSError:   # a synced folder (OneDrive) or an open editor can hold it for a while; it is empty
                        logger.info(f"        could not remove the empty folder {d} yet; it can be deleted later")
        self._rename_transcript(out, video.stem)
        return out, work

    def _rename_transcript(self, out: Path, session: str) -> None:
        """A session written before the transcript carried the session's name: its transcript.md is renamed, and the notes that
        name it are updated (no model call; the notes are otherwise unchanged)."""
        old, new = out / 'transcript.md', out / self.transcript_filename(session)
        if not old.exists() or new.exists():
            return
        old.replace(new)
        for note in out.glob('[0-9][0-9]_*.md'):
            text = note.read_text(encoding='utf-8')
            if '(transcript.md in this folder)' in text:
                note.write_text(text.replace('(transcript.md in this folder)', f'({new.name} in this folder)'), encoding='utf-8')

    def pdf_dir(self, out: Path) -> Path:
        """The slides folder matching a notes folder (same Day and session sub-folders under slides/)."""
        d = self.slides_root / out.relative_to(self.notes_root)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def slides_folder(self, out: Path) -> str:
        """Where a session's PDFs sit, named for the reader: the folder path below the slides folder, e.g. "Day3/<session>"."""
        return out.relative_to(self.notes_root).as_posix()

    # ── stage 1 to 3: frames, layout, slides ─────────────────────────────────────────────────
    def stage_slides(self, video: Path, work: Path) -> Tuple[vu.Layout, List[vu.SlideSegment], Dict[str, Any]]:
        info_path = work / 'video.json'
        if info_path.exists():
            info = json.loads(info_path.read_text(encoding='utf-8'))
        else:
            info = vu.probe(video)
            vu.save_json(info_path, info)

        thumbs_path = work / 'thumbnails.npz'
        if thumbs_path.exists():
            d = np.load(thumbs_path)
            thumbs, times = d['thumbs'], d['times']
        else:
            logger.info(f"  [1/7] Sampling frames ({info['duration'] / 60:.0f} min video)")
            t0 = time.time()
            thumbs, times = vu.sample_frames(video, self.sample_fps)
            np.savez_compressed(thumbs_path, thumbs=thumbs, times=times)
            logger.info(f"        {len(thumbs)} frames in {time.time() - t0:.0f}s")

        layout_path = work / 'layout.json'
        flags_path = work / 'layout_frames.npy'
        slides_path = work / 'slides.json'
        stamp_path = work / 'cv_version.txt'
        if not stamp_path.exists() or stamp_path.read_text().strip() != str(vu.CV_VERSION):
            # the layout or segmentation code changed: redo them (and the page images and readings that depend on them)
            for stale in (layout_path, flags_path, slides_path, work / 'ocr.json'):
                stale.unlink(missing_ok=True)
            for page in (work / 'pages').glob('slide_*.png') if (work / 'pages').exists() else []:
                page.unlink()
            stamp_path.write_text(str(vu.CV_VERSION))
        if layout_path.exists() and flags_path.exists():
            layout = vu.Layout.from_json(json.loads(layout_path.read_text(encoding='utf-8')))
            is_layout = np.load(flags_path)
        else:
            logger.info("  [2/7] Finding the slide area and the speaker inset")
            layout, is_layout = vu.detect_layout(thumbs)
            if layout is None:
                logger.warning("        no slide area found: the whole frame is used")
                layout = vu.Layout(slide=(0.0, 0.0, 1.0, 1.0), source='fallback')
            vu.save_json(layout_path, layout.to_json())
            np.save(flags_path, is_layout)
        logger.info(f"        slide area {tuple(round(v, 3) for v in layout.slide)}, inset "
                    f"{tuple(round(v, 3) for v in layout.pip) if layout.pip else 'none'}, layout frames {is_layout.mean():.0%}")

        if slides_path.exists():
            slides = [vu.SlideSegment.from_json(s) for s in json.loads(slides_path.read_text(encoding='utf-8'))]
        else:
            logger.info("  [3/7] Segmenting slides")
            crops, usable = vu.crop_slide(thumbs, layout)
            slides = vu.segment_slides(crops, usable, times, is_layout, self.sample_fps)
            vu.key_frames(slides, crops, usable, times)
            vu.save_json(slides_path, [s.to_json() for s in slides])
        if not any('key_times' in x for x in json.loads(slides_path.read_text(encoding='utf-8'))[:1]):
            crops, usable = vu.crop_slide(thumbs, layout)
            vu.key_frames(slides, crops, usable, times)
            vu.save_json(slides_path, [s.to_json() for s in slides])
        logger.info(f"        {len(slides)} slides ({sum(s.builds for s in slides)} build steps collapsed, "
                    f"{sum(len(s.visits) - 1 for s in slides)} returns to an earlier slide)")
        info['camera_stretches'] = self._no_slide_stretches(times, slides, info['duration'])
        return layout, slides, info

    @staticmethod
    def _no_slide_stretches(times: np.ndarray, slides: List[vu.SlideSegment], duration: float, min_len: float = 20.0) -> List[List[float]]:
        """Periods of at least `min_len` seconds with no slide on screen."""
        shown = sorted(v for s in slides for v in s.visits)
        out, t = [], 0.0
        for a, b in shown:
            if a - t >= min_len:
                out.append([round(t, 1), round(a, 1)])
            t = max(t, b)
        if duration - t >= min_len:
            out.append([round(t, 1), round(duration, 1)])
        return out

    def stage_pages(self, video: Path, work: Path, layout: vu.Layout, slides: List[vu.SlideSegment]) -> List[Path]:
        """Full-resolution page image of every slide: the median of its last stable frames (a laser dot or cursor drops out)."""
        pages_dir = work / 'pages'
        pages_dir.mkdir(exist_ok=True)
        paths = [pages_dir / f'slide_{s.index + 1:03d}.png' for s in slides]
        todo = [(s, p) for s, p in zip(slides, paths) if not p.exists()]
        if todo:
            logger.info(f"        rendering {len(todo)} page images")

            def one(item):
                s, p = item
                times = s.final_times if len(s.final_times) > 1 else [s.final_times[0]]
                frame = vu.grab_median(video, times[-3:])
                if frame is None:
                    return
                vu.slide_image(frame, layout).save(p)
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(one, todo))
        for s in slides:
            for k, t in enumerate(s.key_times):
                p = self.key_frame_path(work, s, k)
                if not p.exists():
                    frame = vu.grab_frame(video, t)
                    if frame is not None:
                        vu.slide_image(frame, layout).save(p)
        return paths

    @staticmethod
    def key_frame_path(work: Path, slide: vu.SlideSegment, k: int) -> Path:
        return work / 'pages' / f'slide_{slide.index + 1:03d}_frame{k + 1}.png'

    def stage_ocr(self, work: Path, pages: List[Path]) -> List[str]:
        """OCR text of each page (for the talk segmentation and as a reference for the vision reading)."""
        path = work / 'ocr.json'
        if path.exists():
            data = json.loads(path.read_text(encoding='utf-8'))
            if len(data) == len(pages):
                return data
        try:
            import pytesseract
            from PIL import Image
            pytesseract.get_tesseract_version()
        except Exception:
            logger.info("        Tesseract not available: no OCR text")
            return [''] * len(pages)

        def one(p: Path) -> str:
            if not p.exists():
                return ''
            try:
                return re.sub(r'\s+\n', '\n', pytesseract.image_to_string(Image.open(p))).strip()
            except Exception:
                return ''
        with ThreadPoolExecutor(max_workers=4) as pool:
            texts = list(pool.map(one, pages))
        vu.save_json(path, texts)
        return texts

    # ── stage 4: transcript ──────────────────────────────────────────────────────────────────
    TRANSCRIPT_VERSION = 3              # 2: word time stamps and the slides' own terms; 3: terms in the prompt, footers left out

    def stage_transcript(self, video: Path, work: Path, vocabulary: str, slides: Optional[List[vu.SlideSegment]] = None,
                         ocr: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        path = work / f'transcript_{self.whisper_model}_v{self.TRANSCRIPT_VERSION}.json'
        lang_file = work / 'language.txt'
        cached = lang_file.read_text(encoding='utf-8').strip() if lang_file.exists() else 'en'   # earlier runs were all English
        if path.exists() and (not self.language or self.language == cached):
            self.language_used = cached
            return json.loads(path.read_text(encoding='utf-8'))
        logger.info(f"  [4/7] Transcribing locally (faster-whisper '{self.whisper_model}' on the CPU; this is the slow step)")
        t0 = time.time()
        wav = work / 'audio.wav'
        if not wav.exists():
            vu.extract_audio(video, wav)
        language = self.language
        if not language:
            language, confidence = vu.detect_language(wav, self.whisper_model)
            logger.info(f"        spoken language: {language} ({confidence:.0%} sure)" if confidence >= 0.6 else
                        f"        spoken language not clear ({confidence:.0%} for the best guess): taken as {language}")
        else:
            logger.info(f"        spoken language: {language} (given)")
        self.language_used = language
        # the opening words of the prompt are English text: only for an English talk
        intro = 'A scientific oncology conference talk. ' if language == 'en' else ''
        prompt = (intro + vocabulary)[:400] if (intro or vocabulary) else None
        terms = [(s, vu.slide_terms(t)) for s, t in zip(slides or [], ocr or [])]
        # words on many slides are the footer or the logo ("University of Chicago Medicine"): no help, and they get repeated
        counts: Dict[str, int] = {}
        for _, words in terms:
            for w in {w.lower() for w in words}:
                counts[w] = counts.get(w, 0) + 1
        common = {w for w, n in counts.items() if n >= max(4, 0.25 * len(terms))}
        # long words in capitals are slide headings ("OVARIAN"), not codes or gene names, and as prompt text they invite capitals
        terms = [(s, [w for w in words if w.lower() not in common and not re.fullmatch(r'[A-Z]{7,}', w)]) for s, words in terms]

        def terms_for(a: float, b: float) -> str:
            # the terms of the slides on screen in this stretch, the slide shown longest first
            shown = []
            for s, words in terms:
                overlap = sum(max(0.0, min(y, b) - max(x, a)) for x, y in s.visits)
                if overlap > 0 and words:
                    shown.append((overlap, words))
            out, seen = [], set()
            for _, words in sorted(shown, key=lambda x: -x[0]):
                for w in words:
                    if w.lower() not in seen:
                        seen.add(w.lower())
                        out.append(w)
            return ', '.join(out)[:300]
        segments = vu.transcribe(wav, self.whisper_model, initial_prompt=prompt, language=language,
                                 terms_for=terms_for if terms else None)
        vu.save_json(path, segments)
        lang_file.write_text(language, encoding='utf-8')
        try:
            wav.unlink()
        except OSError:
            pass
        logger.info(f"        {len(segments)} segments in {(time.time() - t0) / 60:.1f} min")
        return segments

    @staticmethod
    def _session_names(seg: Dict[str, Any]) -> List[str]:
        """The chairs and the speakers with their talk titles, so that summaries of the transcript spell them right."""
        names = [f"chair {c}" for c in seg.get('chairs') or []]
        seen = set()
        for p in seg.get('parts', []):
            if p.get('talk') and p.get('speaker') and p['talk'] not in seen:
                seen.add(p['talk'])
                names.append(f"talk {p['talk']}: {p['speaker']}" + (f" ({p['affiliation']})" if p.get('affiliation') else '') +
                             (f", \"{p['title']}\"" if p.get('title') else ''))
        return names

    @staticmethod
    def _vocabulary(abstracts: List[Dict[str, Any]]) -> str:
        """Drug codes, gene names and author surnames from the session's abstracts, to help the speech recogniser spell them."""
        words: List[str] = []
        for a in abstracts:
            words += re.findall(r'\b[A-Z][A-Z0-9]{1,}[-]?\d+[A-Z0-9]*\b|\b[a-z]+(?:mab|nib|tinib|parib|cept|rasib|tide|cel)\b', a['title'])
            words += [re.sub(r'^.*\s', '', x.strip()) for x in re.sub(r'\d+', '', a['authors']).split(',')[:3]]
        seen, out = set(), []
        for w in words:
            w = w.strip('., ')
            if len(w) > 2 and w.lower() not in seen:
                seen.add(w.lower())
                out.append(w)
        return ', '.join(out)

    def write_transcript_md(self, out: Path, title: str, segments: List[Dict[str, Any]], every: float = 30.0) -> Path:
        """Readable transcript with a time stamp about every 30 seconds."""
        lines = [f"# Transcript: {title}\n", "*Automatic transcript (faster-whisper, run locally). Names and drug codes may be misspelled.*\n"]
        para, last = [], -every
        for s in segments:
            if s['start'] - last >= every and para:
                lines.append(' '.join(para) + '\n')
                para = []
            if not para:
                lines.append(f"**[{vu.fmt_time(s['start'])}]**")
                last = s['start']
            para.append(s['text'])
        if para:
            lines.append(' '.join(para) + '\n')
        path = out / self.transcript_filename(title)
        path.write_text(no_dashes('\n'.join(lines)), encoding='utf-8')
        (out / 'transcript.md').unlink(missing_ok=True)       # the name before the session name was put in it
        return path

    @staticmethod
    def transcript_filename(session: str) -> str:
        """The transcript's file name: the session's name (the video's), words joined by underscores, then "_transcript.md"."""
        words = [w for w in re.sub(r'[^\w\s-]', '', session).split() if w.strip('-')]
        return sanitize_filename('_'.join(words), 150) + '_transcript.md'

    # ── stage 5: talks ───────────────────────────────────────────────────────────────────────
    def stage_talks(self, video: Path, out: Path, work: Path, slides: List[vu.SlideSegment], ocr: List[str], segments: List[Dict[str, Any]],
                    info: Dict[str, Any], abstracts: List[Dict[str, Any]], reuse: bool) -> Dict[str, Any]:
        # the segmentation is kept in the work cache (the session folder holds only the notes); earlier runs put it beside the notes
        path = work / 'segments.json'
        for old in out.glob('*.segments.json'):
            if not path.exists():
                old.replace(path)
            else:
                old.unlink(missing_ok=True)
        if path.exists() and reuse:
            logger.info("  [5/7] Using the cached talk segmentation")
            return json.loads(path.read_text(encoding='utf-8'))
        logger.info("  [5/7] Finding the talks and their speakers")
        slide_lines = []
        for s, text in zip(slides, ocr):
            t = re.sub(r'\s+', ' ', text)[:220]
            slide_lines.append(f"S{s.index + 1} [{vu.fmt_time(s.start)} to {vu.fmt_time(s.end)}] {t}")
        stretches = [f"{vu.fmt_time(a)} to {vu.fmt_time(b)}" for a, b in info.get('camera_stretches', [])]
        transcript = self._transcript_lines(segments)
        abstract_lines = [f"[{a['number']}] {a['title']} | {a['authors'][:200]}" for a in abstracts] or ['(none)']
        prompt = self.TALKS_PROMPT.format(session=video.stem, duration=vu.fmt_time(info['duration']))
        content = (prompt + "\n\n1. SLIDES\n" + '\n'.join(slide_lines) + "\n\n2. NO-SLIDE STRETCHES\n" + ('\n'.join(stretches) or '(none)')
                   + "\n\n3. TRANSCRIPT\n" + transcript + "\n\n4. ABSTRACTS\n" + '\n'.join(abstract_lines))
        data = None
        for attempt in range(2):
            reply, _ = self._call([{"type": "text", "text": content}], (8192, 16000))
            data = _parse_json(reply) if reply else None
            if isinstance(data, dict) and data.get('parts'):
                break
            (work / f'talks_reply_failed_{attempt + 1}.txt').write_text(reply or '(empty reply)', encoding='utf-8')
            logger.warning(f"        the talk segmentation reply could not be read (attempt {attempt + 1} of 2, "
                           f"{len(reply or '')} characters; saved in the work folder)")
        if not isinstance(data, dict) or not data.get('parts'):
            logger.warning("        the talk segmentation failed: the session is treated as one talk")
            data = {'session_title': video.stem, 'chairs': [],
                    'parts': [{'type': 'talk', 'start': 0, 'end': info['duration'], 'talk': 1, 'speaker': None,
                               'affiliation': None, 'title': video.stem, 'abstract_number': None}]}
        data = self._clean_parts(data, slides, info['duration'])
        data = self._refine_boundaries(data, segments, slides, info['duration'])
        data = self._voice_boundaries(video, work, data, segments, slides, info['duration'])
        vu.save_json(path, data)
        talks = sorted({p['talk'] for p in data['parts'] if p.get('talk')})
        logger.info(f"        {len(talks)} talks, {len(data['parts'])} parts")
        return data

    BOUNDARY_PROMPT = """Below are short stretches of the automatic transcript of a recorded conference session ("{session}"), one stretch around each change of speaker between parts of the session (chair or moderator remarks, a talk, its questions and answers, a panel). Each transcript line starts with its time in seconds. For each stretch you are told which part comes before and which comes after.

For every stretch, give the time of the FIRST line that belongs to the part after:
- before a talk: the first line spoken by the presenter (their greeting, thanks to the chairs or the committee, "on behalf of my co-authors"). The chair's introduction of the speaker belongs to the part before.
- before questions and answers: the first line after the presenter has finished (their closing thanks belong to the talk), such as the chair inviting questions.
- before chair remarks: the first line where the chair speaks after the previous part, such as thanking the speaker or introducing the next one.
Also, when the part after is a talk and the part before is NOT chair remarks: if the chair speaks between the end of the part before and the presenter's first words (closing the questions, thanking the previous speaker, introducing the next one), give "chair_from": the time of the first such chair line. Otherwise give "chair_from": null.
Use only times printed at the start of a line of that stretch. The automatic transcript sometimes runs two speakers into one line (the chair's last words and the presenter's first words): then that line is where the new part starts. "Thank you, chairs" or "thank you to the organizers" is the presenter starting, not the chair.

{stretches}

Answer with JSON only: {{"boundaries": [{{"id": <stretch id>, "start": <seconds>, "chair_from": <seconds or null>}}]}}"""

    def stage_voices(self, video: Path, work: Path, segments: List[Dict[str, Any]], duration: float) -> Optional[np.ndarray]:
        """A voice print for every transcript segment (cached as voices.npy). None when the speaker model is not available."""
        path = work / 'voices.npy'
        if path.exists():
            prints = np.load(path)
            if len(prints) == len(segments):
                return prints
        try:
            import speaker_id as sid
        except Exception as exc:
            logger.warning(f"        voice check unavailable ({exc})")
            return None
        logger.info("        voice prints of the speech (local speaker model)")
        t0 = time.time()
        wav = work / 'audio.wav'
        try:
            if not wav.exists():
                vu.extract_audio(video, wav)
            prints = sid.segment_prints(wav, segments, duration)
        except Exception as exc:
            logger.warning(f"        voice check failed ({type(exc).__name__}: {exc})")
            wav.unlink(missing_ok=True)
            return None
        np.save(path, prints)
        logger.info(f"        {len(segments)} segments in {(time.time() - t0) / 60:.1f} min")
        return prints

    def _voice_boundaries(self, video: Path, work: Path, data: Dict[str, Any], segments: List[Dict[str, Any]],
                          slides: List[vu.SlideSegment], duration: float) -> Dict[str, Any]:
        """Check each talk's start and end against the voices. A presenter speaks for many minutes in one voice, so the middle of the talk
        gives their voice print; the chair's voice comes from the moderation parts. The talk then starts at the first line from which the
        presenter's voice holds, and ends at their last line before other voices take over (the chair inviting questions), whether or not
        a slide is up yet. A boundary moves only where the voice answer is clear and lies near the text-based one."""
        parts = data.get('parts', [])
        talks = [p for p in parts if p['type'] == 'talk']
        if not talks:
            return data
        prints = self.stage_voices(video, work, segments, duration)
        if prints is None:
            return data
        import speaker_id as sid
        model = sid.VoicePrints()
        wav = work / 'audio.wav'
        def rows(a, b):
            return [i for i, s in enumerate(segments) if a <= s['start'] < b]
        presenter = {}
        for p in talks:
            span = p['end'] - p['start']
            if span >= 120:
                presenter[id(p)] = sid.voice_centre(prints, rows(p['start'] + 0.25 * span, p['start'] + 0.75 * span))
        chair_rows = [r for p in parts if p['type'] == 'moderation' for r in rows(p['start'], p['end'])]
        chair = sid.voice_centre(prints, chair_rows)
        moved = 0
        for k, p in enumerate(parts):
            if p['type'] != 'talk' or presenter.get(id(p)) is None:
                continue
            # other talks' presenters are other voices, unless it is the same person giving two talks (their prints agree closely)
            others = [v for q, v in presenter.items() if q != id(p) and v is not None and float(v @ presenter[id(p)]) < self.SAME_PERSON]
            if chair is not None:
                others.append(chair)
            # the presenter of the same talk can also speak in its Q&A; other talks' presenters and the chair are the other voices
            start, end = sid.presenter_span(segments, prints, presenter[id(p)], others,
                                            (p['start'] - 90, p['start'] + 60), (p['end'] - 120, p['end'] + 90))
            prev = parts[k - 1] if k > 0 else None
            nxt = parts[k + 1] if k + 1 < len(parts) else None
            last = max((s.start for s in slides if p["start"] <= s.start + 1 < p["end"]), default=None)   # the last slide often stays up into the Q&A
            # the voice decides the start even when the title slide went up earlier, during the chair's introduction: slides shown
            # just before a talk are given to that talk when the slides are assigned
            if start is not None:
                # the transcript may run the chair's last words and the presenter's first into one line: look inside it
                try:
                    if not wav.exists():
                        vu.extract_audio(video, wav)
                    # from the line before the one the talk starts in, to a few seconds after that line
                    line = max((s for s in segments if s['start'] <= start + 0.1), key=lambda s: s['start'], default=None)
                    before = [s for s in segments if line and s['end'] <= line['start'] + 0.1][-1:]
                    lo = before[0]['start'] if before else start - 15
                    hi = (line['end'] if line else start) + 6
                    w = sid.window_prints(wav, max(lo, start - 30), hi, model)
                    onset = sid.voice_onset(w, presenter[id(p)], others)
                    if onset is not None and abs(onset - start) <= 30:
                        start = round(onset, 1)
                except Exception as exc:
                    logger.debug(f"onset check skipped: {exc}")
            if start is not None and prev is not None and prev['start'] < start < p['end'] and abs(start - p['start']) > 1:
                prev['end'] = p['start'] = start
                moved += 1
            if end is not None and nxt is not None and p['start'] < end < nxt['end'] and abs(end - p['end']) > 1:
                if last is None or end >= last - 1:
                    p['end'] = nxt['start'] = end
                    moved += 1
            # the presenter's closing thanks, run into one long line with the applause after it, belong to the talk
            if nxt is not None and nxt['type'] != 'talk':
                try:
                    for _ in range(2):
                        line = next((s for s in segments if abs(s['start'] - p['end']) <= 0.5), None)
                        if line is None or line['end'] >= nxt['end']:
                            break
                        if not wav.exists():
                            vu.extract_audio(video, wav)
                        w = sid.window_prints(wav, line['start'], min(line['end'], line['start'] + 5.0), model)
                        if not sid.opens_with(w, presenter[id(p)], others):
                            break
                        p['end'] = nxt['start'] = float(line['end'])
                        moved += 1
                except Exception as exc:
                    logger.debug(f"closing check skipped: {exc}")
        # a Q&A runs as long as its presenter still answers: their voice inside the moderation part after it moves its end
        by_talk = {p.get('talk'): presenter.get(id(p)) for p in talks}
        for k, p in enumerate(parts[:-1]):
            nxt = parts[k + 1]
            v = by_talk.get(p.get('talk'))
            if p['type'] != 'qa' or nxt['type'] != 'moderation' or v is None:
                continue
            others = [u for t, u in by_talk.items() if t != p.get('talk') and u is not None and float(u @ v) < self.SAME_PERSON]
            if chair is not None:
                others.append(chair)
            r = [i for i in rows(nxt['start'], nxt['end']) if not np.isnan(prints[i, 0])]
            if not r:
                continue
            mine, _ = sid._votes(prints, r, v, others, 0.08)
            said = [segments[i]['end'] for i, m in zip(r, mine) if m and segments[i]['end'] - segments[i]['start'] >= 2.0]
            if said and nxt['start'] < said[-1] < nxt['end'] - 1:
                p['end'] = nxt['start'] = float(said[-1])
                moved += 1
        wav.unlink(missing_ok=True)
        if moved:
            logger.info(f"        {moved} talk boundaries set by the presenter's voice")
        return self._clean_parts(data, slides, duration)

    def _refine_boundaries(self, data: Dict[str, Any], segments: List[Dict[str, Any]], slides: List[vu.SlideSegment],
                           duration: float, before: float = 75.0, after: float = 45.0) -> Dict[str, Any]:
        """The first segmentation reads the transcript in 30 second lines, so its boundaries can be off by a few sentences (the speaker's
        first words left in the chair's part, or the chair's introduction of the next speaker inside the previous talk). One more call
        looks at each change of part in the transcript's own lines and moves the boundary to the line where the new part starts.
        A talk still starts no later than its first slide."""
        parts = data.get('parts', [])
        if len(parts) < 2 or not segments:
            return data
        labels = {'moderation': 'chair or moderator remarks', 'talk': 'a talk', 'qa': 'questions and answers', 'panel': 'a panel'}
        jobs, blocks = [], []
        for i in range(1, len(parts)):
            prev, nxt = parts[i - 1], parts[i]
            if prev['type'] == nxt['type'] and prev.get('talk') == nxt.get('talk'):
                continue
            b = nxt['start']
            lo, hi = max(prev['start'], b - before), min(nxt['end'], b + after)
            lines = [s for s in segments if lo <= s['start'] < hi]
            if len(lines) < 2:
                continue
            who = f" by {nxt['speaker']}" if nxt['type'] == 'talk' and nxt.get('speaker') else ''
            blocks.append(f"STRETCH {len(jobs)}: before = {labels[prev['type']]}, after = {labels[nxt['type']]}{who}\n" +
                          '\n'.join(f"{s['start']:.1f} {s['text'].strip()}" for s in lines))
            jobs.append((i, lo, hi, {round(s['start'], 1) for s in lines}))
        if not jobs:
            return data
        prompt = self.BOUNDARY_PROMPT.format(session=data.get('session_title') or '', stretches='\n\n'.join(blocks))
        reply, _ = self._call([{"type": "text", "text": prompt}], (2048, 4096))
        found = _parse_json(reply) if reply else None
        if not isinstance(found, dict):
            logger.warning("        the boundary check failed: the first segmentation is kept")
            return data
        first_slide: Dict[int, float] = {}
        for s in slides:
            mid = s.start + 1.0
            for p in parts:
                if p['type'] == 'talk' and p['start'] <= mid < p['end']:
                    first_slide.setdefault(p['talk'], s.start)
        moved = 0
        inserts = []
        for item in found.get('boundaries') or []:
            try:
                k, t = int(item['id']), round(float(item['start']), 1)
            except (KeyError, TypeError, ValueError):
                continue
            if not 0 <= k < len(jobs):
                continue
            i, lo, hi, valid = jobs[k]
            if t not in valid:
                continue
            prev, nxt = parts[i - 1], parts[i]
            if nxt['type'] == 'talk' and nxt.get('talk') in first_slide:
                t = min(t, first_slide[nxt['talk']])
            if prev['type'] == 'talk' and prev.get('talk') in first_slide and t <= first_slide[prev['talk']]:
                continue
            if t <= prev['start'] or t >= nxt['end']:
                continue
            if abs(t - nxt['start']) >= 1.0:
                moved += 1
            prev['end'] = nxt['start'] = t
            try:
                c = round(float(item.get('chair_from')), 1) if item.get('chair_from') is not None else None
            except (TypeError, ValueError):
                c = None
            if (c is not None and c in valid and nxt['type'] == 'talk' and prev['type'] != 'moderation'
                    and prev['start'] < c < t and t - c <= 90):
                if not (prev['type'] == 'talk' and prev.get('talk') in first_slide and c <= first_slide[prev['talk']]):
                    prev['end'] = c
                    inserts.append({'type': 'moderation', 'start': c, 'end': t, 'talk': None, 'speaker': None,
                                    'affiliation': None, 'title': None, 'abstract_number': None})
        if moved or inserts:
            logger.info(f"        {moved} part boundaries moved to the change of speaker, {len(inserts)} chair introductions split off")
        parts = sorted(parts + inserts, key=lambda p: p['start'])
        # a slide that appears in the chair's part shortly before a talk (its title slide, put up during the introduction) opens that talk
        for i in range(1, len(parts)):
            prev, nxt = parts[i - 1], parts[i]
            if nxt['type'] != 'talk' or prev['type'] != 'moderation':
                continue
            early = [s.start for s in slides if prev['start'] < s.start < nxt['start'] and nxt['start'] - s.start <= 60]
            if early:
                prev['end'] = nxt['start'] = min(early)
        data['parts'] = parts
        return self._clean_parts(data, slides, duration)

    @staticmethod
    def _transcript_lines(segments: List[Dict[str, Any]], max_chars: int = 120000) -> str:
        """The transcript as timestamped lines of about 30 s. A very long one is thinned in the middle of each talk (the beginnings and
        ends of talks, where boundaries are, matter most), by keeping only the start of long lines."""
        lines, cur, t0 = [], [], None
        for s in segments:
            if t0 is None:
                t0 = s['start']
            cur.append(s['text'])
            if s['end'] - t0 >= 30:
                lines.append(f"[{vu.fmt_time(t0)}] {' '.join(cur)}")
                cur, t0 = [], None
        if cur:
            lines.append(f"[{vu.fmt_time(t0 or 0)}] {' '.join(cur)}")
        text = '\n'.join(lines)
        if len(text) > max_chars:
            keep = max(80, int(len(lines) and max_chars / len(lines)))
            text = '\n'.join(ln if len(ln) <= keep else ln[:keep] + ' ...' for ln in lines)
        return text

    @staticmethod
    def _clean_parts(data: Dict[str, Any], slides: List[vu.SlideSegment], duration: float) -> Dict[str, Any]:
        """Make the parts consecutive and complete, and number the talks 1..N in time order."""
        parts = []
        raw = [p for p in data.get('parts', []) if isinstance(p, dict)]
        for k, p in enumerate(raw):
            # a missing end (an unreadable value in the reply) runs to the next part, or to the end of the video
            if p.get('end') is None:
                later = [q.get('start') for q in raw[k + 1:] if isinstance(q.get('start'), (int, float))]
                p['end'] = later[0] if later else duration
        for p in raw:
            try:
                a, b = float(p.get('start', 0)), float(p.get('end', 0))
            except (TypeError, ValueError):
                continue
            if b <= a:
                continue
            p['start'], p['end'] = max(0.0, a), min(duration, b)
            p['type'] = p.get('type') if p.get('type') in ('moderation', 'talk', 'qa', 'panel') else 'moderation'
            parts.append(p)
        parts.sort(key=lambda p: p['start'])
        for i, p in enumerate(parts):
            if i == 0:
                p['start'] = 0.0
            else:
                p['start'] = parts[i - 1]['end']
            if i == len(parts) - 1:
                p['end'] = duration
        parts = [p for p in parts if p['end'] > p['start']]
        # questions that come after another talk (a workshop's joint questions at the end) are a panel, not the Q&A of an earlier talk
        last_talk = None
        for p in parts:
            if p['type'] == 'talk':
                last_talk = p.get('talk')
            elif p['type'] == 'qa' and p.get('talk') != last_talk:
                p.update({'type': 'panel', 'talk': None, 'speaker': None, 'title': p.get('title') or 'Questions to all speakers'})
        mapping, n = {}, 0
        for p in parts:
            if p['type'] in ('talk', 'qa'):
                key = p.get('talk')
                if key not in mapping:
                    n += 1
                    mapping[key] = n
                p['talk'] = mapping[key]
            else:
                p['talk'] = None
        data['parts'] = parts
        return data

    # ── stage 6: read slides ─────────────────────────────────────────────────────────────────
    @staticmethod
    def _split_reply(reply: str) -> Dict[str, str]:
        marks = [(m.start(), m.end(), m.group(1)) for m in
                 re.finditer(r'(?m)^[ \t]*(?:\*\*)?(TEXT|VISUAL|KEY POINT|SPOKEN)(?:\*\*)?[ \t]*:[ \t]*(?:\*\*)?[ \t]*', reply)]
        if not marks:
            return {'text': reply.strip(), 'visual': '', 'key_point': '', 'spoken': ''}
        parts = {}
        for i, (a, b, name) in enumerate(marks):
            parts[name] = reply[b:marks[i + 1][0] if i + 1 < len(marks) else len(reply)].strip()
        visual = parts.get('VISUAL', '')
        if re.fullmatch(r'(?i)\W*none\W*', visual):
            visual = ''
        return {'text': parts.get('TEXT', ''), 'visual': visual, 'key_point': parts.get('KEY POINT', ''), 'spoken': parts.get('SPOKEN', '')}

    @staticmethod
    def _plain(page) -> bool:
        """Whether a slide image is mostly flat background (text on a plain or gradient background, no photo, chart or diagram):
        under 10% of it is busy with edges (measured on ENA slides: disclosures and section slides 0.08 to 0.09, title slides with
        designed backgrounds about 0.2, photos 0.12 and more)."""
        import cv2
        g = np.asarray(page.convert('L').resize((320, int(320 * page.height / page.width))))
        edges = cv2.Canny(g, 60, 150) > 0
        # text strokes are thin: closing them into blocks and measuring how much of the slide is detailed picture
        blocks = cv2.morphologyEx(edges.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        busy = cv2.blur(blocks.astype(np.float32), (15, 15)) > 0.35
        return float(busy.mean()) < 0.10

    @staticmethod
    def numbers_in(text: str) -> List[str]:
        """The numbers in a text that are worth checking: with at least two digits or a decimal point (so not list markers or
        footnote marks), normalised (1,234 to 1234; 0.5 and .5 alike)."""
        out = []
        for m in re.findall(r'(?<![\w.])\d[\d,]*(?:\.\d+)?|(?<![\w\d])\.\d+', text or ''):
            n = m.replace(',', '').rstrip('.')
            if n.startswith('.'):
                n = '0' + n
            if len(re.sub(r'\D', '', n)) >= 2 or '.' in n:
                out.append(n)
        return out

    @classmethod
    def _missing_numbers(cls, ocr: str, reading: Dict[str, Any]) -> List[str]:
        """Numbers the OCR finds on the slide that the vision reading does not contain anywhere."""
        have = set(cls.numbers_in(' '.join(reading.get(k, '') for k in ('text', 'visual', 'key_point'))))
        seen, out = set(), []
        for n in cls.numbers_in(ocr):
            if n not in have and n not in seen:
                seen.add(n)
                out.append(n)
        return out

    LEAD = 1.5                          # a sentence begun up to this long before a slide change is about the new slide

    def slide_speech(self, slide: vu.SlideSegment, segments: List[Dict[str, Any]], next_start: Optional[float],
                     within: Optional[Tuple[float, float]] = None) -> str:
        """What was said while the slide was on screen (all its visits), cut at whole sentences. A sentence belongs to the slide on
        screen when it began, except that one begun in the last `LEAD` seconds before the slide changes is taken as an announcement of
        the next slide ("on the next slide you see"). The last visit runs on to the next slide, so that speech in a short camera shot
        after the slide still counts for it. `within` is the talk's own time (its talk and Q&A parts): speech outside it is the
        chair's (an introduction while the title slide is up, the thanks and the next speaker's introduction while the last slide is
        still up) and does not count for the slide. `segments` are sentences (see vu.sentences)."""
        texts = []
        for k, (a, b) in enumerate(slide.visits):
            end = b
            if k == len(slide.visits) - 1 and next_start is not None and 0 < next_start - b < 20:
                end = next_start
            if within:
                a, end = max(a, within[0] + self.LEAD), min(end, within[1] + self.LEAD)
                if end <= a:
                    continue
            texts.append(' '.join(s['text'] for s in segments if a - self.LEAD <= s['start'] < end - self.LEAD).strip())
        return ' '.join(t for t in texts if t).strip()

    def stage_read(self, work: Path, slides: List[vu.SlideSegment], pages: List[Path], ocr: List[str], segments: List[Dict[str, Any]],
                   talk_of: Dict[int, Dict[str, Any]], session: str, only: Optional[set] = None) -> List[Dict[str, Any]]:
        """Each slide read by the vision model together with what was said while it was shown (cached). `only` reads just those
        slide indices (the others come back as None), for testing a change on a few slides."""
        path = work / 'slide_readings.json'
        done: Dict[str, Any] = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        starts = sorted(v[0] for s in slides for v in s.visits)

        def next_start(s: vu.SlideSegment) -> Optional[float]:
            later = [t for t in starts if t > s.end + 0.5]
            return later[0] if later else None

        def one(i: int) -> Dict[str, Any]:
            s = slides[i]
            t = talk_of.get(s.index) or {}
            speech = self.slide_speech(s, segments, next_start(s), t.get('_within'))
            frames = [p for p in (self.key_frame_path(work, s, k) for k in range(len(s.key_times))) if p.exists()]
            stamp = str(pages[i].stat().st_mtime if pages[i].exists() else '') + ''.join(p.name for p in frames)
            key = f"v{self.READ_VERSION}:{s.index}:{hashlib.sha1((speech + stamp).encode('utf-8')).hexdigest()[:12]}"
            if key in done and not done[key].get('error'):
                return done[key]
            from PIL import Image
            if not pages[i].exists():
                return {'text': '', 'visual': '', 'key_point': '', 'spoken': '', 'error': 'no page image', 'speech': speech, '_key': key}
            talk = talk_of.get(s.index) or {}
            ctx = f"Session: {session}."
            if talk.get('title'):
                ctx += f" Talk: \"{talk['title']}\"" + (f" by {talk['speaker']}." if talk.get('speaker') else '.')
            if ocr[i]:
                ctx += f"\n[OCR text of the slide, may contain errors: {ocr[i][:1500]}]"
            page = Image.open(pages[i])
            words = len(ocr[i].split())
            dense = words > self.DENSE_WORDS
            # a title, section or disclosure slide (little text, no picture) does not need the larger model
            simple = words < self.SIMPLE_WORDS and not frames and self._plain(page)

            def read(zoom: bool, model: Optional[str] = None) -> Tuple[Dict[str, Any], bool]:
                images = [self._image_block(page, self.ZOOM_DIMENSION if zoom else None)]
                note = self.ZOOM_NOTE if zoom else ''
                if frames:
                    images += [self._image_block(Image.open(p)) for p in frames]
                    note += self.FRAMES_NOTE.format(n=len(frames))
                request = (self.SLIDE_REQUEST.replace('{context}', ctx + note)
                           .replace('{speech}', speech[:self.TRANSCRIPT_PER_SLIDE] or '(nothing was said)'))
                reply, complete = self._call(images + [{"type": "text", "text": request}], (2048, 4096, 8192),
                                             model=model, system=self.SLIDE_PROMPT)
                return (self._split_reply(reply) if reply else None), complete

            r, complete = read(dense, self.SUMMARY_MODEL if simple else None)
            if r is None:
                return {'text': '', 'visual': '', 'key_point': '', 'spoken': '', 'error': 'the model returned nothing', 'speech': speech, '_key': key}
            # cross-check: numbers the OCR finds on the slide that the reading lacks, kept as a pointer for checking. They are not
            # reread: on test sessions an enlarged second reading was better for 1 slide in 20, as most of these numbers are axis
            # ticks or OCR misreads ("4121184" for a row of small print)
            missing = self._missing_numbers(ocr[i], r)
            r.update({'complete': complete, 'error': None, 'speech': speech, '_key': key, 'zoomed': dense,
                      'ocr_numbers_missing': missing[:20], 'frames': len(frames), 'model': 'summary' if simple else 'vision'})
            return r

        todo = [i for i in range(len(slides)) if only is None or slides[i].index in only]
        logger.info(f"  [6/7] Reading {len(todo)} slides with what was said on each")
        results: List[Dict[str, Any]] = [None] * len(slides)  # type: ignore
        with ThreadPoolExecutor(max_workers=self.SLIDE_WORKERS) as pool:
            for i, r in zip(todo, pool.map(one, todo)):
                results[i] = r
                done[r['_key']] = r
        vu.save_json(path, done)
        failed = sum(1 for r in results if r and r.get('error'))
        if failed:
            logger.warning(f"        {failed} slides could not be read (rerun to retry them)")
        return results

    # ── stage 7: write ───────────────────────────────────────────────────────────────────────
    def speaker_voices(self, video: Path, work: Path, seg: Dict[str, Any], segments: List[Dict[str, Any]], duration: float) -> None:
        """Who speaks each transcript segment, from the voice prints: each presenter's voice (from the middle of their talk) and the
        chair's (from the moderation parts). A segment gets a name when its print is clearly closest to that voice, "another speaker"
        when it is like none of them (an audience member), and None when it is too short to tell. Stored in self.voice_of."""
        self.voice_of = {}
        prints = self.stage_voices(video, work, segments, duration)
        (work / 'audio.wav').unlink(missing_ok=True)
        if prints is None or len(prints) != len(segments):
            return
        import speaker_id as sid
        rows = lambda a, b: [i for i, s in enumerate(segments) if a <= s['start'] < b]
        voices: List[Tuple[str, np.ndarray]] = []
        for p in seg.get('parts', []):
            if p['type'] == 'talk' and p.get('speaker') and p['end'] - p['start'] >= 120:
                span = p['end'] - p['start']
                v = sid.voice_centre(prints, rows(p['start'] + 0.25 * span, p['start'] + 0.75 * span))
                if v is not None and not any(float(v @ u) >= self.SAME_PERSON for _, u in voices):
                    voices.append((p['speaker'], v))
        chair = sid.voice_centre(prints, [r for p in seg.get('parts', []) if p['type'] == 'moderation' for r in rows(p['start'], p['end'])])
        chairs = seg.get('chairs') or []
        # the moderation parts name the chair who spoke them; with one name throughout, that is the chair's voice
        named = {p.get('speaker') for p in seg.get('parts', []) if p['type'] == 'moderation' and p.get('speaker')}
        label = (f"chair {next(iter(named))}" if len(named) == 1 else f"chair {chairs[0]}" if len(chairs) == 1 else "the chair")
        if chair is not None and not any(float(chair @ u) >= self.SAME_PERSON for _, u in voices):
            voices.append((label, chair))
        if not voices:
            return
        centres = np.stack([v for _, v in voices])
        for i in range(len(segments)):
            if np.isnan(prints[i, 0]) or segments[i]['end'] - segments[i]['start'] < 1.0:
                continue
            sims = centres @ prints[i]
            order = np.argsort(-sims)
            best = float(sims[order[0]])
            second = float(sims[order[1]]) if len(order) > 1 else -1.0
            if best < 0.35:
                self.voice_of[i] = 'another speaker'
            elif best - second > 0.08:
                self.voice_of[i] = voices[int(order[0])][0]

    def turns(self, segments: List[Dict[str, Any]], a: float, b: float) -> str:
        """The transcript between a and b as speaker turns ("[name] text"), from the voice labels; plain text without them."""
        lines: List[List[str]] = []
        for i, s in enumerate(segments):
            if not a <= (s['start'] + s['end']) / 2 < b:
                continue
            who = getattr(self, 'voice_of', {}).get(i)
            if lines and (who is None or who == lines[-1][0]):
                lines[-1][1] += ' ' + s['text']
            else:
                lines.append([who or 'unclear', s['text']])
        if not getattr(self, 'voice_of', None):
            return ' '.join(t for _, t in lines)
        return '\n'.join(f"[{w}] {t}" for w, t in lines)

    def _qa_section(self, what: str, text: str, session: str, who: str = '') -> str:
        """Questions and answers as Q/A pairs with who asked and who answered."""
        if len(text.split()) < 25:
            return ''
        names_txt = ''
        if self.names:
            names_txt = ("The chairs and talks of this session (use these spellings silently, and name the presenter of a talk as the one "
                         "who answers questions about it): " + '; '.join(self.names) + ".\n")
        # a long discussion goes in parts split between speaker turns, so that neither the input nor the reply is cut off;
        # a part whose reply still comes back cut off is done again in halves
        replies, todo = [], self._split_text(text, self.QA_PART_CHARS)
        while todo:
            part = todo.pop(0)
            prompt = self.QA_PROMPT.format(what=what, session=session, who=who, text=part, names=names_txt)
            reply, complete = self._call([{"type": "text", "text": prompt}], (4096, 8192), model=self.SUMMARY_MODEL)
            halves = self._split_text(part, len(part) // 2 + 1) if not complete and len(part) > 4000 else []
            if len(halves) > 1:
                todo[:0] = halves
                continue
            reply = reply.strip()
            if reply and not reply.lower().startswith('nothing substantive'):
                replies.append(reply)
        return '\n\n'.join(replies)

    QA_PART_CHARS = 24000

    @staticmethod
    def _split_text(text: str, limit: int) -> List[str]:
        """Text cut into parts of at most about `limit` characters, between lines (speaker turns), else between sentences."""
        if len(text) <= limit:
            return [text]
        units = text.split('\n') if text.count('\n') >= 2 else re.split(r'(?<=[.!?])\s+', text)
        sep = '\n' if text.count('\n') >= 2 else ' '
        parts, cur = [], ''
        for u in units:
            if cur and len(cur) + len(u) + 1 > limit:
                parts.append(cur)
                cur = u
            else:
                cur = f"{cur}{sep}{u}" if cur else u
        return parts + ([cur] if cur else [])

    def identify_talk(self, talk: Dict[str, Any], readings: List[Dict[str, Any]], slide_idx: List[int],
                      segments: List[Dict[str, Any]], start: float) -> Dict[str, Any]:
        """For a talk without an abstract: its title, speaker, affiliation and co-authors from its title slide (the first slides) and
        the chair's introduction. Returns the fields found, merged over the talk's own."""
        first = [readings[i] for i in slide_idx[:2] if not readings[i].get('error')]
        if not first:
            return talk
        intro = vu.text_between(segments, start - 60, start + 45)
        text = '\n\n'.join(f"SLIDE {k + 1}:\n{r.get('text', '')}" for k, r in enumerate(first)) + f"\n\nSPEECH AT THE START:\n{intro[:3000]}"
        prompt = self.IDENTITY_PROMPT.format(speaker=talk.get('speaker') or '', affiliation=talk.get('affiliation') or '',
                                             title=talk.get('title') or '', text=text)
        reply, _ = self._call([{"type": "text", "text": prompt}], (1024, 2048), model=self.SUMMARY_MODEL)
        found = _parse_json(reply) if reply else None
        if not isinstance(found, dict):
            return talk
        out = dict(talk)
        for k in ('title', 'speaker', 'affiliation'):
            v = found.get(k)
            if isinstance(v, str) and v.strip() and v.strip().lower() not in ('null', 'none', 'unknown'):
                out[k] = v.strip()
        co = [c.strip() for c in (found.get('coauthors') or []) if isinstance(c, str) and c.strip()]
        if co:
            out['coauthors'] = co
        return out

    def _summarise_section(self, what: str, text: str, session: str, who: str = '', length: str = '1 to 2 paragraphs',
                           names: Optional[List[str]] = None) -> str:
        if len(text.split()) < 25:
            return ''
        names_txt = ''
        if names:
            names_txt = ("For spelling only (the transcript may mishear names), the chairs and talks of this session are: " + '; '.join(names) +
                         ". Use these spellings silently: do not mention the list, the transcript's misspellings, or facts that "
                         "are only in the list.\n")
        prompt = self.SECTION_PROMPT.format(what=what, session=session, who=who, text=text[:150000], length=length, names=names_txt)
        reply, _ = self._call([{"type": "text", "text": prompt}], (2048, 4096), model=self.SUMMARY_MODEL)
        reply = reply.strip()
        return '' if not reply or reply.lower().startswith('nothing substantive') else reply

    def _summary(self, talk: Dict[str, Any], session: str, readings: List[Dict[str, Any]], numbers: List[int], intro: str, qa: str,
                 abstract: Optional[Dict[str, Any]]) -> Tuple[str, str]:
        digests = []
        for n, r in zip(numbers, readings):
            parts = [f"## Slide {n}", r.get('text', '')]
            if r.get('visual'):
                parts.append(f"Figure: {r['visual']}")
            if r.get('spoken'):
                parts.append(f"Speaker said: {r['spoken']}")
            digests.append('\n'.join(p for p in parts if p))
        if intro:
            digests.insert(0, f"## Introduction\n{intro}")
        if qa:
            digests.append(f"## Q&A\n{qa}")
        content = '\n\n'.join(digests)
        if len(content) > self.SUMMARY_PART_CHARS:
            content = self._condense(digests)
        abstract_txt = ''
        if abstract and abstract.get('abstract_text'):
            abstract_txt = f"The published abstract of this talk (use it to check names and numbers):\n---\n{abstract['abstract_text'][:3000]}\n---"
        prompt = self.SUMMARY_PROMPT.format(speaker=talk.get('speaker') or 'the speaker', title=talk.get('title') or 'untitled',
                                            session=session, abstract=abstract_txt, content=content)
        reply, _ = self._call([{"type": "text", "text": prompt}], (4096, 8192))
        if '---TAKEAWAYS---' in reply:
            a, b = reply.split('---TAKEAWAYS---', 1)
            return a.strip(), b.strip()
        return reply.strip(), ''

    def _condense(self, digests: List[str]) -> str:
        """A talk too long for one summary call is cut into parts at slide boundaries; each part is condensed to notes that keep every
        result, number and name, and the summary is written from the notes of the whole talk. No slide is left out."""
        parts, cur, size = [], [], 0
        for d in digests:
            if cur and size + len(d) > self.SUMMARY_PART_CHARS:
                parts.append('\n\n'.join(cur))
                cur, size = [], 0
            cur.append(d)
            size += len(d)
        if cur:
            parts.append('\n\n'.join(cur))
        logger.info(f"        condensing a long talk in {len(parts)} parts before the summary")
        notes = []
        for n, part in enumerate(parts, 1):
            prompt = (f"These are slides (with what the speaker said) from part {n} of {len(parts)} of a recorded scientific talk. "
                      "Condense them into notes for a later summary: keep every result, number, statistic, name, trial, drug and conclusion, "
                      "and the speaker's interpretations, in the order of the talk. Leave out layout, logos and banners. Add nothing.\n---\n"
                      + part + "\n---")
            text, _ = self._call([{"type": "text", "text": prompt}], (4096, 8192))
            notes.append(f"[Part {n} of {len(parts)}]\n{text.strip() if text else part[:self.SUMMARY_PART_CHARS // len(parts)]}")
        return f"(Condensed notes covering ALL slides of the talk, in order, in {len(parts)} parts.)\n\n" + '\n\n'.join(notes)

    @staticmethod
    def _demote(text: str) -> str:
        return '\n'.join(('**' + re.sub(r'^\s*#{1,6}\s*(.+?)\s*#*\s*$', r'\1', ln).replace('**', '').strip() + '**')
                         if re.match(r'^\s*#{1,6}\s', ln) else ln for ln in text.split('\n'))

    @staticmethod
    def _quote(block: str) -> str:
        return '\n'.join(f'> {row}' if row.strip() else '>' for row in VideoPipeline._demote(block).split('\n'))

    @staticmethod
    def write_pdf(pages: List[Path], path: Path) -> None:
        """One PDF page per slide image, each page the size of its image (in points at 150 dpi)."""
        import fitz
        from PIL import Image
        doc = fitz.open()
        for p in pages:
            if not p.exists():
                continue
            with Image.open(p) as im:
                w, h = im.size
            scale = 72 / 150
            page = doc.new_page(width=w * scale, height=h * scale)
            # JPEG keeps a slide at a few hundred KB; a lossless PNG of a photo-heavy slide is several MB
            from io import BytesIO
            buf = BytesIO()
            with Image.open(p) as im:
                im.convert('RGB').save(buf, format='JPEG', quality=90)
            page.insert_image(page.rect, stream=buf.getvalue())
        if doc.page_count:
            doc.save(str(path), deflate=True)
        doc.close()

    TITLES = r'(?:prof(?:essor)?\.?\s*(?:dr\.?)?|dr\.?|mr\.?|mrs\.?|ms\.?|sir)'
    DEGREES = r'(?:m\.?d\.?|ph\.?d\.?|mph|msc|m\.?sc\.?|mba|bsc|fasco|facp|frcp|frcpc|frcpath|fmedsci|dvm|pharmd|rn|mpe)'

    @classmethod
    def clean_name(cls, name: str) -> str:
        """A speaker's name as a person's name: titles in front ("Prof.dr.", "Dr.") and degrees behind (", MD, PhD", "M.D") removed,
        and a surname the slide writes in capitals ("AMBROGIO") written as a name ("Ambrogio")."""
        n = re.sub(r'\s+', ' ', name or '').strip()
        n = re.sub(rf'^(?:{cls.TITLES}\s+)+', '', n, flags=re.I)
        while True:
            m = re.sub(rf'(?:,?\s+{cls.DEGREES}\.?)$', '', n, flags=re.I).strip(' ,')
            if m == n:
                break
            n = m
        def word(w: str) -> str:
            if len(w) > 2 and w.isupper() and w.isalpha():
                return '-'.join(p.capitalize() for p in w.split('-'))
            return w
        return ' '.join(word(w) for w in n.split()) or name

    def talk_filename(self, number: int, talk: Dict[str, Any]) -> str:
        speaker = (talk.get('speaker') or 'Unknown').split(',')[0]
        surname = re.sub(r'^(Dr\.?|Prof\.?|Professor)\s+', '', speaker).split()[-1] if speaker.split() else 'Unknown'
        title = re.sub(r'[^\w\s-]', '', talk.get('title') or 'talk')
        slug = '_'.join(title.split()[:8])
        return sanitize_filename(f"{number:02d}_{surname}_{slug}", 120)

    def write_talk(self, out: Path, video: Path, session_title: str, number: int, talk: Dict[str, Any], parts: List[Dict[str, Any]],
                   slides: List[vu.SlideSegment], slide_idx: List[int], pages: List[Path], readings: List[Dict[str, Any]],
                   segments: List[Dict[str, Any]], ocr: Optional[List[str]] = None,
                   work: Optional[Path] = None) -> Dict[str, Any]:
        talk_parts = [p for p in parts if p.get('talk') == number and p['type'] == 'talk']
        qa_parts = [p for p in parts if p.get('talk') == number and p['type'] == 'qa']
        start = min(p['start'] for p in talk_parts + qa_parts)
        end = max(p['end'] for p in talk_parts + qa_parts)
        abstract = self.index.get(talk['abstract_number']) if (self.index and talk.get('abstract_number')) else None
        if not abstract:
            # no abstract to name the talk: take the title, speaker and co-authors from its title slide
            talk = self.identify_talk(talk, readings, slide_idx, segments, start)
        if talk.get('speaker'):
            talk = dict(talk, speaker=self.clean_name(talk['speaker']))
        name = self.talk_filename(number, talk)

        # introduction: speech in the talk part before its first slide; Q&A: the qa parts, as speaker turns
        first_slide = min((slides[i].start for i in slide_idx), default=None)
        intro_text = vu.text_between(segments, start, first_slide) if first_slide and first_slide - start > 20 else ''
        qa_text = '\n'.join(self.turns(segments, p['start'], p['end']) for p in qa_parts)
        who = f", talk by {talk.get('speaker')}" if talk.get('speaker') else ''
        intro = self._summarise_section("the beginning of a talk, before its first slide", intro_text, session_title, who,
                                        '1 short paragraph', names=self.names)
        qa = self._qa_section("the questions and answers after a talk", qa_text, session_title, who)

        talk_readings = [readings[i] for i in slide_idx]
        numbers = list(range(1, len(slide_idx) + 1))
        summary, takeaways = self._summary(talk, session_title, talk_readings, numbers, intro, qa, abstract)

        # quality: what was written from the speech is checked against the transcript, apart from what was read off the slides or
        # the book (its sources); statements found unsupported are corrected, and the correction is kept only if a second check
        # confirms it. A weak transcript is reported on its own (transcript_confidence), not blamed on the note.
        sources = [f"ABSTRACT: {abstract['title']}\n{abstract['abstract_text']}"] if abstract and abstract.get('abstract_text') else []
        sources += [f"Slide {n}: {r.get('text') or ''}\n{r.get('visual') or ''}".strip() for n, r in zip(numbers, talk_readings)]
        texts = {k: no_dashes(v) for k, v in (('summary', summary), ('intro', intro), ('qa', qa), ('takeaways', takeaways)) if v}
        for n, r in zip(numbers, talk_readings):
            for k in ('key_point', 'spoken'):
                if r.get(k):
                    texts[f"{k}:{n}"] = no_dashes(r[k])
        quality, texts = self.check_and_correct(work, name, vu.text_between(segments, start, end), texts, no_dashes('\n'.join(sources)))
        summary, intro, qa, takeaways = (texts.get(k, '') for k in ('summary', 'intro', 'qa', 'takeaways'))
        # corrected copies: the cached slide readings stay as read
        talk_readings = [dict(r, **{k: texts[f"{k}:{n}"] for k in ('key_point', 'spoken') if f"{k}:{n}" in texts})
                         for n, r in zip(numbers, talk_readings)]

        # the PDF: each slide, followed by the frames of a video or animation playing on it
        pdf_name = f"{name}.pdf"
        pdf_pages, page_of = [], {}
        for i in slide_idx:
            page_of[i] = len(pdf_pages) + 1
            pdf_pages.append(pages[i])
            pdf_pages += [p for p in (self.key_frame_path(pages[i].parent.parent, slides[i], k) for k in range(len(slides[i].key_times)))
                          if p.exists()]
        self.write_pdf(pdf_pages, self.pdf_dir(out) / pdf_name)

        body = []
        body.append(f"# {talk.get('title') or 'Untitled talk'}\n")
        body.append(f"**Speaker**: {talk.get('speaker') or 'not identified'}" + (f", {talk['affiliation']}" if talk.get('affiliation') else ''))
        body.append(f"\n**Session**: {session_title}")
        body.append(f"\n**Recording**: {video.name}, {vu.fmt_time(start)} to {vu.fmt_time(end)}")
        body.append(f"\n**Slides**: {pdf_name} ({len(slide_idx)} slides), in the slides folder under {self.slides_folder(out)}")
        if talk.get('coauthors') and not abstract:
            body.append(f"\n**Co-authors (title slide)**: {', '.join(talk['coauthors'])}")
        if abstract:
            body.append(f"\n**Abstract**: {abstract['number']} ({abstract['section']})")
            body.append(f"\n**Authors (abstract)**: {abstract['authors']}")
        body.append('\n---\n')
        if summary:
            body += ['## Executive Summary\n', summary + '\n', '---\n']
        if abstract and abstract.get('abstract_text'):
            body += ["## Abstract\n", f"**{abstract['title']}**\n", abstract['abstract_text'] + '\n', '---\n']
        if intro:
            body += ['## Introduction\n', intro + '\n', '---\n']
        body.append('## Slide Content\n')
        for n, i, r in zip(numbers, slide_idx, talk_readings):
            s = slides[i]
            when = ', '.join(vu.fmt_time(a) for a, _ in s.visits[:4])
            body.append(f"### Slide {n} [{when}]\n")
            if r.get('error'):
                body.append(f"*This slide could not be read: {r['error']}.*\n")
                continue
            if r.get('frames'):
                body.append(f"*A video or animation plays on this slide: {r['frames']} frames from it follow the slide in the PDF "
                            f"(pages {page_of[i] + 1} to {page_of[i] + r['frames']}).*\n")
            body.append('**Slide content**:\n')
            body.append((self._demote(r['text']) if r.get('text') else '*No text on this slide.*') + '\n')
            if r.get('visual'):
                body.append('> **[Vision description]**\n>\n' + self._quote(r['visual']) + '\n')
            if r.get('key_point'):
                body.append(f"**Key point**: {r['key_point']}\n")
            if r.get('spoken'):
                body.append(f"**What was said**: {r['spoken']}\n")
        body.append('---\n')
        if qa:
            body += ['## Q&A\n', qa + '\n', '---\n']
        if takeaways:
            body += ['## Key Takeaways\n', takeaways + '\n', '---\n']
        body.append("*Slides were taken from the session recording; slide text and figure descriptions are read by a vision model. "
                    "\"What was said\", the introduction and the Q&A are model summaries of an automatic local transcript "
                    f"({self.transcript_filename(video.stem)} in this folder), not the speaker's exact words.*\n")
        body_text = no_dashes('\n'.join(body))

        heard = vu.confidence(segments, start, end)

        md = ['---']
        md.append(f"title: {_yaml(talk.get('title') or 'untitled')}")
        md.append(f"speaker: {_yaml(talk.get('speaker') or 'not identified')}")
        if talk.get('affiliation'):
            md.append(f"affiliation: {_yaml(talk['affiliation'])}")
        if talk.get('coauthors') and not abstract:
            md.append(f"coauthors: {_yaml(', '.join(talk['coauthors']))}")
        md.append(f"session: {_yaml(session_title)}")
        md.append(f"talk_number: {number}")
        md.append(f"source_video: {_yaml(video.name)}")
        md.append(f"start_time: \"{vu.fmt_time(start)}\"")
        md.append(f"end_time: \"{vu.fmt_time(end)}\"")
        md.append(f"num_slides: {len(slide_idx)}")
        md.append(f"abstract_number: {abstract['number'] if abstract else 'none'}")
        md.append(f"slides_pdf: {_yaml(self.slides_folder(out) + '/' + pdf_name)}")
        md.append(f"processing_date: {datetime.now().strftime('%Y-%m-%d')}")
        md.append(f"vision_model: {self.VISION_MODEL}")
        md.append(f"whisper_model: {self.whisper_model}")
        if self.language_used:
            md.append(f"spoken_language: {self.language_used}")
        if quality:
            md.append(f"note_completeness: {quality['completeness']}")
            md.append(f"unsupported_statements: {quality['unsupported']}")
            if quality.get('corrected'):
                md.append(f"corrected_statements: {quality['corrected']}")
        if heard is not None:
            md.append(f"transcript_confidence: {heard}")
        unread = [n for n, r in zip(numbers, talk_readings) if r.get('error')]
        if unread:
            md.append(f"slides_not_read: [{', '.join(map(str, unread))}]")
        md.append('---\n')
        (out / f"{name}.md").write_text(no_dashes('\n'.join(md)) + '\n' + body_text, encoding='utf-8')
        return {'number': number, 'name': name, 'start': start, 'end': end, 'speaker': talk.get('speaker'), 'title': talk.get('title'),
                'abstract': abstract['number'] if abstract else None, 'slides': len(slide_idx), 'quality': quality,
                'confidence': heard, 'affiliation': talk.get('affiliation'), 'summary': self.gist(summary)}

    @staticmethod
    def gist(summary: str, sentences: int = 3) -> str:
        """The first sentences of a talk's executive summary: what the talk was about, in short."""
        text = re.sub(r'\s+', ' ', re.sub(r'^[#*\- ]+', '', summary or '', flags=re.M)).strip()
        return ' '.join(re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)[:sentences])

    PROBLEMS = ('not said', 'stronger', 'different')
    CORRECTION_ROUNDS = 2
    SECTIONS = (('summary', 'EXECUTIVE SUMMARY'), ('intro', 'INTRODUCTION'))
    CLOSING = (('qa', 'Q&A'), ('takeaways', 'KEY TAKEAWAYS'))

    @classmethod
    def checked_text(cls, texts: Dict[str, str]) -> str:
        """The parts of a note written from the speech, in note order, as the check and the correction see them."""
        slides = sorted({int(k.split(':')[1]) for k in texts if ':' in k})
        out = [f"{head}:\n{texts[k]}" for k, head in cls.SECTIONS if texts.get(k)]
        out += [f"Slide {n}: " + ' '.join(f"{label}: {texts[f'{k}:{n}']}" for k, label in (('key_point', 'Key point'), ('spoken', 'What was said'))
                                          if texts.get(f'{k}:{n}')) for n in slides]
        out += [f"{head}:\n{texts[k]}" for k, head in cls.CLOSING if texts.get(k)]
        return '\n'.join(out)

    @staticmethod
    def locate(claim: str, texts: Dict[str, str]) -> str:
        """The note's sentence a (loosely quoted) claim is about: the sentence sharing the most words with it (Jaccard overlap of
        words of three or more characters); empty when no sentence shares enough."""
        words = lambda t: set(re.findall(r'[a-z0-9][a-z0-9-]{2,}', t.lower()))
        c = words(claim)
        best, score = '', 0.0
        for text in texts.values():
            for s in re.split(r'(?<=[.!?])\s+|\n+', text):
                w = words(s)
                if len(s.split()) >= 4 and c and w:
                    j = len(c & w) / len(c | w)
                    if j > score:
                        best, score = s.strip(), j
        return best if score >= 0.2 else ''

    @staticmethod
    def apply_edits(texts: Dict[str, str], edits: List[Dict[str, Any]]) -> Tuple[Dict[str, str], List[Dict[str, str]]]:
        """The edits applied to the note's parts: each only where its text occurs exactly once in the whole note, so an edit can
        never land in the wrong place. Returns (new parts, the edits applied)."""
        new, applied = dict(texts), []
        for e in edits or []:
            if not isinstance(e, dict):
                continue
            find, repl = str(e.get('find') or '').strip(), no_dashes(str(e.get('replace') or '').strip())
            if len(find) < 12 or find == repl:
                continue
            hits = [k for k, v in new.items() if find in v]
            if len(hits) != 1 or new[hits[0]].count(find) != 1:
                continue
            text = new[hits[0]].replace(find, repl)
            new[hits[0]] = re.sub(r'[ \t]{2,}', ' ', re.sub(r'[ \t]+([.,;:])', r'\1', text)).strip()
            applied.append({'find': find, 'replace': repl})
        return new, applied

    @staticmethod
    def _touches(sentence: str, written: str) -> bool:
        """Whether a sentence a finding is about is (part of) text an edit wrote."""
        if not sentence or not written:
            return False
        if sentence in written or written in sentence:
            return True
        words = lambda t: set(re.findall(r'[a-z0-9][a-z0-9-]{2,}', t.lower()))
        a, b = words(sentence), words(written)
        return bool(a and b) and len(a & b) / len(a | b) >= 0.5

    def check_and_correct(self, work: Optional[Path], name: str, transcript: str, texts: Dict[str, str],
                          sources: str) -> Tuple[Optional[Dict[str, Any]], Dict[str, str]]:
        """The note checked; when the check finds unsupported statements, the summary model proposes the smallest edits that make
        them say what the transcript or sources say, the edits are applied where they match exactly, and the edited note is
        checked again. Each edit is confirmed by that recheck: an edit whose new text the recheck still flags is dropped (the
        statement stays as written), the others are kept, and the round as a whole is dropped if the note lost completeness.
        Findings the recheck makes elsewhere, in text no edit touched, are not held against the edits (the check finds a
        somewhat different set each time); they go to the next round. Returns (quality, note parts)."""
        first = self.check_note(work, f"{name}#draft", transcript, self.checked_text(texts), sources)
        quality, total = first, 0
        for r in range(1, self.CORRECTION_ROUNDS + 1):
            if not quality or not quality.get('findings'):
                break
            # the check quotes a claim loosely: give the correction the note's own sentence that the claim is about, to copy from
            findings = [dict(f, note_text=self.locate(f['claim'], texts)) for f in quality['findings']]
            edits = self.correction_edits(work, f"{name}#edits{r}", transcript, sources, self.checked_text(texts), findings)
            fixed, applied = self.apply_edits(texts, edits)
            if not applied:
                break
            again = self.check_note(work, f"{name}#check{r}", transcript, self.checked_text(fixed), sources)
            if not again:
                break
            flagged = [e for e in applied if any(self._touches(self.locate(f['claim'], fixed), e['replace']) for f in again['findings'])]
            kept = [e for e in applied if e not in flagged]
            if not kept:
                logger.info(f"        {name}: round {r}, the recheck still flags every edit; the note stays as it was")
                break
            if flagged:
                # only the confirmed edits, on the note as it was, and its numbers from a check of exactly that text
                fixed, kept = self.apply_edits(texts, kept)
                again = self.check_note(work, f"{name}#check{r}b", transcript, self.checked_text(fixed), sources)
                if not again:
                    break
            # the key points are fixed and the checks vote, but whether a point is in the note is still the model's judgement: one
            # key point more or less is noise, not a loss
            margin = 1 / max(quality['key_points'], 1) + 1e-9
            if again['completeness'] < quality['completeness'] - margin:
                logger.info(f"        {name}: round {r} lost completeness ({quality['completeness']} -> {again['completeness']}); dropped")
                break
            logger.info(f"        {name}: round {r}, {len(kept)} statements corrected ({len(flagged)} edits dropped), "
                        f"unsupported {quality['unsupported']} -> {again['unsupported']}")
            texts, quality, total = fixed, again, total + len(kept)
        if total:
            quality = dict(quality, corrected=total, unsupported_before=first['unsupported'])
        return quality, texts

    def correction_edits(self, work: Optional[Path], name: str, transcript: str, sources: str, note: str,
                         findings: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        """The model's edits for a note's findings (cached in quality.json by content)."""
        listed = json.dumps(findings, ensure_ascii=False, indent=1)
        key = hashlib.sha1('\n'.join((self.CORRECT_PROMPT, transcript, sources, note, listed)).encode('utf-8')).hexdigest()[:16]
        path = work / 'quality.json' if work else None
        cache = json.loads(path.read_text(encoding='utf-8')) if path and path.exists() else {}
        entry = cache.get(name, {})
        if entry.get('key') == key:
            return entry.get('edits', [])
        prompt = self.CORRECT_PROMPT.format(transcript=transcript[:120000], sources=sources[:200000] or '(none)', note=note[:120000],
                                            findings=listed)
        reply, _ = self._call([{"type": "text", "text": prompt}], (4096, 8192), model=self.SUMMARY_MODEL)
        found = _parse_json(reply) if reply else None
        edits = found.get('edits') if isinstance(found, dict) and isinstance(found.get('edits'), list) else []
        if path:
            cache = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
            cache[name] = {'key': key, 'edits': edits}
            vu.save_json(path, cache)
        return edits

    def check_runs(self) -> int:
        """How many times a note is checked, the majority deciding (the models allow no temperature 0, so one check differs a little
        from the next). The larger model answers the same way each time, so once is enough (env CHECK_RUNS sets it); the smaller
        one differs enough to need three."""
        try:
            return max(1, int(os.environ['CHECK_RUNS']))
        except (KeyError, ValueError):
            return 3 if 'haiku' in str(self.CHECK_MODEL) else 1

    def key_points(self, work: Optional[Path], name: str, transcript: str) -> List[str]:
        """The key points of a talk, listed from the transcript alone (so that what the note leaves out is measured against what was
        said, not against what the note happens to cover). Made once per talk: cached in the work folder and in memory."""
        key = hashlib.sha1('\n'.join((self.KEYPOINTS_PROMPT, transcript)).encode('utf-8')).hexdigest()[:16]
        memory = self.__dict__.setdefault('_points', {})
        if key in memory:
            return memory[key]
        path = work / 'quality.json' if work else None
        cache = json.loads(path.read_text(encoding='utf-8')) if path and path.exists() else {}
        entry = cache.get(f"{name}#keypoints", {})
        if entry.get('key') == key and entry.get('points'):
            memory[key] = entry['points']
            return entry['points']
        points = []
        for attempt in range(2):
            reply, _ = self._call([{"type": "text", "text": self.KEYPOINTS_PROMPT.format(transcript=transcript[:120000])}],
                                  self.CHECK_STEPS, model=self.CHECK_MODEL)
            found = _parse_json(reply) if reply else None
            if isinstance(found, dict) and isinstance(found.get('key_points'), list):
                points = [str(p).strip() for p in found['key_points'] if str(p).strip()][:30]
            if points:
                break
        if points:
            memory[key] = points
            if path:
                cache = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
                cache[f"{name}#keypoints"] = {'key': key, 'points': points}
                vu.save_json(path, cache)
        return points

    @staticmethod
    def _same_claim(a: str, b: str) -> bool:
        """Whether two findings quote the same statement of the note (they quote it loosely, so by shared words)."""
        words = lambda t: set(re.findall(r'[a-z0-9][a-z0-9-]{2,}', t.lower()))
        x, y = words(a), words(b)
        return bool(x and y) and len(x & y) / len(x | y) >= 0.4

    def vote(self, runs: List[Dict[str, Any]], count: int) -> Tuple[List[bool], List[Dict[str, str]]]:
        """The result most of the checks agree on. `runs` are the parsed replies; `count` the number of key points. A key point is in
        the note when at least half the runs say so; a finding stands when more than half the runs make it (the same statement,
        however it is quoted), with the problem most of them name."""
        k = len(runs)
        given = [sum(1 for r in runs if n in r['given']) for n in range(1, count + 1)]
        in_note = [g * 2 >= k for g in given]
        groups: List[List[Dict[str, str]]] = []
        for r in runs:
            taken = set()
            for f in r['findings']:
                for i, g in enumerate(groups):
                    if i not in taken and self._same_claim(f['claim'], g[0]['claim']):
                        g.append(f)
                        taken.add(i)
                        break
                else:
                    groups.append([f])
                    taken.add(len(groups) - 1)
        findings = []
        for g in groups:
            if len(g) * 2 > k:
                problem = max(self.PROBLEMS, key=lambda p: sum(1 for f in g if f['problem'] == p))
                findings.append(next(f for f in g if f['problem'] == problem))
        return in_note, findings

    def check_note(self, work: Path, name: str, transcript: str, note: str, sources: str = '') -> Optional[Dict[str, Any]]:
        """The note checked by the check model, for any subject. `note` is what was written from the speech (introduction,
        what was said, Q&A, summary, takeaways); `sources` is what it may also draw on and is not checked (slide readings, the
        abstract). The talk's key points are listed from the transcript alone (key_points); the check says whether the note or
        sources give each (misheard words judged by meaning) and finds the note's statements neither the transcript nor the
        sources support, each with its problem. The check runs check_runs() times and the majority decides, because the model
        answers a little differently each time. Returns {completeness, unsupported, key_points, missing, unsupported_list,
        findings}, cached in the work folder by content; None on failure."""
        if len(transcript.split()) < 50:
            return None
        points = self.key_points(work, name.split('#')[0], transcript)
        if not points:
            logger.warning(f"        key points of {name} could not be listed: no quality scores for this note")
            return None
        listed = '\n'.join(f"{i}. {p}" for i, p in enumerate(points, 1))
        key = hashlib.sha1('\n'.join((self.QUALITY_PROMPT, str(self.CHECK_MODEL), str(self.check_runs()), transcript, sources, note,
                                      listed)).encode('utf-8')).hexdigest()[:16]
        path = work / 'quality.json' if work else None
        cache = json.loads(path.read_text(encoding='utf-8')) if path and path.exists() else {}
        if cache.get(name, {}).get('key') == key:
            return cache[name]
        prompt = self.QUALITY_PROMPT.format(transcript=transcript[:120000], sources=sources[:200000] or '(none)', note=note[:120000],
                                            points=listed)

        def one_run(_: int) -> Optional[Dict[str, Any]]:
            for attempt in range(2):          # a reply that cannot be used (no JSON, no key points) is asked for once more
                reply, _ok = self._call([{"type": "text", "text": prompt}], self.CHECK_STEPS, model=self.CHECK_MODEL)
                found = _parse_json(reply) if reply else None
                if isinstance(found, dict) and isinstance(found.get('key_points'), list) and found['key_points']:
                    given = {int(p['n']) for p in found['key_points']
                             if isinstance(p, dict) and str(p.get('n', '')).isdigit() and p.get('in_note')}
                    # a finding counts only with the note's words and a problem named after the evidence was written down
                    findings = [{k: str(u.get(k) or '').strip() for k in ('claim', 'problem', 'transcript', 'sources')}
                                for u in (found.get('unsupported') or [])
                                if isinstance(u, dict) and str(u.get('claim') or '').strip() and u.get('problem') in self.PROBLEMS]
                    return {'given': given, 'findings': findings}
            return None

        runs_wanted = self.check_runs()
        with ThreadPoolExecutor(max_workers=runs_wanted) as pool:
            runs = [r for r in pool.map(one_run, range(runs_wanted)) if r]
        if not runs:
            logger.warning(f"        note check of {name} failed: no quality scores for this note")
            return None
        in_note, findings = self.vote(runs, len(points))
        missing = [p for p, ok in zip(points, in_note) if not ok]
        unsupported = [f"{u['claim']} ({u['problem']}" + (f"; said: {u['transcript']})" if u['transcript'] else ')') for u in findings]
        result = {'key': key, 'completeness': round(1 - len(missing) / len(points), 2), 'unsupported': len(unsupported),
                  'key_points': len(points), 'missing': missing, 'unsupported_list': unsupported, 'findings': findings,
                  'runs': len(runs)}
        if path:
            cache = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
            cache[name] = result
            vu.save_json(path, cache)
        return result

    def write_panel(self, out: Path, video: Path, seg: Dict[str, Any], part: Dict[str, Any], talks: List[Dict[str, Any]],
                    pairs: str, number: int) -> Tuple[str, str]:
        """A note of its own for a panel discussion, readable without the rest of the session: the panelists with their affiliation,
        a link to their talk and a few sentences on it, a summary of the discussion, and every question with who asked and who
        answered. Returns (note name, summary of the discussion)."""
        title = seg.get('session_title') or video.stem
        slug = '_'.join(re.sub(r'[^\w\s-]', '', video.stem).split()[:8])
        name = sanitize_filename(f"{number:02d}_Panel_discussion_{slug}", 120)
        summary = self._summarise_section('a panel discussion (given as question and answer pairs)', pairs, title,
                                          length='1 paragraph on the main themes, and where the panelists agreed or disagreed',
                                          names=self.names)
        panelists = [t for t in talks if t.get('speaker')]
        md = ['---', f"session: {_yaml(title)}", "type: panel discussion", f"source_video: {_yaml(video.name)}",
              f"start_time: \"{vu.fmt_time(part['start'])}\"", f"end_time: \"{vu.fmt_time(part['end'])}\"",
              f"chairs: {_yaml(', '.join(seg.get('chairs') or []) or 'not identified')}",
              f"panelists: {_yaml(', '.join(t['speaker'] for t in panelists))}",
              f"whisper_model: {self.whisper_model}", f"processing_date: {datetime.now().strftime('%Y-%m-%d')}", '---\n',
              f"# Panel discussion: {title}\n",
              f"**Recording**: {video.name}, {vu.fmt_time(part['start'])} to {vu.fmt_time(part['end'])}"]
        if seg.get('chairs'):
            md.append(f"\n**Chairs**: {', '.join(seg['chairs'])}")
        md.append('\n## Panelists and their talks\n')
        for t in panelists:
            who = t['speaker'] + (f" ({t['affiliation']})" if t.get('affiliation') else '')
            md.append(f"### {who}\n")
            md.append(f"**Talk**: {t['title'] or 'untitled'} (note {t['name']}.md in this folder)\n")
            if t.get('summary'):
                md.append(t['summary'] + '\n')
        if summary:
            md += ['## Summary of the discussion\n', summary + '\n']
        md += ['## Questions and answers\n', pairs + '\n']
        (out / f"{name}.md").write_text(no_dashes('\n'.join(md)), encoding='utf-8')
        return name, summary

    def write_overview(self, out: Path, video: Path, seg: Dict[str, Any], talks: List[Dict[str, Any]],
                       segments: List[Dict[str, Any]], info: Dict[str, Any],
                       loose: Optional[List[Tuple[vu.SlideSegment, Dict[str, Any]]]] = None,
                       warnings: Optional[List[str]] = None) -> List[str]:
        """The session overview, and a note of its own for each panel discussion. Returns the names of the panel notes.
        `warnings` (see split_warnings) are listed in the overview for a person to check."""
        title = seg.get('session_title') or video.stem
        other, panels = [], []
        for p in seg['parts']:
            if p['type'] == 'panel':
                pairs = self._qa_section('a panel discussion, with questions to all speakers', self.turns(segments, p['start'], p['end']),
                                         title)
                if not pairs:
                    continue
                name, gist = self.write_panel(out, video, seg, p, talks, pairs, len(talks) + len(panels) + 1)
                panels.append(name)
                summary = (gist + '\n\n' if gist else '') + f"The panelists, their talks and every question and answer: note {name}.md in this folder"
            elif p['type'] == 'moderation':
                text = vu.text_between(segments, p['start'], p['end'])
                summary = self._summarise_section('remarks by the session chair or moderator', text, title, length='1 short paragraph',
                                                  names=self.names)
            else:
                continue
            if summary:
                other.append((p, summary))
        md = ['---', f"session: {_yaml(title)}", f"source_video: {_yaml(video.name)}",
              f"duration: \"{vu.fmt_time(info['duration'])}\"", f"num_talks: {len(talks)}",
              f"chairs: {_yaml(', '.join(seg.get('chairs') or []) or 'not identified')}",
              f"processing_date: {datetime.now().strftime('%Y-%m-%d')}", '---\n',
              f"# {title}\n", f"**Recording**: {video.name} ({vu.fmt_time(info['duration'])})"]
        if seg.get('chairs'):
            md.append(f"\n**Chairs**: {', '.join(seg['chairs'])}")
        md.append('\n## Talks\n')
        md.append('| # | Time | Speaker | Title | Slides | Abstract | Note completeness | Transcript confidence |')
        md.append('|---|---|---|---|---|---|---|---|')
        for t in talks:
            q, c = t.get('quality'), t.get('confidence')
            md.append(f"| {t['number']} | {vu.fmt_time(t['start'])} | {t['speaker'] or 'not identified'} | "
                      f"{(t['title'] or 'untitled').replace('|', '/')} (note {t['name']}.md) | {t['slides']} | {t['abstract'] or ''} | "
                      f"{format(q['completeness'], '.0%') if q else ''} | {format(c, '.0%') if c is not None else ''} |")
        md.append('')
        for p, summary in other:
            label = 'Panel discussion' if p['type'] == 'panel' else 'Moderation'
            md += [f"## {label} [{vu.fmt_time(p['start'])} to {vu.fmt_time(p['end'])}]\n", summary + '\n']
        if loose:
            md.append('## Slides shown outside the talks\n')
            for s, r in loose:
                md.append(f"### [{vu.fmt_time(s.start)}] {r.get('key_point') or 'Slide'}\n")
                if (r.get('text') or '').strip():
                    md.append(self._demote(r['text'].strip()) + '\n')
        if warnings:
            md += ['## To check in the split of this session\n', 'The split into talks is made automatically; these points look odd:\n']
            md += [f"- {w}" for w in warnings] + ['']
        (out / '00_Session_Overview.md').write_text(no_dashes('\n'.join(md)), encoding='utf-8')
        return panels

    def write_debug(self, work: Path, out: Path, slides: List[vu.SlideSegment], pages: List[Path], talk_of: Dict[int, Dict]) -> None:
        """A contact sheet of the detected slides with their times and talk numbers, for checking the segmentation by eye."""
        from PIL import Image, ImageDraw
        tiles = []
        for s, p in zip(slides, pages):
            if not p.exists():
                continue
            im = Image.open(p).convert('RGB')
            im.thumbnail((320, 240))
            tile = Image.new('RGB', (320, im.height + 16), 'white')
            tile.paste(im, (0, 16))
            label = f"{s.index + 1}  {vu.fmt_time(s.start)}  talk {talk_of.get(s.index, {}).get('_n', '?')}"
            ImageDraw.Draw(tile).text((3, 2), label, fill='red')
            tiles.append(tile)
        if not tiles:
            return
        cols, h = 6, max(t.height for t in tiles)
        for k in range(0, len(tiles), 48):
            chunk = tiles[k:k + 48]
            rows = (len(chunk) + cols - 1) // cols
            sheet = Image.new('RGB', (cols * 322, rows * (h + 2)), (90, 90, 90))
            for j, t in enumerate(chunk):
                sheet.paste(t, ((j % cols) * 322, (j // cols) * (h + 2)))
            sheet.save(work / f"debug_slides_{k // 48 + 1}.jpg", quality=85)

    # ── checks on the split ──────────────────────────────────────────────────────────────────
    MIN_TALK_SECONDS = 240          # a talk shorter than this is probably part of another talk or of the chair's remarks
    FEW_SLIDES = 3                  # a talk of FEW_SLIDES_SECONDS or more with fewer slides than this is suspect
    FEW_SLIDES_SECONDS = 600
    MIN_WORDS_PER_MINUTE = 40       # normal speech is about 120 to 160; a talk below this has hardly any speech in it

    @classmethod
    def split_warnings(cls, parts: List[Dict[str, Any]], slides: List[vu.SlideSegment], talk_of: Dict[int, Dict[str, Any]],
                       segments: List[Dict[str, Any]], abstracts: Optional[List[Dict[str, Any]]] = None) -> List[str]:
        """What looks wrong in the split of a session into talks, so that a person can check it (the split is the model's reading of
        the video and no later step corrects it): a talk that is very short, has no or few slides or almost no speech, has no
        identified speaker or the same speaker as another talk; a slide that stays up across the boundary of two talks; and a number
        of talks that differs from the abstracts the book lists for the session."""
        out: List[str] = []
        talks: Dict[int, Dict[str, Any]] = {}
        for p in parts:
            if p['type'] == 'talk' and p.get('talk'):
                t = talks.setdefault(p['talk'], {'seconds': 0.0, 'words': 0, 'part': p})
                t['seconds'] += p['end'] - p['start']
                t['words'] += len(vu.text_between(segments, p['start'], p['end']).split())
        if not talks:
            return ['no talk was found in this session: the whole recording is taken as moderation or discussion']
        shown = {n: sum(1 for s in slides if talk_of.get(s.index, {}).get('_n') == n) for n in talks}
        for n, t in sorted(talks.items()):
            minutes, speaker = t['seconds'] / 60, (t['part'].get('speaker') or '').strip()
            who = f"talk {n} ({speaker or 'speaker not identified'}, at {vu.fmt_time(t['part']['start'])})"
            if not speaker:
                out.append(f"{who}: the speaker was not identified")
            if t['seconds'] < cls.MIN_TALK_SECONDS:
                out.append(f"{who} lasts only {minutes:.1f} minutes: it may be a part of another talk, or the chair's remarks")
            if shown[n] == 0 and t['seconds'] >= cls.MIN_TALK_SECONDS:
                out.append(f"{who} has no slides in {minutes:.0f} minutes")
            elif 0 < shown[n] < cls.FEW_SLIDES and t['seconds'] >= cls.FEW_SLIDES_SECONDS:
                out.append(f"{who} has only {shown[n]} slides in {minutes:.0f} minutes")
            if t['seconds'] >= 60 and t['words'] / minutes < cls.MIN_WORDS_PER_MINUTE:
                out.append(f"{who} has almost no speech ({t['words'] / minutes:.0f} words a minute)")
        # one person may chair and speak, or give two talks; the same speaker is suspect only where one talk looks cut in two: the
        # second talk follows the first with nothing between (no moderation, no Q&A) and has a similar title, or a missing one
        words = lambda t: set(re.findall(r'[a-z0-9]{4,}', (t or '').lower()))
        name_of = lambda p: re.sub(r'\s+', ' ', re.sub(r'\b(dr|prof|professor|md|phd)\b\.?', '', (p.get('speaker') or '').lower())).strip()
        in_order = sorted(parts, key=lambda p: p['start'])
        for p, q in zip(in_order, in_order[1:]):
            if p['type'] == q['type'] == 'talk' and p['talk'] != q['talk'] and name_of(p) and name_of(p) == name_of(q):
                a, b = words(p.get('title')), words(q.get('title'))
                if not a or not b or len(a & b) / len(a | b) >= 0.5:
                    out.append(f"talks {p['talk']} and {q['talk']} follow each other with the same speaker ({name_of(p)}) and a similar title: "
                               f"one talk may have been split in two")
        ordered = sorted((p for p in parts if p['type'] in ('talk', 'qa')), key=lambda p: p['start'])
        for p, q in zip(ordered, ordered[1:]):
            if p['talk'] != q['talk'] and abs(p['end'] - q['start']) < 1.0:
                for s in slides:
                    for a, b in s.visits:
                        if a < q['start'] - 10 and b > q['start'] + 10:
                            out.append(f"the slide shown at {vu.fmt_time(a)} stays on screen until {vu.fmt_time(b)}, across the boundary between "
                                       f"talk {p['talk']} and talk {q['talk']} at {vu.fmt_time(q['start'])}")
                            break
        if abstracts:
            listed = {str(a['number']).upper() for a in abstracts}
            matched = {str(t['part'].get('abstract_number')).upper() for t in talks.values() if t['part'].get('abstract_number')}
            if len(talks) != len(abstracts) or listed - matched:
                left = sorted(listed - matched)
                out.append(f"the abstract book lists {len(abstracts)} oral abstracts for this session, the split has {len(talks)} talks"
                           + (f"; no talk was matched to abstract {', '.join(left)}" if left else ''))
        return out

    # ── one video ────────────────────────────────────────────────────────────────────────────
    @staticmethod
    def assign_slides(slides: List[vu.SlideSegment], parts: List[Dict[str, Any]],
                      ocr: Optional[List[str]] = None) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, Dict[str, Any]]]:
        """Which talk each slide belongs to: the talk part (or its Q&A) its first visit falls in. A slide shown while the chair speaks
        goes to the next talk (starting within a minute) when it is the last slide shown before it, or its text names that talk's speaker
        or most of its title (its title and disclosure slides, put up during the introduction), and to
        the talk just ended when it is the first slide after its end (a closing thank-you slide left up). Other moderation slides (a
        session title card, an agenda, a sponsor slide) are listed in the overview; slides outside every part go to the nearest talk.
        Returns (talk number to its part, slide index to its talk part with '_n' set)."""
        talk_parts = [p for p in parts if p.get('talk')]
        talks_meta: Dict[int, Dict[str, Any]] = {}
        for p in parts:
            if p['type'] == 'talk' and p.get('talk') and p['talk'] not in talks_meta:
                talks_meta[p['talk']] = dict(p)
        for p in talk_parts:
            talks_meta.setdefault(p['talk'], dict(p))
        starts = sorted(s.start for s in slides)

        def names_talk(text: str, p: Dict[str, Any]) -> bool:
            words = set(re.findall(r'[a-z]{4,}', text.lower()))
            surname = (p.get('speaker') or '').split()[-1:] if p.get('speaker') else []
            if surname and len(surname[0]) >= 4 and surname[0].lower() in words:
                return True
            title = set(re.findall(r'[a-z]{5,}', (p.get('title') or '').lower()))
            return len(title) >= 2 and len(title & words) >= 0.5 * len(title)
        talk_of: Dict[int, Dict[str, Any]] = {}
        for s in slides:
            mid = s.start + min(5.0, (s.visits[0][1] - s.visits[0][0]) / 2)
            inside = [p for p in talk_parts if p['start'] <= mid < p['end']]
            in_other = [p for p in parts if not p.get('talk') and p['start'] <= mid < p['end']]
            if in_other and not inside:
                nxt = [p for p in talk_parts if p['type'] == 'talk' and 0 <= p['start'] - s.start <= 60
                       and (not any(s.start < t < p['start'] for t in starts)
                            or (ocr is not None and names_talk(ocr[s.index], talks_meta.get(p['talk'], p))))]
                prev = [p for p in talk_parts if 0 <= s.start - p['end'] <= 15
                        and not any(p['end'] <= t < s.start for t in starts)]
                if nxt:
                    inside = nxt[:1]
                elif prev:
                    inside = prev[-1:]
                else:
                    continue
            if not inside and talk_parts:
                inside = [min(talk_parts, key=lambda p: min(abs(p['start'] - mid), abs(p['end'] - mid)))]
            if inside:
                n = inside[0]['talk']
                m = dict(talks_meta[n])
                m['_n'] = n
                own = [p for p in talk_parts if p['talk'] == n]
                m['_within'] = (min(p['start'] for p in own), max(p['end'] for p in own))
                talk_of[s.index] = m
        return talks_meta, talk_of

    def process_video(self, video: Path, skip_existing: bool = True, reuse_segments: bool = False) -> bool:
        t_start = time.time()
        out, work = self.session_dirs(video)
        if skip_existing and (out / '00_Session_Overview.md').exists() and not reuse_segments:
            logger.info(f"Skipping {video.name}: already processed (use --no-skip to redo)")
            return True
        logger.info(f"Processing {video.name}")
        try:
            layout, slides, info = self.stage_slides(video, work)
            pages = self.stage_pages(video, work, layout, slides)
            ocr = self.stage_ocr(work, pages)
            abstracts = self.index.for_session(video.stem) if self.index else []
            if abstracts:
                logger.info(f"        abstract book: {len(abstracts)} oral abstracts for this session")
            segments = self.stage_transcript(video, work, self._vocabulary(abstracts), slides, ocr)
            self.write_transcript_md(out, video.stem, segments)
            seg = self.stage_talks(video, out, work, slides, ocr, segments, info, abstracts, reuse_segments)
            session_title = seg.get('session_title') or video.stem
            self.names = self._session_names(seg)
            self.speaker_voices(video, work, seg, segments, info['duration'])
            sentences = vu.sentences(segments)

            talks_meta, talk_of = self.assign_slides(slides, seg['parts'], ocr)
            warnings = self.split_warnings(seg['parts'], slides, talk_of, segments, abstracts)
            for w in warnings:
                logger.warning(f"        check the split: {w}")

            readings = self.stage_read(work, slides, pages, ocr, sentences, talk_of, session_title)
            logger.info("  [7/7] Writing PDFs and notes")
            written = []
            for n in sorted(talks_meta):
                idx = [s.index for s in slides if talk_of.get(s.index, {}).get('_n') == n]
                written.append(self.write_talk(out, video, session_title, n, talks_meta[n], seg['parts'], slides, idx, pages,
                                               readings, segments, ocr, work))
            # names found on the title slides spell the panel and moderation summaries
            self.names = self._session_names({'chairs': seg.get('chairs'), 'parts': [
                {'talk': w['number'], 'speaker': w['speaker'], 'title': w['title'], 'affiliation': talks_meta[w['number']].get('affiliation')}
                for w in written]})
            loose = [(s, readings[s.index]) for s in slides if s.index not in talk_of and not readings[s.index].get('error')]
            panels = self.write_overview(out, video, seg, written, segments, info, loose, warnings)
            # notes of an earlier run whose talks or titles changed would sit beside the new ones, and the session folder holds
            # only the notes, their PDFs and the transcript (contact sheets of earlier runs go): remove the rest
            keep = {w['name'] for w in written} | set(panels)
            for old in list(out.glob('[0-9][0-9]_*.md')) + list(self.pdf_dir(out).glob('[0-9][0-9]_*.pdf')):
                if old.stem not in keep and not old.name.startswith('00_'):
                    old.unlink(missing_ok=True)
            for old in list(out.glob('_debug_slides_*.jpg')) + list(out.glob('*.segments.json')) + list(out.glob('*.pdf')):
                old.unlink(missing_ok=True)
            # and the quality checks of notes that no longer exist (a note's draft check and corrections are "<name>#...")
            qpath = work / 'quality.json'
            if qpath.exists():
                checks = json.loads(qpath.read_text(encoding='utf-8'))
                if {k.split('#')[0] for k in checks} - keep:
                    vu.save_json(qpath, {k: v for k, v in checks.items() if k.split('#')[0] in keep})
            if self.debug:
                self.write_debug(work, out, slides, pages, talk_of)
            self._log(video, info, len(slides), len(written), 'OK' + (f', {len(warnings)} to check' if warnings else ''),
                      time.time() - t_start)
            logger.info(f"Done: {len(written)} talks, {len(slides)} slides -> {out}")
            return True
        except Exception as exc:
            logger.exception(f"Failed on {video.name}: {exc}")
            self._log(video, {'duration': 0}, 0, 0, f'FAILED: {type(exc).__name__}', time.time() - t_start)
            return False

    def _log(self, video: Path, info: Dict[str, Any], slides: int, talks: int, status: str, seconds: float) -> None:
        with open(self.processing_log_path, 'a', encoding='utf-8') as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}\t{video.name}\t{info.get('duration', 0) / 60:.0f}\t{slides}\t{talks}\t{status}\t{seconds:.0f}\n")

    def process_all(self, skip_existing: bool = True, reuse_segments: bool = False) -> None:
        videos = self.list_videos()
        logger.info(f"{len(videos)} videos")
        ok = 0
        for k, v in enumerate(videos, 1):
            logger.info(f"=== [{k}/{len(videos)}] ===")
            ok += self.process_video(v, skip_existing, reuse_segments)
        logger.info(f"Finished: {ok}/{len(videos)} videos processed")


def main():
    ap = argparse.ArgumentParser(description='Conference session videos to slide PDFs and markdown notes')
    ap.add_argument('--input', help='folder of session videos (or one video)')
    ap.add_argument('--single', help='process one video')
    ap.add_argument('--output', default='output_videos')
    ap.add_argument('--abstract-book', help='abstract book PDF, used to name talks and add their abstracts')
    ap.add_argument('--recursive', action='store_true', help='also look in sub-folders (Day1, Day2 ...)')
    ap.add_argument('--whisper-model', default='small', choices=['tiny', 'base', 'small', 'medium', 'large-v3'],
                    help="speech model: 'small' (default) runs at about 1/4 of real time on a laptop CPU; 'medium' is more accurate and about 3x slower")
    ap.add_argument('--language', default=None, help="spoken language as a two letter code (en, de, fr ...); by default it is "
                    "detected for each video. The notes are written in English whatever the language spoken.")
    ap.add_argument('--sample-fps', type=float, default=vu.SAMPLE_FPS, help='frames per second sampled for slide detection')
    ap.add_argument('--reuse-segments', action='store_true', help='reuse the cached talk segmentation when rebuilding the notes after a pipeline change')
    ap.add_argument('--no-skip', action='store_true', help='redo videos that already have output')
    ap.add_argument('--debug', action='store_true', help='also write contact sheets of the detected slides')
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    if not args.input and not args.single:
        ap.error('give --input or --single')
    if os.name == 'nt':
        # a batch runs for hours: keep Windows from going to sleep while this process runs (the screen may still turn off)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    src = validate_path(args.single or args.input, must_exist=True)
    out = validate_output_path(args.output)
    book = str(validate_path(args.abstract_book, must_exist=True, allow_dir=False)) if args.abstract_book else None
    pipe = VideoPipeline(str(src if args.input is None else validate_path(args.input)), str(out), book, args.recursive,
                         args.whisper_model, args.sample_fps, args.debug, args.language)
    if args.single:
        pipe.process_video(src, skip_existing=not args.no_skip, reuse_segments=args.reuse_segments)
    else:
        pipe.process_all(skip_existing=not args.no_skip, reuse_segments=args.reuse_segments)


if __name__ == '__main__':
    main()
