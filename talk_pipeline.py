"""
Scientific Talk Processing Pipeline with Vision Analysis
Converts multi-slide presentation PDFs (screenshot-based) to structured markdown using AI-powered vision analysis.

Designed for AACR 2026 conference talks where PDFs contain slide screenshots (no extractable text).
Uses batch Vision AI processing to extract slide content and generate narrative summaries.
"""

import os
import re
import html
import json
import time
import base64
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load credentials and shared auth
from pipeline_security import validate_path, validate_output_path, sanitize_filename
from auth import get_anthropic_client as _get_shared_client, LazyModel
from anthropic_helpers import first_text


class TalkPipeline:
    """Pipeline for processing multi-slide scientific talk PDFs into structured markdown.

    Each talk PDF contains slide screenshots (pure images, no extractable text).
    Uses batch Vision AI to extract content from slides and generate summaries.
    """

    VISION_MODEL = LazyModel("sonnet", "VISION_MODEL")
    SLIDE_WORKERS = 4                   # slides of one talk read at the same time (one model call per slide)
    RENDER_DPI = 150
    MAX_IMAGE_DIMENSION = 1568
    SLIDE_MAX_TOKENS_STEPS = (8192, 16384)         # output limits tried in turn when a slide's reply is cut off (only the tokens used are billed)
    HEADER_MAX_TOKENS_STEPS = (1024, 2048)
    HEADER_SLIDES = 3                   # the title and the speaker are read from the first slides ...
    HEADER_SLIDES_WIDE = 8              # ... and, when those give neither, from this many
    RETRY_WAITS = (10, 30, 90)          # seconds before each new try when the model service fails or is unavailable
    MAX_TOKENS_SUMMARY = 2048
    MAX_TOKENS_TAKEAWAYS = 1024
    SUMMARY_PART_CHARS = 40000          # slide text sent to one summary call; a longer talk is summarised in parts that are then combined
    NOT_STATED = 'not stated on the first slides'

    NAMING_SCHEMES = {
        'default': 'talk_{talk_number}_{session_code}_{speaker}_{title_slug}',
        'detailed': 'talk_{session_code}_{speaker}_{title_slug}',
        'dated': '{date}_{session_code}_{speaker}_{title_slug}',
    }

    def __init__(self, talks_folder: str, metadata_excel: Optional[str] = None, output_dir: str = "output_talks",
                 recursive: bool = False, naming: str = "default"):
        self.talks_folder = Path(talks_folder)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self._recursive = recursive
        self._naming = naming

        self.processing_log_path = self.output_dir / "processing_log.txt"
        self._init_processing_log()

        self._existing_files = set(f.stem for f in self.output_dir.glob("*.md"))
        # Build O(1) lookup for processed talk keys (talk_number + session_code)
        self._processed_keys = set()
        for f in self._existing_files:
            match = re.match(r'^talk_(\d+)_([A-Z0-9]+)_', f, re.IGNORECASE)
            if match:
                self._processed_keys.add(f"{match.group(1)}_{match.group(2)}")

        # The abstracts workbook is optional: without it (or with one that cannot be read) a talk is processed from its slides alone.
        self.metadata_excel = Path(metadata_excel) if metadata_excel else None
        self.metadata_df = None
        self._load_metadata()

        self._client = None

        conda_prefix = os.environ.get('CONDA_PREFIX')
        if conda_prefix and not os.environ.get('TESSDATA_PREFIX'):
            tessdata_dir = os.path.join(conda_prefix, 'Library', 'share', 'tessdata')
            if os.path.exists(tessdata_dir):
                os.environ['TESSDATA_PREFIX'] = tessdata_dir

    def _load_metadata(self):
        """Load abstracts metadata from Excel, when a workbook was given and can be read."""
        if self.metadata_excel is None:
            logger.info("No abstracts workbook given: talks are processed from their slides alone")
            return
        try:
            import pandas as pd
            self.metadata_df = pd.read_excel(self.metadata_excel, sheet_name='Sheet1')
            logger.info(f"Loaded metadata: {len(self.metadata_df)} rows")
        except Exception as e:
            logger.warning(f"Could not load metadata: {e}")
            self.metadata_df = None

    def _init_processing_log(self):
        """Initialize the processing log file with header if needed."""
        if not self.processing_log_path.exists() or self.processing_log_path.stat().st_size == 0:
            with open(self.processing_log_path, 'w', encoding='utf-8') as f:
                f.write("TIMESTAMP\tTALK_NUM\tSESSION\tSPEAKER\tSLIDES\tOCR_CHARS\t"
                        "CONTENT_CHARS\tSUMMARY_CHARS\tABSTRACT_MATCH\tQUALITY\tASSESSMENT\tSTATUS\n")

    def log_processing(self, file_info: Dict, num_slides: int, ocr_chars: int,
                       content_chars: int, summary_chars: int,
                       abstract_matched: bool, quality_scores: Optional[Dict],
                       status: str):
        """Log processing results for a single talk."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        quality = quality_scores['overall'] if quality_scores else ''
        assessment = quality_scores['assessment'] if quality_scores else ''
        entry = (f"{timestamp}\t{file_info['talk_number']}\t{file_info['session_code']}\t"
                 f"{file_info['speaker_last_name']}\t{num_slides}\t{ocr_chars}\t"
                 f"{content_chars}\t{summary_chars}\t"
                 f"{'Yes' if abstract_matched else 'No'}\t{quality}\t{assessment}\t{status}\n")
        with open(self.processing_log_path, 'a', encoding='utf-8') as f:
            f.write(entry)

    def get_anthropic_client(self):
        """Get configured Anthropic client instance (cached via shared auth module)."""
        if self._client is not None:
            return self._client
        try:
            self._client = _get_shared_client()
        except RuntimeError:
            logger.error("API credentials not found")
            return None
        return self._client

    def list_talk_files(self) -> List[Path]:
        """List all PDF files in the talks folder."""
        if self._recursive:
            pdf_files = sorted(self.talks_folder.rglob("*.pdf"))
        else:
            pdf_files = sorted(self.talks_folder.glob("*.pdf"))
        logger.info(f"Found {len(pdf_files)} talk PDFs")
        return pdf_files

    def parse_filename(self, pdf_path: Path) -> Dict[str, str]:
        """Parse talk filename into components.

        Expected format: NN_SESSION_Speaker_Title.pdf
        e.g., 04_ED03_C.Bunne_Toward virtual patients with multimodal foundation models.pdf
        """
        stem = pdf_path.stem
        parts = stem.split('_', 3)

        result = {
            'talk_number': parts[0] if len(parts) >= 1 else '',
            'session_code': parts[1] if len(parts) >= 2 else '',
            'speaker': parts[2] if len(parts) >= 3 else '',
            'title': parts[3] if len(parts) >= 4 else stem,
        }

        speaker = result['speaker']
        name_parts = speaker.replace('-', ' ').split('.')
        result['speaker_last_name'] = name_parts[-1].strip() if name_parts else speaker
        result['speaker_formatted'] = speaker.replace('.', '. ').replace('  ', ' ').strip()

        return result

    def match_abstract(self, file_info: Dict) -> Optional[Dict]:
        """Match a talk to its abstract in the metadata Excel by speaker name and title keywords."""
        if self.metadata_df is None:
            return None

        import pandas as pd
        last_name = file_info['speaker_last_name']
        title_from_file = file_info.get('title', '')

        matches = self.metadata_df[
            self.metadata_df['Abstract Authors'].str.contains(last_name, case=False, na=False)
        ]

        if matches.empty:
            return None

        title_words = [w.lower() for w in title_from_file.split() if len(w) > 3]

        def _score_title(abstract_title):
            clean_title = re.sub(r'<[^>]+>', '', str(abstract_title)).lower()
            return sum(1 for w in title_words if w in clean_title)

        matches = matches.copy()
        matches['_match_score'] = matches['Abstract Title'].apply(_score_title)
        best_idx = matches['_match_score'].idxmax()
        best_score = matches.loc[best_idx, '_match_score']
        best_row = matches.loc[best_idx]

        if best_score >= 2:
            def clean_html(val):
                if pd.isna(val):
                    return None
                return html.unescape(re.sub(r'<[^>]+>', '', str(val)))

            return {
                'abstract_title': clean_html(best_row['Abstract Title']),
                'abstract_text': clean_html(best_row['Abstract Text']),
                'abstract_number': str(best_row['Abstract Number']) if pd.notna(best_row['Abstract Number']) else None,
                'authors': clean_html(best_row['Abstract Authors']),
                'companies': clean_html(best_row['Abstract Companies']),
                'session_title': str(best_row['Session Title']) if pd.notna(best_row['Session Title']) else None,
                'start_time': str(best_row['Start']) if pd.notna(best_row['Start']) else None,
                'abstract_url': str(best_row['AbstractUrl']) if pd.notna(best_row['AbstractUrl']) else None,
                'match_score': best_score,
            }

        return None

    def ocr_slide_images(self, slide_images: List[Any]) -> List[str]:
        """Run OCR on each slide image to extract text as RAG context for Vision AI."""
        try:
            import pytesseract

            ocr_texts = []
            for img in slide_images:
                text = pytesseract.image_to_string(img)
                ocr_texts.append(text.strip())

            total_chars = sum(len(t) for t in ocr_texts)
            non_empty = sum(1 for t in ocr_texts if len(t) > 20)
            logger.info(f"OCR complete: {total_chars} chars from {non_empty}/{len(slide_images)} slides with content")
            return ocr_texts

        except ImportError:
            logger.warning("pytesseract not installed — skipping OCR pre-pass")
            return [""] * len(slide_images)
        except Exception as e:
            logger.warning(f"OCR failed: {e} — proceeding without OCR context")
            return [""] * len(slide_images)

    def encode_image_to_base64(self, image, format="JPEG") -> Tuple[Optional[str], Optional[str]]:
        """Convert PIL Image to base64 string for API, resizing if needed."""
        try:
            from PIL import Image

            width, height = image.size
            if max(width, height) > self.MAX_IMAGE_DIMENSION:
                scale = self.MAX_IMAGE_DIMENSION / max(width, height)
                image = image.resize((int(width * scale), int(height * scale)), Image.Resampling.LANCZOS)

            if image.mode == 'RGBA':
                image = image.convert('RGB')

            buffered = BytesIO()
            image.save(buffered, format=format, quality=85)
            img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
            media_type = f"image/{format.lower()}"
            return img_base64, media_type

        except Exception as e:
            logger.error(f"Error encoding image: {e}")
            return None, None

    # ── model access ─────────────────────────────────────────────────────────────────────────
    def _call(self, content: List[Dict], steps: Tuple[int, ...]) -> Tuple[str, bool]:
        """One model call. It is tried again after a wait when the service fails, and with a larger output limit when the reply is cut off.

        Returns (text, complete). complete is False when the reply was still cut off at the last limit, or when the call failed every time."""
        client = self.get_anthropic_client()
        if client is None:
            return '', False
        message = None
        for max_tokens in steps:
            message = None
            for wait in (0,) + self.RETRY_WAITS:
                if wait:
                    time.sleep(wait)
                try:
                    message = client.messages.create(model=self.VISION_MODEL, max_tokens=max_tokens,
                                                     messages=[{"role": "user", "content": content}])
                    break
                except Exception as exc:
                    logger.warning(f"Model call failed: {type(exc).__name__}: {str(exc)[:160]}")
            if message is None:
                logger.error("Model call failed after every retry")
                return '', False
            if getattr(message, "stop_reason", None) != "max_tokens":
                break
            logger.warning(f"Reply hit the {max_tokens}-token limit")
        try:
            text = first_text(message)
        except Exception:
            return '', False
        return text, getattr(message, "stop_reason", None) != "max_tokens"

    # ── slide images ─────────────────────────────────────────────────────────────────────────
    @staticmethod
    def trim_margins(image):
        """Cut away the black frame or white margin around a slide, keeping a small border.

        Recordings and photographs of slides come inside large uniform bars; trimming them lets the model read the
        slide at a higher effective resolution. The crop is only applied when it removes a real margin."""
        try:
            from PIL import Image, ImageChops
            rgb = image.convert('RGB')
            w, h = rgb.size
            best = None
            for background in ((0, 0, 0), (255, 255, 255)):
                diff = ImageChops.difference(rgb, Image.new('RGB', rgb.size, background)).convert('L').point(lambda v: 255 if v > 24 else 0)
                box = diff.getbbox()
                if box and (best is None or (box[2] - box[0]) * (box[3] - box[1]) < (best[2] - best[0]) * (best[3] - best[1])):
                    best = box
            if not best:
                return image
            left, top, right, bottom = best
            pad = int(0.01 * max(w, h))
            left, top, right, bottom = max(0, left - pad), max(0, top - pad), min(w, right + pad), min(h, bottom + pad)
            kept = ((right - left) * (bottom - top)) / float(w * h)
            # only trim when at least a fifth of the page is margin, and never to a sliver
            if kept < 0.8 and (right - left) > 0.15 * w and (bottom - top) > 0.15 * h:
                return image.crop((left, top, right, bottom))
        except Exception:
            pass
        return image

    def render_slide(self, pdf_path: Path, index: int):
        """Render one page. A page too large for the renderer is rendered again at a lower DPI. Returns a PIL image or None."""
        import fitz
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = 300_000_000
        with fitz.open(str(pdf_path)) as doc:
            page = doc[index]
            for dpi in (self.RENDER_DPI, max(50, self.RENDER_DPI // 2)):
                try:
                    zoom = dpi / 72
                    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
                    return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                except Exception as exc:
                    logger.warning(f"Page {index + 1} did not render at {dpi} DPI: {str(exc)[:80]}")
        return None

    def _encode_slide(self, image) -> Tuple[Optional[str], Optional[str]]:
        """Trim the slide's margin, then encode it for the model."""
        return self.encode_image_to_base64(self.trim_margins(image))

    # ── reading ──────────────────────────────────────────────────────────────────────────────
    SLIDE_PROMPT = """This image is one slide of a scientific conference talk. It may be a clean slide, a screen recording with a black frame and the speaker's webcam in a corner, or a photograph of a screen taken from the audience.
{ocr}
Read the slide and answer in exactly this format, with nothing before or after it:

TEXT:
<ALL the text printed on the slide, corrected and complete, in reading order. Be thorough: every bullet, label, legend entry, axis title, footnote, citation, table cell and the words of logos. Also every number printed on a chart: axis tick values (for example 0, 20, 40, 60), values written on or beside bars and points, sample sizes (n=), p-values and significance marks, scale bars. Put the slide's title on the first line. Use "- " bullets for bullets and markdown tables for tables. Group the printed items by what they are or by the visible property that groups them on the slide, one group per line, each starting with a short label, for example "Title:", "Legend:", "X-axis:", "Y-axis ticks:", "Caption:", "Citation:", "Table:", and, for items shown in groups, the group as it appears: "Green circles: Item A1; Item A2", "Red circles: Item B1, Item B2, Item B3", "Left panel, x-axis: ...", "Captions: ...". Keep the label short and let the printed words follow it. The label may say which group an item belongs to (its colour, side or panel); do not write sentences about the layout, do not say what a shape or a picture looks like, and do not summarise or interpret. If part of the text is hidden (for example by the speaker's webcam or by glare) write [hidden] where it is, and do not guess the missing words. If a caption was added below a photograph of the slide and is not part of the slide, put it after the text on its own line starting "Caption added below the slide:".>

VISUAL:
<If the slide shows a figure, chart, plot, microscopy or other image, photograph, diagram or schematic, describe each one in detail: what kind it is, what the axes show, the groups or series, the values and trends that can be read, statistics shown, and what the authors conclude from it. Do not describe the speaker's webcam, the video-player controls or the black frame, and do not say that they are present; mention the webcam only to say which words or parts of a figure it hides. If the slide has no visual element beyond text and logos, write exactly: none>

KEY POINT:
<one sentence: what this slide communicates>"""

    HEADER_PROMPT = """These are the first slides of a scientific conference talk. Give the title of the talk and the people it names, exactly as the slides state them.

Answer with JSON only, in this shape:
{"title": "...", "speakers": "...", "authors": "...", "affiliations": "...", "event": "..."}

Rules: use null for anything the slides do not state. Do not use anything except what is written on the slides.
- "speakers": the person or people who PRESENT the talk, only when the slides say so or the title slide lists a single person. A title slide that lists several authors does not say which of them presents: then "speakers" is null.
- "authors": every author the title slide lists, in the order printed, as printed (leave out footnote marks). null if it lists none.
- A slide that is only a session outline listing several people, or a slide of a different talk, gives neither the speaker nor the authors of this one: use null.
- "event" is the meeting and date if shown (for example "AACR April 17 2026")."""

    @staticmethod
    def _split_slide_reply(reply: str) -> Dict[str, str]:
        """Split a slide reply into text, key point and visual. A reply without the markers is taken as text."""
        # A marker is a line that starts with the name and a colon, with or without bold marks around it: TEXT:  **TEXT:**  **TEXT**:
        marks = [(m.start(), m.end(), m.group(1))
                 for m in re.finditer(r'(?m)^[ \t]*(?:\*\*)?(TEXT|KEY POINT|VISUAL)(?:\*\*)?[ \t]*:[ \t]*(?:\*\*)?[ \t]*', reply)]
        if not marks:
            return {'text': reply.strip(), 'key_point': '', 'visual': ''}
        parts = {}
        for i, (start, end, name) in enumerate(marks):
            stop = marks[i + 1][0] if i + 1 < len(marks) else len(reply)
            parts[name] = reply[end:stop].strip()
        visual = parts.get('VISUAL', '')
        if re.fullmatch(r'(?i)\W*none\W*', visual):
            visual = ''
        return {'text': parts.get('TEXT', ''), 'key_point': parts.get('KEY POINT', ''), 'visual': visual}

    def read_slide(self, pdf_path: Path, index: int, ocr_text: str = '') -> Dict[str, Any]:
        """Render and read one slide. Returns {text, key_point, visual, complete, error}."""
        blank = {'text': '', 'key_point': '', 'visual': '', 'complete': False}
        image = self.render_slide(pdf_path, index)
        if image is None:
            return dict(blank, error='the page could not be rendered')
        data, media = self._encode_slide(image)
        if data is None:
            return dict(blank, error='the page could not be encoded')
        ocr = f"\n[Reference text read by OCR, which may contain errors; check it against the image: {ocr_text[:500]}]\n" if ocr_text else ''
        reply, complete = self._call([
            {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}},
            {"type": "text", "text": self.SLIDE_PROMPT.replace('{ocr}', ocr)}], self.SLIDE_MAX_TOKENS_STEPS)
        if not reply:
            return dict(blank, error='the model returned nothing for this slide')
        return dict(self._split_slide_reply(reply), complete=complete, error=None)

    def read_slides(self, pdf_path: Path, num_slides: int) -> List[Dict[str, Any]]:
        """Read every slide, a few at a time, one model call each. The result is in page order, so slide N is always page N."""
        ocr_texts = self._ocr_pages(pdf_path, num_slides)
        with ThreadPoolExecutor(max_workers=self.SLIDE_WORKERS) as pool:
            return list(pool.map(lambda i: self.read_slide(pdf_path, i, ocr_texts[i]), range(num_slides)))

    def _ocr_pages(self, pdf_path: Path, num_slides: int) -> List[str]:
        """OCR text per page, used only as a reference for the model. Empty strings where OCR is not available."""
        try:
            import pytesseract
            pytesseract.get_tesseract_version()
        except Exception:
            logger.info("Tesseract is not available: slides are read from the image alone")
            return [''] * num_slides
        texts = []
        for i in range(num_slides):
            image = self.render_slide(pdf_path, i)
            try:
                texts.append(pytesseract.image_to_string(image).strip() if image is not None else '')
            except Exception:
                texts.append('')
        return texts

    def read_header(self, pdf_path: Path, num_slides: int) -> Dict[str, Optional[str]]:
        """Title and speaker(s), from the first slides; when those give neither, from the next ones too.

        Some talks open with a session outline or a slide of the chair, and give their own title a few slides in."""
        header = self._read_header_from(pdf_path, min(self.HEADER_SLIDES, num_slides))
        if (not header.get('title') or not (header.get('speakers') or header.get('authors'))) and num_slides > self.HEADER_SLIDES:
            wider = self._read_header_from(pdf_path, min(self.HEADER_SLIDES_WIDE, num_slides))
            header = {key: header.get(key) or wider.get(key) for key in ('title', 'speakers', 'authors', 'affiliations', 'event')}
        return header

    def _read_header_from(self, pdf_path: Path, count: int) -> Dict[str, Optional[str]]:
        content = []
        for index in range(count):
            image = self.render_slide(pdf_path, index)
            if image is None:
                continue
            data, media = self._encode_slide(image)
            if data is None:
                continue
            content.append({"type": "text", "text": f"Slide {index + 1}:"})
            content.append({"type": "image", "source": {"type": "base64", "media_type": media, "data": data}})
        if not content:
            return {}
        content.append({"type": "text", "text": self.HEADER_PROMPT})
        reply, _ = self._call(content, self.HEADER_MAX_TOKENS_STEPS)
        match = re.search(r'\{.*\}', reply, re.DOTALL)
        try:
            data = json.loads(match.group(0)) if match else {}
        except json.JSONDecodeError:
            data = {}
        return {k: (str(v).strip() if v not in (None, '', 'null') else None) for k, v in data.items()
                if k in ('title', 'speakers', 'authors', 'affiliations', 'event')}

    def _summary_prompt(self, content: str, file_info: Dict, abstract: Optional[Dict], header: Optional[Dict] = None,
                        partial: str = '') -> str:
        """The executive-summary prompt. `partial` is a note added when the content is condensed notes from every part of the talk."""
        abstract_context = ""
        if abstract and abstract.get('abstract_text'):
            abstract_context = f"""
The published abstract for this talk is:
---
{abstract['abstract_text'][:3000]}
---
Use this as additional context to validate and enrich your summary.
"""
        header = header or {}
        title = header.get('title') or file_info['title']
        speaker = header.get('speakers') or header.get('authors') or file_info['speaker_formatted']
        return f"""You are summarizing a scientific conference talk by {speaker}.
Talk title: "{title}"
Session: {file_info['session_code']}
{abstract_context}
{partial or 'Below is the extracted content from all slides in this talk:'}
---
{content}
---

Produce TWO sections separated by the exact delimiter "---TAKEAWAYS---":

SECTION 1: Executive Summary (3-5 paragraphs)
- State the main research question or topic
- Describe the key methods or approaches presented
- Highlight the most important results and findings
- Note any clinical implications, novel insights, or future directions
- Capture the overall narrative arc of the presentation
- Write in scientific prose, not bullet points. Be specific about data and findings.
- Use only what is in the content above: do not add numbers, names or claims that it does not contain.
- Do NOT include a heading — start directly with the summary text.

---TAKEAWAYS---

SECTION 2: Key Takeaways (4-7 bullet points)
- Return ONLY markdown bullet points (using "- " prefix), one per takeaway.
- Each takeaway should be a single concise sentence capturing one key finding or message.
- Focus on novel results, clinical implications, and methodological advances.
- Do NOT include a heading — just the bullet points."""

    @staticmethod
    def _slide_digest(number: int, slide: Dict[str, Any]) -> str:
        """What the summary is written from for one slide: its text, its figure description and its key point, in the order of the file."""
        if slide.get('error'):
            return f"## Slide {number}\n(this slide could not be read)\n"
        parts = [f"## Slide {number}", slide.get('text', '')]
        if slide.get('visual'):
            parts.append(f"Figure: {slide['visual']}")
        if slide.get('key_point'):
            parts.append(f"Key point: {slide['key_point']}")
        return '\n'.join(p for p in parts if p) + '\n'

    def generate_summary_and_takeaways(self, slides: List[Dict[str, Any]], file_info: Dict,
                                       abstract: Optional[Dict], header: Optional[Dict] = None) -> Tuple[str, str]:
        """Executive summary and key takeaways from ALL the slides.

        A talk whose slides fit in one call is summarised in one call. A longer talk is cut into parts at slide boundaries; each part is
        condensed to notes (every number, name and result kept), and the summary is written from the notes of the whole talk. No slide is left out.

        Returns:
            Tuple of (executive_summary, key_takeaways); ('', '') if the model could not be reached.
        """
        digests = [self._slide_digest(i + 1, s) for i, s in enumerate(slides)]
        total = sum(len(d) for d in digests)
        if total <= self.SUMMARY_PART_CHARS:
            content, partial = ''.join(digests), ''
        else:
            parts, current, size = [], [], 0
            for d in digests:
                if current and size + len(d) > self.SUMMARY_PART_CHARS:
                    parts.append(''.join(current))
                    current, size = [], 0
                current.append(d)
                size += len(d)
            if current:
                parts.append(''.join(current))
            logger.info(f"  Talk text is {total} chars: condensing {len(parts)} parts before the summary")
            notes = []
            for n, part in enumerate(parts, 1):
                note_prompt = (f"These are slides from part {n} of {len(parts)} of a scientific conference talk. Condense them into notes for a later summary. "
                               "Keep every result, number, statistic, name, method and conclusion, in the order of the talk; leave out layout, logos and conference "
                               "banners. Write plain prose or short lines, and add nothing that is not in the slides.\n---\n" + part + "\n---")
                text, complete = self._call([{"type": "text", "text": note_prompt}], (4096, 8192))
                if not text:
                    logger.error(f"  Part {n} of {len(parts)} could not be condensed")
                    return "", ""
                notes.append(f"[Part {n} of {len(parts)}]\n{text.strip()}")
            content = '\n\n'.join(notes)
            partial = (f"Below are condensed notes covering ALL {len(slides)} slides of the talk, in order, in {len(parts)} parts. "
                       "The summary must cover the whole talk, including its conclusions:")

        prompt = self._summary_prompt(content, file_info, abstract, header, partial)
        response, complete = self._call([{"type": "text", "text": prompt}], (self.MAX_TOKENS_SUMMARY + self.MAX_TOKENS_TAKEAWAYS, 8192))
        if not response:
            logger.error("Error generating summary and takeaways")
            return "", ""
        logger.info(f"Summary + takeaways: {len(response)} chars")
        if "---TAKEAWAYS---" in response:
            summary, takeaways = (p.strip() for p in response.split("---TAKEAWAYS---", 1))
        else:
            summary, takeaways = response.strip(), ""
        return summary, takeaways

    def calculate_quality_score(self, slide_content: str, executive_summary: str,
                               key_takeaways: str, num_slides: int,
                               ocr_chars: int, abstract_matched: bool,
                               slides: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Calculate quality scores for the extracted talk content.

        `slides` is the per-slide result of read_slides; slide coverage then counts the slides that were really read. The OCR component
        counts only when OCR ran (it needs Tesseract): without it the other components are re-weighted, so a machine without OCR is not
        penalised for it.

        Returns dictionary with component scores, overall score (0-10), and assessment label.
        """
        scores = {}

        # 1. Content coverage (0-10): chars extracted per slide
        content_per_slide = len(slide_content) / max(num_slides, 1)
        scores['content_coverage'] = round(min(10, content_per_slide / 80), 1)

        # 2. OCR support (0-10): ratio of OCR chars to content
        if len(slide_content) > 0 and ocr_chars > 0:
            ocr_ratio = ocr_chars / len(slide_content)
            scores['ocr_support'] = round(min(10, ocr_ratio * 15), 1)
        else:
            scores['ocr_support'] = 0.0

        # 3. Summary quality (0-10): executive summary length + takeaway count
        summary_score = 0.0
        if executive_summary:
            summary_score += min(6, len(executive_summary) / 500)
        if key_takeaways:
            takeaway_count = key_takeaways.count('- ') + key_takeaways.count('* ')
            summary_score += min(4, takeaway_count * 0.8)
        scores['summary_quality'] = round(min(10, summary_score), 1)

        # 4. Slide coverage (0-10): % of slides that produced content
        if slides is not None:
            slide_headers = sum(1 for s in slides if not s.get('error') and s.get('complete', True))
        else:
            slide_headers = len(re.findall(r'## Slide \d+', slide_content))
        coverage_ratio = slide_headers / max(num_slides, 1)
        scores['slide_coverage'] = round(min(10, coverage_ratio * 10), 1)

        # 5. Abstract enrichment (0-10)
        scores['abstract_enrichment'] = 10.0 if abstract_matched else 5.0

        # Weighted overall
        weights = {
            'content_coverage': 0.30,
            'ocr_support': 0.15,
            'summary_quality': 0.25,
            'slide_coverage': 0.20,
            'abstract_enrichment': 0.10,
        }
        if ocr_chars <= 0:
            # OCR did not run: leave its component out and share its weight among the others in proportion
            weights = {k: w / (1 - weights['ocr_support']) for k, w in weights.items() if k != 'ocr_support'}
            scores['ocr_support'] = None
        overall = sum(scores[k] * weights[k] for k in weights)
        overall = round(max(0, min(10, overall)), 1)
        scores['overall'] = overall

        if overall >= 8.0:
            scores['assessment'] = 'Excellent'
        elif overall >= 5.5:
            scores['assessment'] = 'Good'
        elif overall >= 4.0:
            scores['assessment'] = 'Fair'
        else:
            scores['assessment'] = 'Poor - Consider manual review'

        logger.info(f"  Quality breakdown:")
        logger.info(f"    Content coverage: {scores['content_coverage']:.1f}/10 (weight 0.30)")
        logger.info("    OCR support: not used (OCR did not run)" if scores['ocr_support'] is None
                    else f"    OCR support: {scores['ocr_support']:.1f}/10 (weight 0.15)")
        logger.info(f"    Summary quality: {scores['summary_quality']:.1f}/10 (weight 0.25)")
        logger.info(f"    Slide coverage: {scores['slide_coverage']:.1f}/10 (weight 0.20)")
        logger.info(f"    Abstract enrichment: {scores['abstract_enrichment']:.1f}/10 (weight 0.10)")
        logger.info(f"    OVERALL: {overall:.1f}/10 — {scores['assessment']}")

        return scores

    @staticmethod
    def _yaml_escape(value: str) -> str:
        """Escape a string for safe YAML double-quoted output."""
        return value.replace('\\', '\\\\').replace('"', '\\"')

    @staticmethod
    def _quote(block: str) -> str:
        """Block-quote a model-written description; headings inside it become bold lines so they do not look like slides."""
        rows = []
        for row in block.split('\n'):
            if re.match(r'^\s*#{1,6}\s', row):
                row = '**' + re.sub(r'^\s*#{1,6}\s*(.+?)\s*#*\s*$', r'\1', row).replace('**', '').strip() + '**'
            rows.append(f'> {row}' if row.strip() else '>')
        return '\n'.join(rows)

    @staticmethod
    def _demote(text: str) -> str:
        """The slide's own headings become bold lines, so that '## Slide N' stays the only heading level inside the body."""
        return '\n'.join(('**' + re.sub(r'^\s*#{1,6}\s*(.+?)\s*#*\s*$', r'\1', ln).replace('**', '').strip() + '**')
                         if re.match(r'^\s*#{1,6}\s', ln) else ln for ln in text.split('\n'))

    def _session_line(self, file_info: Dict, abstract: Optional[Dict]) -> str:
        """The session, from the abstracts workbook when it has one, else from the code in the file name (and said to be from there)."""
        session_title = abstract.get('session_title') if abstract else None
        code = file_info.get('session_code') or ''
        if session_title:
            return f"{code} — {session_title}" if code else session_title
        if code and re.fullmatch(r'[A-Za-z]{2,6}\d{2,5}', code):
            return f"{code} (session code from the file name; no session title available)"
        return f"{self.NOT_STATED.replace('first slides', 'file name or abstracts')}"

    def generate_markdown(self, file_info: Dict, abstract: Optional[Dict],
                          slides: List[Dict[str, Any]], executive_summary: str,
                          key_takeaways: str, num_slides: int,
                          quality_scores: Dict = None, header: Optional[Dict] = None,
                          pdf_name: str = '') -> str:
        """Generate the final markdown: front matter, header (title, speaker, affiliation, event, session), executive summary,
        abstract, then one section per slide (its text, its key point and, for a figure, a quoted vision description), then the takeaways."""
        header = header or {}
        md = []
        unread = [i + 1 for i, s in enumerate(slides) if s.get('error') or not s.get('complete', True)]
        title = header.get('title')
        speakers = header.get('speakers')

        # YAML frontmatter
        md.append("---")
        md.append(f"talk_number: {file_info['talk_number']}")
        md.append(f"session_code: {file_info['session_code']}")
        if abstract and abstract.get('session_title'):
            md.append(f"session_title: \"{self._yaml_escape(abstract['session_title'])}\"")
        md.append(f"speaker: \"{self._yaml_escape(speakers or file_info['speaker_formatted'])}\"")
        md.append(f"title: \"{self._yaml_escape(title or file_info['title'])}\"")
        md.append(f"num_slides: {num_slides}")
        if abstract:
            if abstract.get('abstract_number'):
                md.append(f"abstract_number: {abstract['abstract_number']}")
            if abstract.get('abstract_url'):
                md.append(f"abstract_url: \"{self._yaml_escape(abstract['abstract_url'])}\"")
            if abstract.get('start_time'):
                md.append(f"start_time: \"{self._yaml_escape(abstract['start_time'])}\"")
        md.append(f"processing_date: {datetime.now().strftime('%Y-%m-%d')}")
        md.append(f"vision_model: {self.VISION_MODEL}")
        if pdf_name:
            md.append(f"source_file: {pdf_name}")
        if unread:
            md.append(f"slides_not_fully_read: [{', '.join(str(n) for n in unread)}]")
        if quality_scores:
            md.append(f"quality_overall: {quality_scores['overall']}/10")
            md.append(f"quality_assessment: {quality_scores['assessment']}")
        md.append("---\n")

        # Header. The title and the speaker are those the first slides state; where they state none, the heading is the file name
        # and the file says so, so that a name taken from the file is never passed off as read from the slides.
        md.append(f"# {title or (pdf_name[:-4] if pdf_name.lower().endswith('.pdf') else pdf_name) or file_info['title']}\n")
        if not title:
            md.append(f"**Title**: {self.NOT_STATED} (the heading above is the file name)\n")
        if speakers:
            md.append(f"**Speaker(s)**: {speakers}")
            if header.get('authors') and header['authors'] != speakers:
                md.append(f"\n**Authors (title slide)**: {header['authors']}")
        elif header.get('authors'):
            # The title slide lists authors without saying who presents: the speaker is not named, and not picked from the list.
            md.append(f"**Speaker(s)**: not stated on the first slides (the title slide lists the authors below)")
            md.append(f"\n**Authors (title slide)**: {header['authors']}")
        else:
            md.append(f"**Speaker(s)**: {self.NOT_STATED}")
        if header.get('affiliations'):
            md.append(f"\n**Affiliation(s)**: {header['affiliations']}")
        if header.get('event'):
            md.append(f"\n**Event**: {header['event']}")
        md.append(f"\n**Session**: {self._session_line(file_info, abstract)}")
        if abstract and abstract.get('authors'):
            md.append(f"\n**Authors (abstract)**: {abstract['authors']}")
        if abstract and abstract.get('companies'):
            md.append(f"\n**Affiliations (abstract)**: {abstract['companies']}")
        md.append(f"\n**Slides**: {num_slides}")
        md.append("\n---\n")

        # Executive Summary
        if executive_summary:
            md.append("## Executive Summary\n")
            md.append(f"{executive_summary}\n")
            md.append("---\n")

        # Abstract (if available from metadata)
        if abstract and abstract.get('abstract_text'):
            md.append("## Abstract\n")
            md.append(f"{abstract['abstract_text']}\n")
            md.append("---\n")

        # Slides: the number is the page number, always
        md.append("## Slide Content\n")
        for number, slide in enumerate(slides, 1):
            md.append(f"### Slide {number}\n")
            if slide.get('error'):
                md.append(f"*This slide could not be read: {slide['error']}.*\n")
                continue
            md.append("**Text content**:\n")
            md.append(f"{self._demote(slide['text']) if slide.get('text') else '*No text on this slide.*'}\n")
            if slide.get('visual'):
                md.append("> **[Vision description]**\n>\n" + self._quote(slide['visual']) + "\n")
            if slide.get('key_point'):
                md.append(f"**Key point**: {slide['key_point']}\n")
            if not slide.get('complete', True):
                md.append("*The model's reply for this slide was cut off; the text above may be incomplete.*\n")
        md.append("---\n")

        # Key Takeaways
        if key_takeaways:
            md.append("## Key Takeaways\n")
            md.append(f"{key_takeaways}\n")
            md.append("---\n")
        md.append("*Slide text read by a vision model; the quoted \"Vision description\" blocks are the model's description of each figure, "
                  "and the executive summary, key points and takeaways are written by the model from the slides, not the speaker's wording.*\n")

        return "\n".join(md)

    def check_if_processed(self, file_info: Dict) -> bool:
        """Check if a talk has already been processed (uses cached filenames)."""
        key = f"{file_info['talk_number']}_{file_info['session_code']}"
        return key in self._processed_keys

    def generate_output_filename(self, file_info: Dict, abstract: Optional[Dict] = None) -> str:
        """Generate output filename based on naming scheme."""
        speaker_clean = re.sub(r'[^a-zA-Z0-9]', '_', file_info['speaker_last_name'])
        title_words = re.sub(r'[^a-zA-Z0-9\s]', '', file_info['title']).split()[:5]
        title_slug = '_'.join(w.lower() for w in title_words)

        if self._naming == 'default':
            return f"talk_{file_info['talk_number']}_{file_info['session_code']}_{speaker_clean}_{title_slug}.md"
        elif self._naming == 'detailed':
            return f"talk_{file_info['session_code']}_{speaker_clean}_{title_slug}.md"
        elif self._naming == 'dated':
            date = 'undated'
            if abstract and abstract.get('day'):
                date = str(abstract['day']).replace(' ', '-').replace('/', '-')
            return f"{date}_{file_info['session_code']}_{speaker_clean}_{title_slug}.md"
        return f"talk_{file_info['talk_number']}_{file_info['session_code']}_{speaker_clean}_{title_slug}.md"

    def process_single_talk(self, pdf_path: Path, skip_existing: bool = True) -> bool:
        """Process a single talk PDF through the full pipeline."""
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing: {pdf_path.name}")
        logger.info(f"{'='*60}")

        # File size check
        file_size_mb = pdf_path.stat().st_size / (1024 * 1024)
        if file_size_mb > 500:
            logger.error(f"  File too large: {file_size_mb:.1f}MB (max 500MB) — skipping")
            return False

        # Step 1: Parse filename (a fallback for the header; the slides are what the header is read from)
        file_info = self.parse_filename(pdf_path)
        logger.info(f"  Session code from the file name: {file_info['session_code']}")

        if skip_existing and self.check_if_processed(file_info):
            logger.info(f"  Already processed — skipping")
            return True

        # Step 2: Match abstract (only when an abstracts workbook was given)
        abstract = self.match_abstract(file_info)
        if abstract:
            logger.info(f"  Abstract matched (score={abstract['match_score']}): "
                       f"{abstract['abstract_title'][:60]}...")
        else:
            logger.info(f"  No abstract match — will rely on slide content only")

        # Step 3: Count the slides
        try:
            import fitz
            with fitz.open(str(pdf_path)) as doc:
                num_slides = len(doc)
        except Exception as exc:
            logger.error(f"Failed to open the PDF: {exc}")
            self.log_processing(file_info, 0, 0, 0, 0, abstract is not None, None, "FAILED_CONVERSION")
            return False
        if num_slides == 0:
            logger.error("The PDF has no pages")
            self.log_processing(file_info, 0, 0, 0, 0, abstract is not None, None, "FAILED_CONVERSION")
            return False

        # Step 4: Read the slides (one model call each, page order kept) and, at the same time, the title and speaker
        logger.info(f"\n--- Reading {num_slides} slides ---")
        with ThreadPoolExecutor(max_workers=1) as side:
            header_future = side.submit(self.read_header, pdf_path, num_slides)
            slides = self.read_slides(pdf_path, num_slides)
            header = header_future.result()
        if all(s.get('error') for s in slides):
            logger.error("No slide could be read")
            self.log_processing(file_info, num_slides, 0, 0, 0, abstract is not None, None, "FAILED_EXTRACTION")
            return False
        slide_content = ''.join(self._slide_digest(i + 1, s) for i, s in enumerate(slides))
        unread = [i + 1 for i, s in enumerate(slides) if s.get('error') or not s.get('complete', True)]
        if unread:
            logger.warning(f"  Slides not fully read: {unread}")
        logger.info(f"Total extracted content: {len(slide_content)} chars")

        # Step 5: Executive summary + key takeaways, from all the slides
        logger.info("\n--- Generating executive summary and key takeaways ---")
        executive_summary, key_takeaways = self.generate_summary_and_takeaways(slides, file_info, abstract, header)

        # Step 6: Quality assessment
        logger.info("\n--- Quality Assessment ---")
        ocr_chars = 0
        quality_scores = self.calculate_quality_score(
            slide_content=slide_content,
            executive_summary=executive_summary,
            key_takeaways=key_takeaways,
            num_slides=num_slides,
            ocr_chars=ocr_chars,
            abstract_matched=abstract is not None,
            slides=slides
        )

        # Step 7: Generate markdown
        logger.info("\n--- Generating markdown ---")
        markdown = self.generate_markdown(
            file_info=file_info,
            abstract=abstract,
            slides=slides,
            executive_summary=executive_summary,
            key_takeaways=key_takeaways,
            num_slides=num_slides,
            quality_scores=quality_scores,
            header=header,
            pdf_name=pdf_path.name
        )

        # Save output
        output_filename = self.generate_output_filename(file_info, abstract)
        output_path = self.output_dir / output_filename
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(markdown)
        self._existing_files.add(output_path.stem)

        # Log
        self.log_processing(file_info, num_slides, ocr_chars, len(slide_content),
                           len(executive_summary), abstract is not None, quality_scores,
                           "SAVED" if not unread else "SAVED_INCOMPLETE")

        logger.info(f"\n{'='*60}")
        logger.info(f"SAVED: {output_path}")
        logger.info(f"  Slides: {num_slides}" + (f" ({len(unread)} not fully read)" if unread else ""))
        logger.info(f"  Content: {len(slide_content)} chars")
        logger.info(f"  Summary: {len(executive_summary)} chars")
        logger.info(f"  Quality: {quality_scores['overall']}/10 — {quality_scores['assessment']}")
        logger.info(f"  Abstract: {'Yes' if abstract else 'No'}")
        logger.info(f"{'='*60}")

        return True

    def process_all_talks(self, skip_existing: bool = True):
        """Process all talks in the folder."""
        logger.info("=" * 70)
        logger.info("TALK PROCESSING PIPELINE")
        logger.info("=" * 70)
        logger.info(f"Talks folder: {self.talks_folder}")
        logger.info(f"Output directory: {self.output_dir}")
        logger.info(f"Recursive: {self._recursive}")
        logger.info(f"Naming: {self._naming}")
        logger.info(f"Skip existing: {skip_existing}")
        logger.info(f"Vision model: {self.VISION_MODEL}")
        logger.info(f"Slides: one model call each, {self.SLIDE_WORKERS} at a time")
        logger.info("=" * 70)

        pdf_files = self.list_talk_files()
        if not pdf_files:
            logger.error("No talk PDFs found")
            return

        success_count = 0
        fail_count = 0

        for i, pdf_path in enumerate(pdf_files):
            logger.info(f"\n[{i+1}/{len(pdf_files)}] {pdf_path.name}")
            try:
                if self.process_single_talk(pdf_path, skip_existing=skip_existing):
                    success_count += 1
                else:
                    fail_count += 1
            except KeyboardInterrupt:
                logger.info("\nProcessing interrupted by user")
                raise
            except Exception as e:
                logger.error(f"Unexpected error processing {pdf_path.name}: {e}")
                fail_count += 1

        logger.info(f"\n{'='*70}")
        logger.info(f"PIPELINE COMPLETE: {success_count} succeeded, {fail_count} failed "
                   f"out of {len(pdf_files)}")
        logger.info(f"Processing log: {self.processing_log_path}")
        logger.info(f"{'='*70}")


def main():
    parser = argparse.ArgumentParser(
        description="Process scientific talk PDFs into structured markdown using Vision AI"
    )
    parser.add_argument("--input", "--talks", dest="talks",
                       type=str, required=True,
                       help="Folder containing talk PDFs")
    parser.add_argument("--metadata", default=None,
                       help="Optional Excel file with the abstracts (adds the abstract, session title and abstract number when a talk matches one)")
    parser.add_argument("--output", default="output_talks",
                       help="Output directory for markdown files")
    parser.add_argument("--single", default=None,
                       help="Process a single PDF file only")
    parser.add_argument("--recursive", action="store_true",
                       help="Recursively search subfolders for PDF files")
    parser.add_argument("--no-skip", action="store_true",
                       help="Reprocess files that already exist")
    parser.add_argument("--naming", choices=["default", "detailed", "dated"],
                       default="default",
                       help="Output filename scheme: default (talk_NUM_SESSION_Speaker_Title), "
                            "detailed (talk_SESSION_Speaker_Title), "
                            "dated (date_SESSION_Speaker_Title)")
    parser.add_argument("--verbose", action="store_true",
                       help="Enable verbose/debug logging")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Validate paths
    try:
        validate_path(args.talks, must_exist=True, allow_dir=True, allow_file=False)
        validate_output_path(args.output)
        if args.metadata:
            try:
                validate_path(args.metadata, must_exist=True, allow_file=True, allow_dir=False)
            except (ValueError, FileNotFoundError) as e:
                # The workbook only adds abstracts; without it the talks are processed from their slides.
                logger.warning(f"Abstracts workbook not used ({e}): talks are processed from their slides alone")
                args.metadata = None
        if args.single:
            validate_path(args.single, must_exist=True, allow_file=True, allow_dir=False)
    except (ValueError, FileNotFoundError) as e:
        logger.error(f"Path validation failed: {e}")
        return

    pipeline = TalkPipeline(
        talks_folder=args.talks,
        metadata_excel=args.metadata,
        output_dir=args.output,
        recursive=args.recursive,
        naming=args.naming
    )

    if args.single:
        single_path = Path(args.single)
        pipeline.process_single_talk(single_path, skip_existing=not args.no_skip)
    else:
        pipeline.process_all_talks(skip_existing=not args.no_skip)


if __name__ == "__main__":
    main()
