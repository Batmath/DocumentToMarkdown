"""
Scientific Poster Processing Pipeline with Vision Analysis
Converts biomedical scientific posters (PDFs) to structured markdown with AI-powered figure analysis

Enhanced with:
- Mandatory Vision AI for figure analysis and text correction
- Two-pass OCR (Tesseract + Vision AI)
- Excel metadata validation and tracking
- Figure-to-text position matching
- Multi-page poster support
- Quality validation and scoring
"""

import os
import re
import json
import base64
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any, Set
from io import BytesIO
import logging
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load credentials and shared auth
from pipeline_security import validate_path, validate_output_path, check_excel_safe, sanitize_filename
from auth import get_anthropic_client as _get_shared_client
from anthropic_helpers import first_text
from poster_figure_labels import parse_analysis_label, parse_analysis_labels, unit_label
from poster_gateway import PosterModel, get_model_route_client, uses_model_route


class PosterPipeline:
    """Main pipeline for processing scientific posters with vision analysis.

    Vision AI is required for figure analysis and text correction.
    """

    # Class-level constants
    VISION_MODEL = PosterModel("sonnet", "VISION_MODEL")
    MAX_PARALLEL_FIGURE_WORKERS = 5
    MIN_TEXT_LENGTH_THRESHOLD = 100
    MIN_SECTION_LENGTH = 50
    QUALITY_EXCELLENT_THRESHOLD = 8.0
    QUALITY_GOOD_THRESHOLD = 5.5  # Lowered from 6.0 to recover marginal posters
    QUALITY_FAIR_THRESHOLD = 4.0
    MAX_PDF_SIZE_MB = 200
    MAX_TEMPLATE_PENALTY = 2.0
    TEMPLATE_PENALTY_PER_ARTIFACT = 0.5
    CAPTION_PENALTY_PER_CONTAMINATION = 2.0
    CONSISTENCY_PENALTY_PER_MISMATCH = 0.5
    MAX_CONSISTENCY_PENALTY = 2.0  # Cap consistency penalty to prevent excessive point loss
    DEFAULT_VISION_DPI = 300  # Optimized: 300 DPI sufficient after resize to 2048px
    STRUCTURE_VISION_DPI = 300
    DEFAULT_OCR_DPI = 200
    # Text rewrite: how much of the base text it is shown, and the output budgets to try in turn.
    RAG_REFERENCE_CHARS = 16000
    TITLE_SEARCH_LINES = 12          # the title is looked for, to be removed from the text, among the first lines of the text
    # Only the tokens a reply uses are billed, not the limit, so every ladder starts high enough for nearly every reply and asks again at most once:
    # in a run of 264 posters 66 % of the structure replies stopped at 2048 and 39 % of the text rewrites at 4096, and 4 rewrites were still
    # cut off at 8192 (those posters kept their unrewritten text).
    RAG_MAX_TOKENS_STEPS = (8192, 16384)
    # Structure (title, authors, affiliation, sections): output budgets to try in turn when the reply is cut off.
    STRUCTURE_MAX_TOKENS_STEPS = (8192, 16384)
    # Detailed analysis of one figure: output budgets to try in turn when the reply is cut off. A figure with many panels needs
    # more than 2048 tokens for the eight points the prompt asks for (about a third of the replies did). Only the tokens a reply
    # really uses are billed, not the limit, so the first limit is high enough for nearly every reply and a cut-off reply is asked
    # for again at most once; starting low made a third of the calls generate 2048 tokens that were thrown away.
    DETAILED_ANALYSIS_MAX_TOKENS_STEPS = (8192, 16384)
    TRUNCATION_NOTE = "[The model's analysis of this figure was cut off by its output limit; the description above is incomplete.]"
    # Figure detection: output budgets to try in turn when the reply is cut off.
    FIGURE_DETECTION_MAX_TOKENS_STEPS = (8192, 16384)

    NAMING_SCHEMES = {
        'default': 'poster_{poster_num}',
        'standardized': 'Poster_{author}_{conference}_{year}_{title_slug}',
    }

    DEFAULT_SHEET = 'Full_Program_Copy'

    DEFAULT_COLUMN_MAP = {
        'poster_number': ['Presentation Number', 'Poster Number', 'Abstract Number', 'Session Number'],
        'title': 'Presentation Title',
        'authors': 'authors',
        'institution': 'institution',
        'session_number': 'Session Number',
        'session_title': 'Session Title',
        'session_type': 'Session Type Name',
        'day': 'Day',
        'session_start': 'Session Start',
        'session_end': 'Session End',
        'location': 'Location',
        'covered_by': 'Covered by',
        'interested': 'Interested Colleagues',
    }

    def __init__(self, sharepoint_folder: str, metadata_excel: str = None, output_dir: str = "output",
                 recursive: bool = False, naming: str = 'default', conference: str = None, year: str = None,
                 sheet: str = None, column_overrides: dict = None, keep_below_threshold: bool = False):
        # By default a poster scoring below the quality threshold is not written. With keep_below_threshold it is
        # written anyway, and its header says that the pipeline scored it low.
        self.keep_below_threshold = keep_below_threshold
        self.sharepoint_folder = Path(sharepoint_folder)
        self.metadata_excel = Path(metadata_excel) if metadata_excel else None
        self.output_dir = Path(output_dir)
        self.recursive = recursive
        self.naming = naming
        self.conference = conference
        self.year = year

        self.sheet = sheet or self.DEFAULT_SHEET
        self.column_map = dict(self.DEFAULT_COLUMN_MAP)
        if column_overrides:
            self.column_map.update(column_overrides)

        # Create output directory
        self.output_dir.mkdir(exist_ok=True)

        # Initialize quality log file
        self.quality_log_path = self.output_dir / "quality_log.txt"
        self.failed_posters = []  # Track posters that fail quality threshold
        self.unrecognized_posters = []  # Track posters with unresolvable filenames

        # Cached client and existing files
        self._client = None
        self._existing_files = set(f.stem for f in self.output_dir.glob("*.md"))

        # Setup TESSDATA_PREFIX once
        conda_prefix = os.environ.get('CONDA_PREFIX')
        if conda_prefix and not os.environ.get('TESSDATA_PREFIX'):
            tessdata_dir = os.path.join(conda_prefix, 'Library', 'share', 'tessdata')
            if os.path.exists(tessdata_dir):
                os.environ['TESSDATA_PREFIX'] = tessdata_dir

        # Validate Excel metadata file (or proceed without it)
        if self.metadata_excel:
            self._validate_metadata_file()
        else:
            self._metadata_df = None
            logger.info("Unfortunately, no additional metadata is available for the poster extraction. "
                        "Poster extraction proceeds without additional information.")

    def list_pdf_files(self) -> List[Path]:
        """List all PDF files in the SharePoint folder"""
        try:
            if self.recursive:
                pdf_files = list(self.sharepoint_folder.rglob("*.pdf"))
                logger.info(f"Found {len(pdf_files)} PDF files recursively in {self.sharepoint_folder}")
            else:
                pdf_files = list(self.sharepoint_folder.glob("*.pdf"))
                logger.info(f"Found {len(pdf_files)} PDF files in {self.sharepoint_folder}")
            return pdf_files
        except Exception as e:
            logger.error(f"Error listing PDF files: {e}")
            return []

    def _validate_metadata_file(self):
        """Validate that Excel metadata file exists and load it (cached)."""
        if not self.metadata_excel.exists():
            raise FileNotFoundError(f"Excel metadata file not found: {self.metadata_excel}")

        # File size safety check
        if not check_excel_safe(self.metadata_excel):
            raise ValueError(f"Excel file failed safety check (too large): {self.metadata_excel}")

        try:
            import pandas as pd

            xl = pd.ExcelFile(self.metadata_excel)
            if self.sheet not in xl.sheet_names:
                raise ValueError(
                    f"Sheet '{self.sheet}' not found in {self.metadata_excel.name}. "
                    f"Available sheets: {', '.join(xl.sheet_names)}"
                )

            self._metadata_df = pd.read_excel(self.metadata_excel, sheet_name=self.sheet)

            if self._metadata_df.empty:
                logger.warning("Excel metadata file is empty")
                self._poster_lookup = {}
            else:
                logger.info(f"✓ Excel metadata loaded: {len(self._metadata_df)} rows from sheet '{self.sheet}'")
                available = set(self._metadata_df.columns)
                for role, col_name in self.column_map.items():
                    names = col_name if isinstance(col_name, list) else [col_name]
                    found = [n for n in names if n in available]
                    missing = [n for n in names if n not in available]
                    if missing and not found:
                        logger.info(f"  Column '{role}': configured as {missing} — not in spreadsheet (will be skipped)")

                # Build O(1) poster number lookup
                self._poster_lookup = {}
                possible_columns = self.column_map['poster_number']
                if isinstance(possible_columns, str):
                    possible_columns = [possible_columns]
                for col_name in possible_columns:
                    if col_name in self._metadata_df.columns:
                        for idx, row in self._metadata_df.iterrows():
                            poster_num = str(row[col_name]).strip()
                            if poster_num and poster_num != 'nan' and poster_num not in self._poster_lookup:
                                self._poster_lookup[poster_num] = row.to_dict()
                logger.info(f"  Built poster lookup index: {len(self._poster_lookup)} entries")

        except ImportError:
            raise ImportError("pandas not installed. Install with: conda install pandas openpyxl")
        except ValueError:
            raise
        except Exception as e:
            raise ValueError(f"Error validating Excel metadata: {e}")

    def load_metadata(self) -> Optional[object]:
        """Return cached metadata DataFrame (loaded during __init__)."""
        return getattr(self, '_metadata_df', None)

    def extract_poster_number(self, pdf_path: Path) -> Optional[str]:
        """Extract poster number from filename (extracts leading number/code before any separator)

        Supports various filename formats:
        - 160.pdf -> "160"
        - LB197.pdf -> "LB197"
        - CT070.pdf -> "CT070"
        - 7733.pdf -> "7733"
        - 348 - Title Here.pdf -> "348"
        - LB197 - Some Title.pdf -> "LB197"
        - Title-based filenames -> matched against metadata
        """
        if pdf_path.suffix.lower() != '.pdf':
            return None

        filename = pdf_path.stem  # Get filename without extension

        # Extract poster number from start of filename.
        # Require at least 2 digits to avoid matching gene names (B7, CD3) and short drug codes.
        match = re.match(r'^([A-Z]{0,4}\d{2,}[A-Z]*)', filename, re.IGNORECASE)
        if match:
            candidate = match.group(1)
            if self._verify_poster_number_in_metadata(candidate):
                return candidate
            logger.info(f"Regex matched '{candidate}' but not found in metadata, trying title match...")

        # Fallback: try title-based matching against metadata
        resolved = self._resolve_poster_number_from_title(filename)
        if resolved:
            logger.info(f"Resolved poster number '{resolved}' from title-based filename: {filename[:60]}...")
            return resolved

        logger.warning(f"Could not resolve poster number from filename: {filename[:80]}...")
        return None

    def _verify_poster_number_in_metadata(self, candidate: str) -> bool:
        """Check if a candidate poster number exists in the metadata."""
        if self._metadata_df is None or self._metadata_df.empty:
            return True
        poster_num_cols = self.column_map['poster_number']
        if isinstance(poster_num_cols, str):
            poster_num_cols = [poster_num_cols]
        for col_name in poster_num_cols:
            if col_name in self._metadata_df.columns:
                if any(self._metadata_df[col_name].astype(str).str.strip() == str(candidate)):
                    return True
        return False

    def _build_title_lookup_cache(self) -> List[Tuple[str, str]]:
        """Build cached lookup of (cleaned_title, presentation_number) from metadata."""
        if self._metadata_df is None or self._metadata_df.empty:
            return []

        title_col = self.column_map['title']
        poster_num_cols = self.column_map['poster_number']
        if isinstance(poster_num_cols, str):
            poster_num_cols = [poster_num_cols]

        html_tag_re = re.compile(r'<[^>]+>')
        cache = []
        for _, row in self._metadata_df.iterrows():
            title = str(row.get(title_col, ''))
            pres_num = ''
            for col in poster_num_cols:
                val = str(row.get(col, ''))
                if val and val != 'nan':
                    pres_num = val
                    break
            if not title or title == 'nan' or not pres_num or pres_num == 'nan':
                continue
            cleaned = html_tag_re.sub('', title).strip()
            if cleaned:
                cache.append((cleaned, pres_num.strip()))

        logger.info(f"Built title lookup cache: {len(cache)} entries")
        return cache

    def _resolve_poster_number_from_title(self, filename_stem: str) -> Optional[str]:
        """Resolve poster number by matching filename against metadata titles.

        Used as fallback when standard regex-based extraction fails (title-based filenames).
        """
        if self._metadata_df is None or self._metadata_df.empty:
            return None

        if not hasattr(self, '_title_lookup_cache'):
            self._title_lookup_cache = self._build_title_lookup_cache()

        if not self._title_lookup_cache:
            return None

        # Phase A: Check trailing " - NUMBER" pattern
        trailing_match = re.search(r'\s+-\s+(\d+)$', filename_stem)
        if trailing_match:
            candidate_num = trailing_match.group(1)
            for _, pres_num in self._title_lookup_cache:
                if pres_num == candidate_num:
                    logger.info(f"  Matched via trailing number: {candidate_num}")
                    return candidate_num

        # Prepare filename for title matching
        if trailing_match:
            search_title = filename_stem[:trailing_match.start()].strip()
        else:
            search_title = filename_stem.strip()

        search_title_lower = search_title.lower()

        # Phase B: Exact substring match
        substring_matches = []
        for cleaned_title, pres_num in self._title_lookup_cache:
            title_lower = cleaned_title.lower()
            if search_title_lower in title_lower or title_lower in search_title_lower:
                substring_matches.append((cleaned_title, pres_num))

        if len(substring_matches) == 1:
            logger.info(f"  Matched via substring: {substring_matches[0][1]}")
            return substring_matches[0][1]
        elif len(substring_matches) > 1:
            logger.warning(f"  Multiple substring matches ({len(substring_matches)}) for: {search_title[:50]}...")

        # Phase C: Fuzzy match
        if len(search_title) < 10:
            return None

        best_ratio = 0.0
        best_match = None
        for cleaned_title, pres_num in self._title_lookup_cache:
            ratio = SequenceMatcher(None, search_title_lower, cleaned_title.lower()).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_match = (cleaned_title, pres_num)

        if best_ratio >= 0.75 and best_match:
            logger.info(f"  Fuzzy matched (ratio={best_ratio:.3f}): {best_match[1]}")
            return best_match[1]

        logger.warning(f"  No title match found (best ratio={best_ratio:.3f})")
        return None

    def check_if_processed(self, poster_num: str) -> bool:
        """Check if poster has already been processed (uses cached filenames)."""
        suffix = f"_{poster_num}"
        return any(f.endswith(suffix) for f in self._existing_files)

    def extract_text_native(self, pdf_path: Path) -> Tuple[Optional[str], str]:
        """Extract text using native PDF text extraction."""
        try:
            import pdf_utils
            pages = pdf_utils.extract_text_pages(pdf_path)
            if not pages:
                return None, "error"
            logger.info(f"PDF has {len(pages)} page(s)")
            text = "\n\n".join(p.text for p in pages if p.text) + ("\n\n" if pages else "")
            logger.info(f"Total extracted: {len(text)} characters, {len(text.split())} words")
            if self.is_readable_text(text):
                logger.info("✓ Native text extraction successful")
                return text, "native"
            logger.warning("✗ Text quality check failed - may need OCR")
            return text, "native_low_quality"
        except Exception as e:
            logger.error(f"Error extracting text: {e}")
            return None, "error"

    def extract_text_ocr(self, pdf_path: Path, dpi: int = 200) -> Tuple[Optional[str], str]:
        """Extract text using OCR (fallback for scanned PDFs)."""
        try:
            import pdf_utils
            logger.info(f"Running OCR at {dpi} DPI...")
            results = pdf_utils.ocr_pages(pdf_path, dpi=dpi)
            if not results:
                logger.error("OCR returned no pages")
                return None, "error"
            for r in results:
                logger.info(f"  Page {r.page_num + 1}: {r.char_count} chars")
            text = "\n\n".join(r.text for r in results) + "\n\n"
            logger.info(f"OCR extraction complete: {len(text)} chars, {len(text.split())} words")
            return text, "ocr"
        except Exception as e:
            logger.error(f"Error during OCR: {e}")
            return None, "error"

    def is_readable_text(self, text: str) -> bool:
        """Check if extracted text is meaningful and not fragmented

        Enhanced checks:
        - Minimum length and word count
        - Alphabetic character ratio
        - Fragmentation detection (too many tiny words)
        - Reading order issues
        """
        if not text or len(text.strip()) < 100:
            return False

        words = text.split()
        word_count = len(words)

        if word_count < 20:
            return False

        alpha_chars = sum(c.isalpha() for c in text)
        total_chars = len(text)
        alpha_ratio = alpha_chars / total_chars if total_chars > 0 else 0

        if alpha_ratio < 0.3:
            return False

        # Check for fragmentation (too many 1-2 character words)
        tiny_words = sum(1 for w in words if len(w) <= 2)
        fragmentation_ratio = tiny_words / word_count if word_count > 0 else 0

        if fragmentation_ratio > 0.4:  # More than 40% tiny words indicates fragmentation
            logger.warning(f"Text appears fragmented: {fragmentation_ratio:.1%} tiny words")
            return False

        # Check average word length (scientific text should have reasonable average)
        avg_word_length = sum(len(w) for w in words) / word_count if word_count > 0 else 0
        if avg_word_length < 3:  # Too short average indicates poor extraction
            logger.warning(f"Average word length too short: {avg_word_length:.1f}")
            return False

        return True

    # Pixels (in millions) to aim for when a page is too large to render at the requested DPI.
    FALLBACK_RENDER_MEGAPIXELS = 250

    @classmethod
    def _fallback_render_dpi(cls, pdf_path: Path, page_num: int, dpi: int) -> Optional[int]:
        """A lower DPI that gives about FALLBACK_RENDER_MEGAPIXELS for this page, or None when it is not lower."""
        try:
            import fitz
            with fitz.open(str(pdf_path)) as doc:
                rect = doc[page_num].rect
            area_inches = (rect.width / 72) * (rect.height / 72)
            if area_inches <= 0:
                return None
            lowered = int((cls.FALLBACK_RENDER_MEGAPIXELS * 1_000_000 / area_inches) ** 0.5)
            return lowered if 50 <= lowered < dpi else None
        except Exception:
            return None

    def convert_pdf_to_image(self, pdf_path: Path, dpi: int = 300, page_num: int = 0):
        """Convert a single PDF page to high-resolution image for Vision API."""
        import pdf_utils
        images = pdf_utils.render_pages(pdf_path, page_indices=[page_num], dpi=dpi)
        img = images.get(page_num)
        if img is None:
            # A very large poster page (for example 96 x 48 inches) is too large for the renderer at this DPI
            # ("Overly large image"). The image is shrunk to a few thousand pixels before any model sees it, so
            # rendering again at a DPI that gives about 250 megapixels loses nothing that is used.
            lowered = self._fallback_render_dpi(pdf_path, page_num, dpi)
            if lowered:
                logger.warning(f"⚠ Page {page_num + 1} did not render at {dpi} DPI; retrying at {lowered} DPI")
                images = pdf_utils.render_pages(pdf_path, page_indices=[page_num], dpi=lowered)
                img = images.get(page_num)
                dpi = lowered
        if img is None:
            logger.error(f"Failed to render page {page_num}")
            return None
        mp = (img.width * img.height) / 1_000_000
        logger.info(
            f"✓ Converted page {page_num + 1} to {img.width}x{img.height} "
            f"({mp:.1f}MP) at {dpi} DPI"
        )
        return img

    def convert_pdf_to_images_all_pages(self, pdf_path: Path, dpi: int = 300) -> List[Any]:
        """Convert all PDF pages to images."""
        import pdf_utils
        images_dict = pdf_utils.render_pages(pdf_path, dpi=dpi)
        if not images_dict:
            logger.error("Error converting PDF pages to images")
            return []
        images = [images_dict[k] for k in sorted(images_dict)]
        for i, img in enumerate(images):
            logger.info(f"  Page {i + 1}/{len(images)}: {img.width}x{img.height}")
        logger.info(f"✓ Converted {len(images)} pages")
        return images

    def remove_template_artifacts(self, text: str) -> str:
        """Remove common poster template instructions and artifacts

        Patterns to remove:
        - Genigraphics branding and instructions
        - PowerPoint template guidance
        - Generic "DO NOT POST" warnings
        - Conference submission placeholders

        Args:
            text: Raw extracted text

        Returns:
            Cleaned text with template artifacts removed
        """
        if not text:
            return text

        # Define template patterns to remove
        template_patterns = [
            r'Genigraphics®[^\n]*(?:\n[^\n]*){0,10}?(?=\n[A-Z][a-z]|\Z)',  # Genigraphics blocks
            r'Change Color Theme:.*?(?=\n[A-Z])',
            r'This poster template is.*?ratio\.',
            r'The various elements included in this.*?needs\.',
            r'Always check with your conference.*?requirements\.',
            r'Image Quality:.*?(?=\n[A-Z])',
            r'You can place digital photos.*?(?=\n[A-Z])',
            r'standard copy & paste\. For best results,',
            r'be sure to preview your graphics at',
            r'Printing Your Poster:.*?(?=\n[A-Z])',
            r'Once your poster file is ready, visit',
            r'www\.genigraphics\.com.*?(?=\n)',
            r'DO NOT POST[^\n]*',
            r'PLEASE DO NOT DISTRIBUTE[^\n]*',
            r'Every order receives a free design review',
            r'anyone in the industry; dating back to',
            r'when we helped Microsoft.*?software\.',
            r'return to that after trying some of the',
            r'Please note that graphics from websites.*?printing\.',
            r'output from PowerPoint.*?longer than',
            r'has been producing.*?(?=\n)',
        ]

        cleaned_text = text
        removed_count = 0

        for pattern in template_patterns:
            matches = re.findall(pattern, cleaned_text, flags=re.IGNORECASE | re.DOTALL)
            if matches:
                removed_count += len(matches)
                cleaned_text = re.sub(pattern, '', cleaned_text, flags=re.IGNORECASE | re.DOTALL)

        # Remove excessive whitespace
        cleaned_text = re.sub(r'\n\s*\n\s*\n+', '\n\n', cleaned_text)

        removed_chars = len(text) - len(cleaned_text)
        if removed_chars > 0:
            logger.info(f"✓ Removed {removed_chars} chars of template artifacts ({removed_count} patterns matched)")

        return cleaned_text

    def extract_text_vision_with_rag(self, pdf_path: Path, reference_text: str, original_method: str, poster_image=None, encoded_image: Tuple[str, str] = None) -> Tuple[Optional[str], str]:
        """MANDATORY Vision AI pass using extracted text as RAG context

        This method always runs to enhance text extraction quality using Vision AI,
        regardless of the quality of the original extraction. Uses the extracted text
        as RAG (Retrieval-Augmented Generation) context to guide corrections.

        Args:
            pdf_path: Path to PDF file
            reference_text: Text from native/OCR extraction (RAG context)
            original_method: Method used for initial extraction (e.g., "native", "ocr")
            poster_image: Optional pre-converted PIL Image (for performance)
            encoded_image: Optional pre-encoded (base64, media_type) tuple

        Returns:
            Tuple of (enhanced_text, method_name)
        """
        try:
            client = self.get_anthropic_client()
            if not client:
                logger.error("API credentials not found for Vision AI enhancement")
                return None, "error"

            # Use pre-encoded image if available
            if encoded_image:
                img_base64, media_type = encoded_image
            else:
                # Use cached image if provided, otherwise convert
                if poster_image is not None:
                    image = poster_image
                else:
                    image = self.convert_pdf_to_image(pdf_path, dpi=self.DEFAULT_VISION_DPI)
                    if image is None:
                        logger.error("Failed to convert PDF to image for Vision AI enhancement")
                        return None, "error"

                img_base64, media_type = self.encode_image_to_base64(image, format="JPEG")
                if img_base64 is None:
                    logger.error("Failed to encode image for Vision AI enhancement")
                    return None, "error"

            # Build enhanced prompt with RAG context
            prompt = f"""You are analyzing a scientific poster. I've extracted text using {original_method}, but it may have:
- Reading order issues (columns mixed up, text from different sections interleaved)
- OCR errors (character misrecognition: l vs 1, O vs 0, etc.)
- Template contamination (printing company instructions like "Genigraphics®", "Change Color Theme", "DO NOT POST")
- Missing or misplaced figure captions
- Fragmented sentences or words

REFERENCE TEXT (RAG Context - use as guide but verify against image):
---
{reference_text[:self.RAG_REFERENCE_CHARS]}
---

Your task:
1. Read the poster image carefully to see the actual layout
2. Use the reference text as a guide (it contains the content but may have errors)
3. Correct reading order issues - respect poster layout:
   - Title at top
   - Abstract/Introduction typically top-left
   - Methods, Results in middle
   - Conclusions/Discussion at bottom
   - Figures should stay near their sections
4. Fix OCR errors by comparing reference text with visual content
5. Remove ALL template/printing instructions (Genigraphics®, PowerPoint tips, "DO NOT POST", etc.)
6. Ensure figure captions are correctly extracted and positioned with their figures
7. Preserve ALL scientific content: author names, affiliations, references, data, statistics
8. Maintain proper paragraph structure and section headers

Output ONLY the corrected, clean text in proper reading order. No commentary or explanations."""

            # Call Vision API with RAG (using extracted text as retrieval context)
            logger.info(f"🔍 Running MANDATORY Vision AI RAG enhancement (using {len(reference_text)} chars {original_method} text as context)...")

            # A rewrite that stops at the token limit ends mid-poster. Keeping it would replace
            # the complete base text with a truncated one (the poster's last captions vanish and
            # the scorer reports their figures as unmatched), so retry with more room and, failing
            # that, keep the base text instead.
            message = None
            for max_tokens in self.RAG_MAX_TOKENS_STEPS:
                message = client.messages.create(
                    model=self.VISION_MODEL,
                    max_tokens=max_tokens,
                    messages=[{
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": img_base64,
                                },
                            },
                            {
                                "type": "text",
                                "text": prompt
                            }
                        ],
                    }]
                )
                if getattr(message, "stop_reason", None) != "max_tokens":
                    break
                logger.warning(f"⚠ Vision AI text rewrite hit the {max_tokens}-token limit")
            if getattr(message, "stop_reason", None) == "max_tokens":
                logger.warning("⚠ Vision AI text rewrite stayed truncated - keeping the base text")
                return None, "error"

            enhanced_text = first_text(message)

            # Calculate enhancement metrics
            char_diff = len(enhanced_text) - len(reference_text)
            char_change_pct = (char_diff / len(reference_text) * 100) if len(reference_text) > 0 else 0

            logger.info(f"✓ Vision AI RAG enhancement complete: {len(enhanced_text)} chars")
            logger.info(f"  Input tokens: {message.usage.input_tokens}, Output tokens: {message.usage.output_tokens}")

            if char_diff > 0:
                logger.info(f"  Enhanced: +{char_diff} chars (+{char_change_pct:.1f}%) - added content/corrections")
            elif char_diff < 0:
                logger.info(f"  Cleaned: {char_diff} chars ({char_change_pct:.1f}%) - removed artifacts/duplicates")
            else:
                logger.info(f"  Optimized: maintained {len(enhanced_text)} chars - corrected reading order")

            # Word count comparison for better quality indication
            ref_words = len(reference_text.split())
            enhanced_words = len(enhanced_text.split())
            word_diff = enhanced_words - ref_words

            if abs(word_diff) > 10:
                if word_diff > 0:
                    logger.info(f"  Content gain: +{word_diff} words recovered")
                else:
                    logger.info(f"  Cleanup: {abs(word_diff)} words removed (likely artifacts)")

            return enhanced_text, f"{original_method}_vision_enhanced"

        except Exception as e:
            logger.error(f"Error during Vision AI enhancement: {e}")
            return None, "error"

    def encode_image_to_base64(self, image, format="JPEG", max_dimension=2048):
        """Convert PIL Image to base64 string for API."""
        try:
            from PIL import Image

            width, height = image.size
            if max(width, height) > max_dimension:
                scale = max_dimension / max(width, height)
                new_width = int(width * scale)
                new_height = int(height * scale)
                image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)

            if image.mode == 'RGBA':
                image = image.convert('RGB')

            buffered = BytesIO()
            image.save(buffered, format=format, quality=85 if format == "JPEG" else None)
            img_bytes = buffered.getvalue()
            img_base64 = base64.b64encode(img_bytes).decode('utf-8')

            media_type = f"image/{format.lower()}"
            return img_base64, media_type

        except Exception as e:
            logger.error(f"Error encoding image: {e}")
            return None, None

    def get_anthropic_client(self):
        """Get the cached poster API client without changing shared auth defaults."""
        if self._client is not None:
            return self._client
        try:
            self._client = get_model_route_client() if uses_model_route() else _get_shared_client()
        except RuntimeError:
            logger.error("Cannot create Anthropic client - API credentials not found")
            return None
        return self._client

    def extract_poster_structure_vision(self, pdf_path: Path, extracted_text: str = None, poster_image=None, encoded_image: Tuple[str, str] = None) -> Dict:
        """Use Vision AI to identify poster structure and extract metadata

        Args:
            pdf_path: Path to PDF file
            extracted_text: Optional extracted text (unused, kept for backward compatibility)
            poster_image: Optional pre-converted PIL Image (for performance)
            encoded_image: Optional pre-encoded (base64, media_type) tuple

        Returns:
            Dictionary with poster structure info (title, authors, sections, layout)
        """
        try:
            client = self.get_anthropic_client()
            if not client:
                logger.warning("API credentials not found for structure extraction")
                return {}

            if encoded_image:
                img_base64, media_type = encoded_image
            else:
                if poster_image is not None:
                    image = poster_image
                else:
                    image = self.convert_pdf_to_image(pdf_path, dpi=self.STRUCTURE_VISION_DPI)
                    if image is None:
                        return {}

                img_base64, media_type = self.encode_image_to_base64(image, format="JPEG")
                if img_base64 is None:
                    return {}

            prompt = """Analyze the structure and metadata of this scientific poster.

Extract:
1. Poster title (exact text)
2. Authors and affiliations
3. All major section headers visible as larger/bold/colored text (use exact names as shown)
4. Layout structure (single-column, two-column, three-column, irregular)
5. Reading order for sections (top-to-bottom, left-to-right)
6. Number of figures/charts visible
7. Approximate location of each section and figure positions

Format as JSON:
{
    "title": "...",
    "authors": "...",
    "affiliation": "...",
    "layout_type": "two-column",
    "sections": [
        {"name": "Title", "location": "top-center", "order": 1},
        {"name": "Abstract", "location": "top-left", "order": 2},
        {"name": "Methods", "location": "middle-left", "order": 3},
        {"name": "Results", "location": "middle-right", "order": 4},
        {"name": "Conclusions", "location": "bottom", "order": 5}
    ],
    "sections_present": ["Abstract", "Methods", "Results", "Conclusions"],
    "reading_order": ["Title", "Abstract", "Background", "Methods", "Results", "Discussion", "Conclusions"],
    "num_figures": 5,
    "figure_positions": ["right-column", "bottom-left"],
    "layout_notes": "Two-column layout with figures on right"
}

Be specific about section names as they appear on the poster (e.g., "BACKGROUND" not "Introduction" if that's what's shown)."""

            logger.info("Analyzing poster structure with Vision AI...")

            # A reply cut off at the token limit is not valid JSON and used to be discarded whole, which left the
            # header without its authors on most posters. Retry with a larger limit before giving up.
            message = None
            for max_tokens in self.STRUCTURE_MAX_TOKENS_STEPS:
                message = client.messages.create(
                    model=self.VISION_MODEL,
                    max_tokens=max_tokens,
                    messages=[{
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": img_base64,
                                },
                            },
                            {
                                "type": "text",
                                "text": prompt
                            }
                        ],
                    }]
                )
                if getattr(message, "stop_reason", None) != "max_tokens":
                    break
                logger.warning(f"⚠ Structure reply hit the {max_tokens}-token limit")

            response_text = first_text(message)
            structure = self.parse_json_response(response_text)

            if structure:
                logger.info(f"✓ Extracted poster structure")
                # A field the model leaves null ("title": null) is present with the value None, so .get(key, default)
                # does not apply the default. These lines are only logging and must never cost the structure.
                logger.info(f"  Title: {str(structure.get('title') or 'N/A')[:60]}...")
                logger.info(f"  Sections: {', '.join(str(s) for s in (structure.get('sections_present') or []) if s)}")
            else:
                logger.warning("Could not parse structure from Vision response")
                structure = {}

            return structure

        except Exception as e:
            logger.error(f"Error extracting structure with vision: {e}")
            return {}

    def build_vision_context(self, extracted_text: str, structure: Dict = None) -> str:
        """Build optimized context for Vision AI figure analysis

        Selects most relevant parts of text instead of just first 3000 chars

        Args:
            extracted_text: Full OCR text
            structure: Optional structure metadata

        Returns:
            Formatted context string for Vision prompt
        """
        context_parts = []

        # Extract title (first line or from structure)
        if structure and structure.get('title'):
            title = structure['title']
        else:
            lines = extracted_text.split('\n')
            title = lines[0].strip() if lines else ''

        if title:
            context_parts.append(f"POSTER TITLE:\n{title}\n")

        # Extract abstract (first 500 chars or identified section)
        abstract = ""
        if 'ABSTRACT' in extracted_text.upper():
            abstract_match = re.search(r'ABSTRACT[:\n]+(.*?)(?=\n[A-Z]{3,}|\Z)',
                                       extracted_text, re.IGNORECASE | re.DOTALL)
            if abstract_match:
                abstract = abstract_match.group(1).strip()[:500]

        if abstract:
            context_parts.append(f"ABSTRACT:\n{abstract}\n")

        # Extract figure captions
        captions = self.extract_figure_captions(extracted_text)
        if captions:
            context_parts.append("FIGURE CAPTIONS FROM TEXT:")
            for fig_num, caption in sorted(captions.items()):
                context_parts.append(f"  Figure {fig_num}: {caption}")
            context_parts.append("")

        # Extract methods summary (first 300 chars)
        if 'METHOD' in extracted_text.upper():
            methods_match = re.search(r'METHOD[Ss]?[:\n]+(.*?)(?=\n[A-Z]{3,}|\Z)',
                                      extracted_text, re.IGNORECASE | re.DOTALL)
            if methods_match:
                methods = methods_match.group(1).strip()[:300]
                context_parts.append(f"METHODS (summary):\n{methods}\n")

        context = '\n'.join(context_parts)

        # If still too short, add beginning of full text
        if len(context) < 1000:
            context += f"\n\nADDITIONAL CONTEXT:\n{extracted_text[:2000]}\n"

        return context

    def analyze_figures_with_vision(self, pdf_path: Path, poster_num: str, extracted_text: str = None, poster_image=None, encoded_image: Tuple[str, str] = None) -> List[Dict]:
        """Use Claude Vision API to identify and analyze figures

        Args:
            pdf_path: Path to PDF file
            poster_num: Poster number/identifier
            extracted_text: Optional extracted text from poster for context
            poster_image: Optional pre-converted PIL Image (for performance)
            encoded_image: Optional pre-encoded (base64, media_type) tuple
        """
        try:
            client = self.get_anthropic_client()
            if not client:
                logger.error("API credentials not found")
                return []

            if encoded_image:
                img_base64, media_type = encoded_image
            else:
                if poster_image is not None:
                    image = poster_image
                else:
                    image = self.convert_pdf_to_image(pdf_path, dpi=self.DEFAULT_VISION_DPI)
                    if image is None:
                        logger.error("Failed to convert PDF to image")
                        return []

                img_base64, media_type = self.encode_image_to_base64(image, format="JPEG")
                if img_base64 is None:
                    logger.error("Failed to encode image")
                    return []

            # Build prompt with optimized text context
            base_prompt = """Analyze this scientific poster and extract detailed information about all figures/charts.

For each distinct figure or chart panel, provide:
1. Figure number/label (as it appears on the poster)
2. Figure title/caption (if visible on the figure)
3. Detailed description of what the figure shows
4. Key findings or results illustrated
5. Figure type (e.g., bar chart, line plot, scatter plot, heatmap, microscopy image, etc.)
6. Any statistical significance markers or p-values
7. Position/location on the poster (optional, if relevant)

Return ONE entry per labelled panel, retaining its parent figure number (e.g.,
2A, 2C, 2D). Preserve nonconsecutive letters exactly; do not invent missing panels
or hide several labelled panels behind one whole-parent entry such as "2".
Workflow step numbers and logos are NOT figure numbers or panel labels. A scientific
workflow diagram may be one graphic, but its numbered steps are not separate figures.
Include unnumbered scientific graphics with figure_number "Unnumbered" and
unnumbered true; never invent numbered figures for them. Exclude decorative logos."""

            if extracted_text:
                # Use optimized context builder
                context = self.build_vision_context(extracted_text)
                context_prompt = f"""

CONTEXT FROM EXTRACTED TEXT:
---
{context}
---

Use this context to better understand the research question, figure captions, and statistical details. Match figure descriptions with their captions."""
                full_prompt = base_prompt + context_prompt
                logger.info("Including optimized text context for vision analysis")
            else:
                full_prompt = base_prompt
                logger.info("Analyzing without text context (text not available)")

            full_prompt += """

Format as JSON:
{
    "poster_title": "...",
    "figures": [
        {
            "figure_number": "1",
            "title": "...",
            "caption": "Complete caption text as shown near/below the figure",
            "description": "...",
            "key_findings": ["...", "..."],
            "figure_type": "...",
            "statistical_notes": "..."
        }
    ]
}

IMPORTANT: For each figure, also extract its complete caption text (usually found below or near the figure, starting with "Figure X:" or "Fig X:"). Include the full caption in the "caption" field."""

            # Call Claude Vision API
            logger.info("Analyzing poster with Claude Vision API...")

            # A reply cut off at the token limit loses the last figures of the list, which then
            # look like figures nobody described. Retry with a larger budget before settling
            # for the entries that survive the truncation.
            message = None
            for max_tokens in self.FIGURE_DETECTION_MAX_TOKENS_STEPS:
                message = client.messages.create(
                    model=self.VISION_MODEL,
                    max_tokens=max_tokens,
                    messages=[{
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": img_base64,
                                },
                            },
                            {
                                "type": "text",
                                "text": full_prompt
                            }
                        ],
                    }]
                )
                if message.stop_reason != "max_tokens":
                    break
                logger.warning(f"⚠ Figure analysis response hit the {max_tokens}-token limit")

            response_text = first_text(message)
            logger.info(f"✓ Received analysis from Claude")
            logger.info(f"Input tokens: {message.usage.input_tokens}, Output tokens: {message.usage.output_tokens}")

            if message.stop_reason == "max_tokens":
                logger.warning("⚠ Figure analysis response was truncated (hit max_tokens limit) - attempting recovery")

            # Parse JSON response
            figures_data = self.parse_json_response(response_text)
            if figures_data and 'figures' in figures_data:
                logger.info(f"✓ Identified {len(figures_data['figures'])} figures")
                return figures_data['figures']
            else:
                logger.warning("Could not parse figure data from response")
                return []

        except ImportError:
            logger.error("anthropic package not installed. Install with: conda install -c conda-forge anthropic")
            return []
        except Exception as e:
            logger.error(f"Error analyzing figures with vision: {e}")
            return []

    def enhance_figure_with_detailed_analysis(self, image_or_path_or_encoded, figure: Dict,
                                             extracted_text: str = None) -> Dict:
        """Stage 2: Enhance figure with detailed Vision AI analysis

        Performs focused analysis on individual figure region for more detail

        Args:
            image_or_path_or_encoded: Pre-encoded (base64, media_type) tuple, PIL Image, or Path to PDF
            figure: Figure dict from Stage 1 with basic info
            extracted_text: Optional text for additional context

        Returns:
            Enhanced figure dictionary
        """
        try:
            client = self.get_anthropic_client()
            if not client:
                return figure

            # Accept pre-encoded image, PIL Image, or path
            if isinstance(image_or_path_or_encoded, tuple) and len(image_or_path_or_encoded) == 2:
                img_base64, media_type = image_or_path_or_encoded
            else:
                from PIL import Image as PILImage
                if isinstance(image_or_path_or_encoded, PILImage.Image):
                    image = image_or_path_or_encoded
                else:
                    image = self.convert_pdf_to_image(image_or_path_or_encoded, dpi=self.DEFAULT_VISION_DPI)
                    if image is None:
                        return figure

                img_base64, media_type = self.encode_image_to_base64(image, format="JPEG")
                if img_base64 is None:
                    return figure

            fig_num = figure.get('figure_number') or figure.get('number') or '?'
            fig_title = figure.get('title', '')
            fig_type = figure.get('figure_type') or figure.get('type') or ''

            # Build focused prompt
            prompt = f"""Focus on Figure {fig_num} in this poster ({fig_type}: "{fig_title}").

Provide DETAILED analysis:
1. Axis labels and units (for charts/plots)
2. All visible data series or groups
3. Exact statistical values if readable (means, error bars, p-values)
4. Color coding and legend interpretation
5. Sample sizes if shown
6. Any annotations or callouts
7. What experimental comparison is being shown
8. What is the main conclusion from this figure

Be specific and quantitative where possible."""

            if extracted_text:
                # Find context around this figure
                fig_pattern = rf'Fig(?:ure)?\s*{re.escape(str(fig_num))}'
                match = re.search(fig_pattern, extracted_text, re.IGNORECASE)
                if match:
                    context_start = max(0, match.start() - 300)
                    context_end = min(len(extracted_text), match.end() + 300)
                    fig_context = extracted_text[context_start:context_end]
                    prompt += f"\n\nTEXT CONTEXT:\n{fig_context}"

            prompt += "\n\nProvide response as plain text (not JSON)."

            logger.info(f"  Detailed analysis of Figure {fig_num}...")

            # A reply that stops at the output limit is incomplete. It is asked for again with a larger limit, and if it is still
            # cut off at the last one the text is kept but says so, so a description that ends mid-sentence is never presented as complete.
            message = None
            for max_tokens in self.DETAILED_ANALYSIS_MAX_TOKENS_STEPS:
                message = client.messages.create(
                    model=self.VISION_MODEL,
                    max_tokens=max_tokens,
                    messages=[{
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": img_base64,
                                },
                            },
                            {
                                "type": "text",
                                "text": prompt
                            }
                        ],
                    }]
                )
                if getattr(message, "stop_reason", None) != "max_tokens":
                    break
                logger.warning(f"⚠ Detailed analysis of Figure {fig_num} hit the {max_tokens}-token limit")

            detailed_analysis = first_text(message)
            if getattr(message, "stop_reason", None) == "max_tokens":
                detailed_analysis = detailed_analysis.rstrip() + "\n\n" + self.TRUNCATION_NOTE
                figure['detailed_analysis_truncated'] = True
            figure['detailed_analysis'] = detailed_analysis
            logger.info(f"    ✓ Added detailed analysis ({len(detailed_analysis)} chars)")

            return figure

        except Exception as e:
            logger.error(f"Error in detailed figure analysis: {e}")
            return figure

    def analyze_figures_with_vision_fallback(self, pdf_path: Path, poster_num: str, extracted_text: str = None, encoded_image: Tuple[str, str] = None) -> List[Dict]:
        """Fallback figure detection with more explicit prompt

        Used when standard detection returns 0 figures

        Args:
            pdf_path: Path to PDF file
            poster_num: Poster number/identifier
            extracted_text: Optional extracted text from poster for context
            encoded_image: Optional pre-encoded (base64, media_type) tuple

        Returns:
            List of figure dictionaries
        """
        try:
            client = self.get_anthropic_client()

            if encoded_image:
                img_base64, media_type = encoded_image
            else:
                image = self.convert_pdf_to_image(pdf_path, dpi=self.DEFAULT_VISION_DPI)
                if image is None:
                    return []

                img_base64, media_type = self.encode_image_to_base64(image, format="JPEG")
                if img_base64 is None:
                    return []

            # More explicit prompt focusing on counting
            prompt = """Look very carefully at this scientific poster image.

IMPORTANT: Count ALL visible charts, graphs, plots, diagrams, images, or data visualizations.

Return one entry per labelled panel, keeping its parent figure number (2A, 2C,
2D); preserve nonconsecutive letters and never combine panels into one parent.
Workflow step numbers are not figure labels; logos are not scientific figures.
Identify unnumbered scientific graphics as Unnumbered, without inventing numbers.

How many distinct figures, charts, or graphs do you see? Please count carefully and then describe each one briefly.

Format your response as:
FIGURE_COUNT: [number]

Then for each figure:
Figure [actual number and panel label, or Unnumbered]: [brief description]
"""

            response = client.messages.create(
                model=self.VISION_MODEL,
                max_tokens=2048,
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": img_base64
                            }
                        },
                        {"type": "text", "text": prompt}
                    ]
                }]
            )

            result_text = first_text(response)
            logger.info(f"Fallback detection response: {result_text[:500]}")

            # Parse response for figures
            figures = []
            count_match = re.search(r'FIGURE_COUNT:\s*(\d+)', result_text)
            if count_match:
                count = int(count_match.group(1))
                logger.info(f"Fallback detected {count} figures")

                # Extract figure descriptions
                figure_pattern = re.compile(r'Figure\s+([^:\n]+):\s*([^\n]+)', re.IGNORECASE)
                for match in figure_pattern.finditer(result_text):
                    fig_num = match.group(1).strip()
                    description = match.group(2).strip()
                    figures.append({
                        'figure_number': fig_num,
                        'number': fig_num,
                        'description': description,
                        'figure_type': 'Unknown',
                        'type': 'Unknown',
                        'key_findings': []
                    })

            return figures

        except Exception as e:
            logger.error(f"Fallback figure detection failed: {e}")
            return []

    def analyze_figures_two_stage(self, pdf_path: Path, poster_num: str,
                                  extracted_text: str = None, poster_image=None, encoded_image: Tuple[str, str] = None) -> List[Dict]:
        """Two-stage Vision AI figure analysis with parallel Stage 2 processing

        Stage 1: Identify all figures and get basic descriptions
        Stage 2: Detailed analysis of each figure individually (PARALLEL)

        Args:
            pdf_path: Path to PDF
            poster_num: Poster identifier
            extracted_text: Optional text for context
            poster_image: Optional pre-converted PIL Image (for performance)
            encoded_image: Optional pre-encoded (base64, media_type) tuple

        Returns:
            List of figure dictionaries with detailed analysis
        """
        logger.info("Starting two-stage figure analysis...")

        # Stage 1: Overview (use pre-encoded image)
        figures = self.analyze_figures_with_vision(pdf_path, poster_num, extracted_text, poster_image=poster_image, encoded_image=encoded_image)

        # Fallback: If no figures detected, try again with more explicit prompt
        if not figures:
            logger.warning("No figures identified in Stage 1 - trying fallback detection")
            figures = self.analyze_figures_with_vision_fallback(pdf_path, poster_num, extracted_text, encoded_image=encoded_image)

        if not figures:
            logger.warning("No figures identified even after fallback attempt")
            return []

        logger.info(f"Stage 1 complete: {len(figures)} figures identified")

        # Stage 2: Detailed analysis of each figure (PARALLEL)
        logger.info(f"Stage 2: Detailed analysis of {len(figures)} figures (parallel processing)...")

        max_workers = min(self.MAX_PARALLEL_FIGURE_WORKERS, len(figures))

        enhanced_figures = [None] * len(figures)  # Preserve order

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Pass pre-encoded image to avoid redundant encoding in threads
            image_arg = encoded_image if encoded_image else (poster_image if poster_image else pdf_path)
            future_to_index = {}
            for i, fig in enumerate(figures):
                future = executor.submit(
                    self.enhance_figure_with_detailed_analysis,
                    image_arg, fig, extracted_text
                )
                future_to_index[future] = i

            # Collect results as they complete
            completed = 0
            failed = 0
            for future in as_completed(future_to_index):
                idx = future_to_index[future]
                try:
                    enhanced_fig = future.result()
                    if enhanced_fig is None:
                        logger.warning(f"  ⚠ Figure {idx+1} returned None - using Stage 1 data")
                        enhanced_figures[idx] = figures[idx]
                        failed += 1
                    else:
                        enhanced_figures[idx] = enhanced_fig
                    completed += 1
                    logger.info(f"  ✓ Figure {idx+1}/{len(figures)} complete ({completed}/{len(figures)} done)")
                except Exception as e:
                    logger.error(f"  ✗ Figure {idx+1} detailed analysis failed: {type(e).__name__}: {str(e)}")
                    # Use original figure if detailed analysis fails
                    enhanced_figures[idx] = figures[idx]
                    failed += 1
                    completed += 1

        if failed > 0:
            logger.warning(f"⚠ {failed}/{len(figures)} figures failed Stage 2 - using Stage 1 data as fallback")

        logger.info(f"✓ Two-stage analysis complete (parallel processing)")
        return enhanced_figures

    def extract_figure_captions_vision(self, pdf_path: Path, figures_list: List[Dict], extracted_text: str, poster_image=None, encoded_image: Tuple[str, str] = None) -> Dict[str, str]:
        """Use Vision AI to extract clean, accurate figure captions

        Args:
            pdf_path: Path to PDF
            figures_list: List of identified figures from Stage 1
            extracted_text: Full extracted text (for cross-reference)
            poster_image: Optional pre-converted PIL Image (for performance)
            encoded_image: Optional pre-encoded (base64, media_type) tuple

        Returns:
            Dictionary mapping figure numbers to clean captions
        """
        if not figures_list:
            return {}

        try:
            client = self.get_anthropic_client()
            if not client:
                logger.warning("Cannot extract captions via Vision - using text-based extraction")
                return self.extract_figure_captions(extracted_text)

            if encoded_image:
                img_base64, media_type = encoded_image
            else:
                if poster_image is not None:
                    image = poster_image
                else:
                    image = self.convert_pdf_to_image(pdf_path, dpi=self.DEFAULT_VISION_DPI)
                    if image is None:
                        logger.warning("Failed to convert PDF for caption extraction")
                        return self.extract_figure_captions(extracted_text)

                img_base64, media_type = self.encode_image_to_base64(image, format="JPEG")
                if img_base64 is None:
                    logger.warning("Failed to encode image for caption extraction")
                    return self.extract_figure_captions(extracted_text)

            # Build caption extraction prompt
            figure_summary = "\n".join([f"Figure {fig.get('figure_number', fig.get('number', '?'))}: {fig.get('description', 'Unknown')}"
                                        for fig in figures_list])

            prompt = f"""I've identified {len(figures_list)} figures in this poster:
{figure_summary}

For EACH figure, extract the complete caption text that appears near or below it.
Captions typically start with "Figure X:" or "Fig X:" or similar.

REFERENCE TEXT (may contain caption fragments):
---
{extracted_text[:3000]}
---

Your task:
1. For each figure, find its caption on the poster image
2. Extract the COMPLETE caption text
3. Remove any template artifacts or printing instructions
4. Preserve scientific terminology, statistics, and formatting

Output format (one line per figure):
Figure 1: [complete caption text, cleaned of artifacts]
Figure 2: [complete caption text, cleaned of artifacts]
...

Extract ONLY the caption text that describes what the figure shows, not the figure content itself.
"""

            logger.info("🔍 Extracting figure captions via Vision AI...")

            response = client.messages.create(
                model=self.VISION_MODEL,
                max_tokens=2048,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": img_base64}},
                        {"type": "text", "text": prompt}
                    ]
                }]
            )

            # Parse response into caption dictionary
            captions = {}
            caption_text = first_text(response)

            # Match "Figure X: caption" patterns
            caption_pattern = re.compile(r'Figure\s+(\d+|[A-Z]):\s*(.+?)(?=\nFigure|\Z)', re.IGNORECASE | re.DOTALL)

            for match in caption_pattern.finditer(caption_text):
                fig_num = match.group(1)
                caption = match.group(2).strip()
                # Clean caption of template artifacts
                caption = self.remove_template_artifacts(caption)
                # Remove excessive whitespace
                caption = re.sub(r'\s+', ' ', caption).strip()
                captions[fig_num] = caption

            logger.info(f"✓ Extracted {len(captions)} figure captions via Vision AI")

            return captions

        except Exception as e:
            logger.error(f"Error extracting captions via Vision: {e}")
            # Fallback to text-based extraction
            return self.extract_figure_captions(extracted_text)

    def parse_structure_with_vision(self, pdf_path: Path, extracted_text: str, poster_image=None, encoded_image: Tuple[str, str] = None) -> Optional[Dict[str, Any]]:
        """Use Vision AI to identify poster structure and section headers

        Handles:
        - Non-standard section names (BACKGROUND vs Introduction)
        - Visual styling (font size, bold, color)
        - Multi-column layouts
        - Section boundaries

        Args:
            pdf_path: Path to PDF
            extracted_text: Extracted text for content identification
            poster_image: Optional pre-converted PIL Image (for performance)
            encoded_image: Optional pre-encoded (base64, media_type) tuple

        Returns:
            Dictionary with structure information or None if failed
        """
        try:
            client = self.get_anthropic_client()
            if not client:
                logger.warning("Vision structure parsing unavailable - using text-based parsing")
                return None

            if encoded_image:
                img_base64, media_type = encoded_image
            else:
                if poster_image is not None:
                    image = poster_image
                else:
                    image = self.convert_pdf_to_image(pdf_path, dpi=self.STRUCTURE_VISION_DPI)
                    if image is None:
                        return None

                img_base64, media_type = self.encode_image_to_base64(image, format="JPEG")
                if img_base64 is None:
                    return None

            prompt = f"""Analyze the structure of this scientific poster.

REFERENCE TEXT (for section content identification):
---
{extracted_text[:5000]}
---

Identify:
1. All major section headers visible as larger/bold/colored text
2. Section names (may be non-standard: BACKGROUND, HYPOTHESIS, OBJECTIVES, etc.)
3. Layout structure (single column, two-column, three-column, irregular)
4. Approximate location of each section (top/middle/bottom, left/center/right)
5. Reading order for sections

Output JSON format:
{{
  "layout_type": "multi-column-2" or "single-column" or "three-column",
  "sections": [
    {{"name": "Title", "location": "top-center", "order": 1}},
    {{"name": "Abstract", "location": "top-left", "order": 2}},
    {{"name": "Methods", "location": "middle-left", "order": 3}},
    {{"name": "Results", "location": "middle-right", "order": 4}}
  ],
  "reading_order": ["Title", "Abstract", "Background", "Methods", "Results", "Discussion", "Conclusions"],
  "figure_positions": ["right-column", "bottom-left", "bottom-right"]
}}

Be specific about section names as they appear on the poster (e.g., "BACKGROUND" not "Introduction" if that's what's shown).
"""

            logger.info("🔍 Analyzing poster structure via Vision AI...")

            response = client.messages.create(
                model=self.VISION_MODEL,
                max_tokens=1024,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": img_base64}},
                        {"type": "text", "text": prompt}
                    ]
                }]
            )

            # Parse JSON response
            structure_data = self.parse_json_response(first_text(response))

            if structure_data:
                layout = structure_data.get('layout_type', 'unknown')
                sections = structure_data.get('sections', [])
                logger.info(f"✓ Vision-based structure: {layout}, {len(sections)} sections identified")
                return structure_data
            else:
                logger.warning("Failed to parse Vision structure response")
                return None

        except Exception as e:
            logger.error(f"Error in Vision structure parsing: {e}")
            return None

    def parse_json_response(self, response_text: str):
        """Parse JSON from Claude's response, with truncation recovery."""
        json_str = response_text

        # Extract from markdown code block if present
        if "```json" in json_str:
            json_start = json_str.find("```json") + 7
            json_end = json_str.find("```", json_start)
            json_str = json_str[json_start:json_end].strip() if json_end > json_start else json_str[json_start:].strip()
        elif "```" in json_str:
            json_start = json_str.find("```") + 3
            json_end = json_str.find("```", json_start)
            json_str = json_str[json_start:json_end].strip() if json_end > json_start else json_str[json_start:].strip()

        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass

        # Truncation recovery: find the last complete figure object in a "figures" array
        figures_key = '"figures"'
        if figures_key in json_str:
            # Find the last complete figure object by looking for "}," or "}" before truncation
            last_complete = json_str.rfind('},')
            last_single = json_str.rfind('}')

            # Try closing at last "}," (end of a complete array element)
            if last_complete > json_str.find(figures_key):
                candidate = json_str[:last_complete + 1] + ']}'
                try:
                    result = json.loads(candidate)
                    logger.info(f"✓ Recovered truncated JSON (figures array closed after last complete entry)")
                    return result
                except json.JSONDecodeError:
                    pass

            # Try closing at last "}" (might be the last figure without trailing comma)
            if last_single > json_str.find(figures_key):
                candidate = json_str[:last_single + 1] + ']}'
                try:
                    result = json.loads(candidate)
                    logger.info(f"✓ Recovered truncated JSON (closed at last brace)")
                    return result
                except json.JSONDecodeError:
                    pass

        # Generic recovery: find last valid closing brace
        last_brace = json_str.rfind('}')
        if last_brace > 0:
            try:
                result = json.loads(json_str[:last_brace + 1])
                logger.info(f"✓ Recovered truncated JSON (generic brace recovery)")
                return result
            except json.JSONDecodeError:
                pass

        return None

    def extract_figure_captions(self, text: str) -> Dict[str, str]:
        """Extract figure captions from OCR text

        Looks for patterns like:
        - "Figure 1: Caption text"
        - "Fig. 2: Caption text"
        - "Fig 3. Caption text"
        - "Fig.1 //** Caption text"  (handles special poster format)

        Extracts captions up to next figure mention or paragraph break.

        Returns:
            Dictionary mapping figure number to caption text
        """
        captions = {}

        # Enhanced patterns to match various figure caption formats
        # Capture everything until next figure mention or double newline
        patterns = [
            # Standard formats with flexible caption capture
            r'Figure\s+(\d+)[:\.]?\s*//\*\*\s*([^\n]+(?:\n(?!Fig|Figure|\n)[^\n]+)*)',
            r'Fig\.\s*(\d+)[:\.]?\s*//\*\*\s*([^\n]+(?:\n(?!Fig|Figure|\n)[^\n]+)*)',
            r'Fig\s+(\d+)[:\.]?\s*//\*\*\s*([^\n]+(?:\n(?!Fig|Figure|\n)[^\n]+)*)',
            r'Figure\s+(\d+)[:\.]?\s*([^\n]+(?:\n(?!Fig|Figure|\n)[^\n]+)*)',
            r'Fig\.\s*(\d+)[:\.]?\s*([^\n]+(?:\n(?!Fig|Figure|\n)[^\n]+)*)',
            r'Fig\s+(\d+)[:\.]?\s*([^\n]+(?:\n(?!Fig|Figure|\n)[^\n]+)*)',
        ]

        for pattern in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE)
            for match in matches:
                fig_num = match.group(1)
                caption = match.group(2).strip()

                # Clean up caption: remove excessive whitespace, limit to reasonable length
                caption = re.sub(r'\s+', ' ', caption)  # Normalize whitespace

                # Strip OCR delimiter artifacts that leak through when the poster
                # uses `Figure N: // ... **` style headers and the //** boundary
                # regex doesn't match cleanly. Leading `//`, `///` and trailing
                # `**`/`***` are template artifacts, not part of the caption.
                caption = re.sub(r'^/+\s*', '', caption)
                caption = re.sub(r'\s*\*+\s*$', '', caption)
                caption = caption.strip()

                # Take first 500 chars if caption is too long (while preserving sentence boundaries)
                if len(caption) > 500:
                    # Try to break at sentence boundary
                    truncate_pos = caption.rfind('.', 0, 500)
                    if truncate_pos > 300:  # Reasonable sentence found
                        caption = caption[:truncate_pos + 1]
                    else:
                        caption = caption[:500] + '...'

                # Keep longest caption found for each figure number
                if fig_num not in captions or len(caption) > len(captions.get(fig_num, '')):
                    captions[fig_num] = caption

        if captions:
            logger.info(f"✓ Extracted {len(captions)} figure captions from text")

        return captions

    def log_quality(self, poster_num: str, quality_scores: Dict, saved: bool, filename: str = ""):
        """Log quality information to quality log file with timestamp

        Args:
            poster_num: Poster number/ID
            quality_scores: Quality score dictionary
            saved: Whether markdown was saved (False if quality too low)
            filename: Original PDF filename (without path)
        """
        from datetime import datetime

        status = "SAVED" if saved else "SKIPPED"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = f"{timestamp}\t{poster_num}\t{quality_scores['overall']}\t{quality_scores['assessment']}\t{status}\t{filename}\n"

        with open(self.quality_log_path, 'a', encoding='utf-8') as f:
            f.write(log_entry)

    # ── Figure and sub-figure counting (figure-caption consistency check) ─────
    # A poster caption names a figure once ("Figure 2.") and lists its panels
    # inside the caption, whereas the vision analysis returns one entry per
    # figure *or panel* ("1", "2A", "2B", ...). Both sides are therefore counted
    # per sub-figure, however the poster presents its panels: a Figure 2 whose
    # caption lists panels A-D is four things to describe.
    #
    # Ambiguous text must not invent panels. Related explicit markers count even
    # when letters are nonconsecutive; "(A) (C) (E)" does not imply B or D.
    # Sample sizes, H&E and an incidental lone bracketed letter are not panels.

    # A list of panel letters: "A", "A-D", "A, B", "A and B", "A, B, and C",
    # "A to C"; the figure number may be repeated ("2A-2D"). Every letter stands
    # alone, so words such as "Aim" or "ABC" are not panel lists. A dash makes a
    # range only when it is tight ("A-D") or closes a bracket ("(A - D)"): in
    # "Figure 3A - T cell" or "A-K-means" the dash separates a panel from its title.
    # Every separator can be read in one way only, and whitespace runs are bounded,
    # so that long or padded text cannot make the matching slow.
    _PANEL_ITEM = r'(?:\d{1,2}[ \t]{0,3})?[A-Za-z](?![A-Za-z0-9])'
    _PANEL_LIST = (
        r'[A-Za-z](?![A-Za-z0-9])'
        r'(?:[-–—]' + _PANEL_ITEM + r'(?![-–—][A-Za-z0-9])'
        r'|[ \t]{1,3}[-–—][ \t]{1,3}' + _PANEL_ITEM + r'(?=[ \t]{0,3}[)\]])'
        r'|[ \t]{0,3}(?:,[ \t]{0,3}(?:(?:and|to|through)\b[ \t]{0,3})?|(?:and|to|through)\b[ \t]{0,3})'
        + _PANEL_ITEM + r')*')
    # A figure has fewer panels than this; a wider "range" ("A-T cell") is not one.
    _MAX_PANELS = 16
    # "Figure 2", "Fig. 2", "Figs 2", "FIGURE 2" (not "Figure S2": supplementary). Text layers
    # often separate the word from its number with a non-breaking or other Unicode space
    # ("Figure\xa03."), so any horizontal space counts, but never a line break.
    _FIGURE_NUMBER = r'(?<![A-Za-z0-9])fig(?:ures?|s)?\.?[^\S\r\n]{0,3}(\d{1,2})(?!\d)'
    _PANEL_LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    # "Supplementary Figure 2", "Extended Data Fig. 1 (A-D)": not figures of the poster,
    # nor are the panels listed after them. A supplementary caption on a line of its
    # own also ends the caption above it.
    _SUPPLEMENTARY_FIGURE_RE = re.compile(
        r'\b(?:supplement(?:ary|al)?|suppl?\.?|extended[ \t]+data|online)[ \t]+'
        r'fig(?:ures?|s)?\.?[ \t]{0,3}[A-Za-z]?\d{1,3}[A-Za-z]?'
        r'(?:[ \t]{0,3}[(\[][ \t]{0,3}' + _PANEL_LIST + r'[ \t]{0,3}[)\]])?', re.IGNORECASE)
    _SUPPLEMENTARY_CAPTION_RE = re.compile(
        r'^[ \t>#*_•–-]*(?:supplement(?:ary|al)?|suppl?\.?|extended[ \t]+data|online)[ \t]+'
        r'fig(?:ures?|s)?\.?[ \t]{0,3}[A-Za-z]?\d{1,3}[A-Za-z]?[^\n]*(?:\n(?![ \t]*(?:\n|#{1,6}[ \t]))[^\n]*)*',
        re.IGNORECASE | re.MULTILINE)

    # Start of a caption, or of its heading, at the beginning of a line or of a
    # sentence, after optional markdown decoration: "### Figure 1. Title",
    # "**Figure 1 | Title.**", "Fig. 2: ...", "FIGURE 3 - ...", "Figure 4 Title".
    # A panel may be attached ("Figure 4A.") or bracketed ("Figure 4 (A-C)").
    # References inside a sentence ("as shown in Figure 4.") are not captions.
    _CAPTION_START_RE = re.compile(
        r'(?:^|(?<=[.!?;:)\]]))[ \t>#*_•–-]*fig(?:ures?|s)?\.?[^\S\r\n]{0,3}(\d{1,2})(?!\d)'
        r'(?:(?P<attached>' + _PANEL_LIST + r')'
        r'|[^\S\r\n]{0,3}[(\[][ \t]{0,3}(?P<bracketed>' + _PANEL_LIST + r')[ \t]{0,3}[)\]]'
        r'|[^\S\r\n]{0,3}(?:[.:|/–—)-]|\*|$)'
        r'|[^\S\r\n]{1,3}(?=(?-i:[A-Z(\[])))',
        re.IGNORECASE | re.MULTILINE)
    # A caption ends at a blank line or a markdown heading.
    _CAPTION_END_RE = re.compile(r'\n[ \t]*(?:\n|#{1,6}[ \t])')
    _MAX_CAPTION_CHARS = 4000

    # How a caption points at its own panels: "(A)", "[a]", "(A-D)", "(A, B)",
    # "(A)-(C)"; "A)"; "Panel A", "panels B and C"; "A." or "A:" opening a line or
    # sentence ("A. Foo B. Bar"); "a, Foo; b, Bar".
    _BRACKETED_PANELS_RE = re.compile(
        r'[(\[][ \t]{0,3}(' + _PANEL_LIST + r')[ \t]{0,3}[)\]]', re.IGNORECASE)
    _BRACKETED_RANGE_RE = re.compile(
        r'[(\[][ \t]{0,3}([A-Za-z])[ \t]{0,3}[)\]][ \t]{0,3}(?:[-–—]|to\b|through\b)[ \t]{0,3}'
        r'[(\[][ \t]{0,3}([A-Za-z])[ \t]{0,3}[)\]]', re.IGNORECASE)
    _PANEL_WORD_RE = re.compile(r'\b(?:sub-?)?panels?[ \t]{1,3}\(?(' + _PANEL_LIST + r')', re.IGNORECASE)
    # Roman numerals written in brackets: "(i) (ii) (iii)", "(v) (vi)". A lowercase
    # "(i)", "(v)" or "(x)" is the numeral, not panel I, V or X, once "(ii)", "(vi)"
    # or "(xi)" shows the author is numbering that way.
    _ROMAN_NUMERAL_RE = re.compile(r'[(\[][ \t]{0,3}((?:i{2,3}|iv|vi{1,3}|ix|xi{1,3}))[ \t]{0,3}[)\]]')
    _ROMAN_LETTERS = {'i', 'v', 'x'}
    _CLOSING_PAREN_PANEL_RE = re.compile(r'(?<![^\s;,])([A-Za-z])\)')
    _CAPITAL_DOT_PANEL_RE = re.compile(
        r'(?:^|(?<=[.;:!?)\]]))[ \t>*_]*([A-Z])[.:]\*{0,2}(?=[ \t])', re.MULTILINE)
    _LETTER_COMMA_PANEL_RE = re.compile(
        r'(?:^|(?<=[.;:!?]))[ \t>*_]*([A-Za-z])[,:](?=[ \t])', re.MULTILINE)
    # A panel written with its own figure's number and a closing bracket: "3A) Text  3B) Text". The
    # bracket is what separates a list of panels from a citation ("(Fig 3A, B)", "Fig. 3A.", "grade
    # 2a-b"), and the number must be the one of the caption being read.
    _OWN_NUMBER_PANEL_RE = re.compile(r'(?<![A-Za-z0-9.(])(\d{1,2})([A-Za-z])\)(?=[ \t])')

    @classmethod
    def _own_number_panels(cls, caption: str, number: int) -> Set[str]:
        """Panels a caption lists as "<its own figure number><letter>)" (3A) ... 3B) ...); two or more."""
        found = {m.group(2).upper() for m in cls._OWN_NUMBER_PANEL_RE.finditer(caption)
                 if int(m.group(1)) == number}
        return found if len(found) >= 2 else set()

    # A line that opens with one panel letter: "A, Text", "**A.** Text", "(a) Text", "B) Text".
    _PANEL_LINE_RE = re.compile(r'[ \t>*_]*\(?([A-Za-z])(?:[.,:)]|\*{1,2})(?=[ \t*]|$)')

    @classmethod
    def _panel_lines(cls, following: str) -> Set[str]:
        """Panels listed on the lines that follow a caption's title.

        Posters (and the vision rewrite of them) often put a figure's title in one paragraph and
        list its panels line by line after a blank line: "## Figure 1. Title", then "A, Heatmap
        of ...", "B, Survival of ...". The lines name panels when they run in order from A
        without a gap (A, B, C ...), at least two of them, in one case; the run ends at the first
        line that is not the next letter or at a heading.
        """
        letters: List[str] = []
        upper: Optional[bool] = None
        for line in following.split('\n'):
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith('#'):
                break
            match = cls._PANEL_LINE_RE.match(line)
            if not match:
                if letters:
                    continue          # a continuation of the previous panel's text
                break
            token = match.group(1)
            if upper is None:
                upper = token.isupper()
            if token.isupper() != upper or ord(token.upper()) != ord('A') + len(letters):
                break
            letters.append(token.upper())
            if len(letters) >= cls._MAX_PANELS:
                break
        return set(letters) if len(letters) >= 2 else set()

    # A vision label is a figure number with an optional panel: "2", "Figure 2",
    # "2A", "2.A", "2(A)", "2A-2D"; or, when separated from the number, "2 (A)",
    # "2, panel A", "2: A". A separated letter only counts as a panel when it ends
    # the label or is followed by punctuation, so "2: A heatmap" is the whole of
    # figure 2. A panel whose figure is named elsewhere in the label ("Panel B of
    # Figure 2") or a bare panel ("B") are read too. Anything else ("Table 1",
    # "Methods schematic (unnumbered)", "Supplementary Figure 1") is not a numbered
    # figure of the poster.
    _LABEL_NUMBER_RE = re.compile(r'[\s*_`#]*(?:fig(?:ures?|s)?\.?[ \t]{0,3})?(\d{1,2})(?!\d)', re.IGNORECASE)
    _LABEL_ATTACHED_PANEL_RE = re.compile(r'[.\-–—_/]?\(?(' + _PANEL_LIST + r')\)?', re.IGNORECASE)
    _LABEL_SEPARATED_PANEL_RE = re.compile(
        r'[ \t]{0,3}[.,:;\-–—_/]?[ \t]{0,3}\(?[ \t]{0,3}(?:(?:sub-?)?panels?[ \t]{0,3})?\(?[ \t]{0,3}('
        + _PANEL_LIST + r')[ \t]{0,3}\)?(?=[ \t]{0,3}(?:$|[:;,.)\]–—(-]))', re.IGNORECASE)
    _LABEL_FIGURE_RE = re.compile(_FIGURE_NUMBER, re.IGNORECASE)
    _LABEL_BARE_PANEL_RE = re.compile(
        r'[\s(\[]*(?:(?:sub-?)?panels?[ \t]{0,3})?(' + _PANEL_LIST + r')[\s)\].:]*$', re.IGNORECASE)
    _NON_FIGURE_LABEL_RE = re.compile(r'^\W*(?:tab(?:le)?\b|suppl|extended\s+data|appendix|online)', re.IGNORECASE)
    # After one panel, a label can explicitly name more panels ("1A/B", "2A; 2B").
    # Compound labels cover the named panels, not an additional whole parent.
    _MORE_PANELS_RE = re.compile(
        r'[ \t]{0,3}\)?[ \t]{0,3}(?:[/&+;,\-–—‐‑‒−]|\band\b|\bor\b|\bto\b|\bthrough\b)[ \t]{0,3}'
        r'(?:fig(?:ures?|s)?\.?[ \t]{0,3}|panels?[ \t]{0,3})?(?:\d{1,2}[ \t]{0,3})?[(\[]?[ \t]{0,3}[A-Za-z][)\]]?'
        r'(?![A-Za-z0-9])', re.IGNORECASE)
    # A number a label carries when none of the readings above applies: "Graph 4", "Panel 4".
    _ANY_NUMBER_RE = re.compile(r'(?<![A-Za-z0-9])(\d{1,2})(?![A-Za-z0-9])')

    @classmethod
    def _expand_panel_list(cls, spec: str, figure_number: Optional[int] = None) -> Set[str]:
        """Letters named by a panel list: "A-C" -> {A, B, C}, "a, c" -> {A, C}.

        Letters whose case differs from the first one are ignored ("2B and a
        heatmap"), everything after another figure's number is ignored ("2A, 3B"),
        and so is a range too wide to be panels ("A-T cell")."""
        letters: Set[str] = set()
        first: Optional[str] = None
        previous: Optional[str] = None
        ranging = False
        for token in re.findall(r'\d+|[A-Za-z]+|[-–—,]', spec):
            if token.isdigit():
                if figure_number is not None and int(token) != figure_number:
                    break
            elif len(token) == 1 and token.isalpha():
                if first is None:
                    first = token
                elif token.isupper() != first.isupper():
                    continue
                letter = token.upper()
                if ranging and previous and previous < letter:
                    if ord(letter) - ord(previous) >= cls._MAX_PANELS:
                        continue
                    letters.update(chr(code) for code in range(ord(previous), ord(letter) + 1))
                letters.add(letter)
                previous, ranging = letter, False
            elif token in '-–—' or token.lower() in ('to', 'through'):
                ranging = True
        return letters

    @classmethod
    def _enumerated_panels(cls, caption: str) -> Set[str]:
        """Read corroborated panel markers without filling or truncating gaps.

        A lone bracketed letter is weak evidence; an explicit 'Panel C' is not.
        At least two alphabetic markers corroborate an implicit list.
        """
        found: Set[str] = set()
        explicit: Set[str] = set()
        for regex in (cls._BRACKETED_PANELS_RE, cls._PANEL_WORD_RE):
            for match in regex.finditer(caption):
                listed = cls._expand_panel_list(match.group(1))
                found |= listed
                if regex is cls._PANEL_WORD_RE:
                    explicit |= listed
        for match in cls._BRACKETED_RANGE_RE.finditer(caption):
            found |= cls._expand_panel_list(f"{match.group(1)}-{match.group(2)}")
        for regex in (cls._CLOSING_PAREN_PANEL_RE, cls._CAPITAL_DOT_PANEL_RE, cls._LETTER_COMMA_PANEL_RE):
            found.update(match.group(1).upper() for match in regex.finditer(caption))

        # "(i) first (ii) second" numbers items in Roman numerals: it is not panels I and V.
        if cls._ROMAN_NUMERAL_RE.search(caption):
            numbered = {numeral[0].upper() for numeral in cls._ROMAN_NUMERAL_RE.findall(caption)}
            for match in cls._BRACKETED_PANELS_RE.finditer(caption):
                spec = match.group(1)
                if spec.lower() in cls._ROMAN_LETTERS and spec.lower() == spec and spec.upper() in numbered:
                    found.discard(spec.upper())

        return explicit | (found if len(found) >= 2 else set())

    @classmethod
    def _captioned_figures(cls, text: str) -> Dict[int, Set[str]]:
        """Figures the poster text captions, with the panel letters each caption lists.

        An empty set means no panels are named: a single-panel figure, or panels
        described in words ("left panel") that cannot be counted."""
        text = (text or '').replace('\r\n', '\n').replace('\r', '\n')
        # A supplementary caption that starts a line is cut out with the rest of its paragraph,
        # which ends the caption above it and keeps its panels out of the poster's; a
        # supplementary mention inside a sentence only loses the reference itself.
        text = cls._SUPPLEMENTARY_CAPTION_RE.sub('\n\n', text)
        text = cls._SUPPLEMENTARY_FIGURE_RE.sub(' ', text)
        figures: Dict[int, Set[str]] = {}
        panel_cache: Dict[str, Set[str]] = {}

        starts = list(cls._CAPTION_START_RE.finditer(text))
        for i, start in enumerate(starts):
            number = int(start.group(1))
            if number <= 0:
                continue
            panels = figures.setdefault(number, set())
            named = start.group('attached') or start.group('bracketed')
            if named:  # "Figure 2B." or "Figure 2 (A-D)": the label itself names panels
                panels |= cls._expand_panel_list(named, number)
            limit = starts[i + 1].start() if i + 1 < len(starts) else len(text)
            caption = text[start.end():min(limit, start.end() + cls._MAX_CAPTION_CHARS)]
            end = cls._CAPTION_END_RE.search(caption)
            # Only a blank line (not a heading) leaves room for panel lines after the title.
            following = caption[end.end():] if end and not caption[end.start():end.end()].strip() else ''
            caption = caption[:end.start()] if end else caption
            listed = panel_cache.get(caption)
            if listed is None:
                listed = cls._enumerated_panels(caption)
                if len(panel_cache) < 256:
                    panel_cache[caption] = listed
            panels |= listed
            if not panels:
                panels |= cls._own_number_panels(caption, number)
            if not panels and following:
                panels |= cls._panel_lines(following)
        return figures

    @classmethod
    def _parse_figure_label(cls, label: Any) -> Optional[Tuple[Optional[int], Set[str]]]:
        """Read a vision figure label as (figure number, panel letters).

        "2" and "Figure 2" are the whole figure (no letters); "2A", "2.A",
        "Fig. 2 (A)", "2A-2D" and "Figure 2, panel A" name panels; a bare panel
        ("B", "Panel B") has no figure number. Labels that are not a numbered
        poster figure ("Table 1", "Methods schematic (unnumbered)",
        "Supplementary Figure 1") give None."""
        text = str(label if label is not None else '').strip()
        if (not text or cls._NON_FIGURE_LABEL_RE.search(text)
                or re.search(r'\bunnumbered\b', text, re.IGNORECASE)):
            return None
        match = cls._LABEL_NUMBER_RE.match(text)
        if match:
            number = int(match.group(1))
            if number <= 0:
                return None
            canonical = parse_analysis_label(text)
            unsafe_range = re.search(r'\s[-–—]\s+[A-Za-z]\s+[A-Za-z]|[-–—][A-Za-z][-–—][A-Za-z]', text)
            if (canonical and canonical[0] == number and canonical[1]
                    and len(canonical[1]) <= cls._MAX_PANELS and not unsafe_range):
                return canonical
            panel = (cls._LABEL_ATTACHED_PANEL_RE.match(text, match.end())
                     or cls._LABEL_SEPARATED_PANEL_RE.match(text, match.end()))
            if panel and cls._MORE_PANELS_RE.match(text, panel.end()):
                combined = parse_analysis_label(re.sub(r'\bthrough\b', 'to', text, flags=re.IGNORECASE))
                if (combined and combined[0] == number and not unsafe_range
                        and len(combined[1]) <= cls._MAX_PANELS):
                    return combined
                return number, cls._expand_panel_list(panel.group(1), number)
            return number, (cls._expand_panel_list(panel.group(1), number) if panel else set())
        match = cls._LABEL_FIGURE_RE.search(text)
        if match:  # "Panel B of Figure 2"
            number = int(match.group(1))
            panel = cls._PANEL_WORD_RE.search(text)
            return number, (cls._expand_panel_list(panel.group(1), number) if panel else set())
        match = cls._LABEL_BARE_PANEL_RE.match(text)
        if match:
            return None, cls._expand_panel_list(match.group(1))
        # Any other label that carries a number ("Graph 4", "Panel 2C") describes that figure.
        match = cls._ANY_NUMBER_RE.search(text) or re.search(r'(?<![A-Za-z0-9])(\d{1,2})[A-Za-z](?![A-Za-z0-9])', text)
        if match:
            tail = re.match(r'[A-Za-z]', text[match.end(1):])
            return int(match.group(1)), ({tail.group(0).upper()} if tail else set())
        canonical = parse_analysis_label(text)
        return canonical if canonical and canonical[0] is None else None

    @staticmethod
    def _alphabetic_panel_children(children: List[Dict]) -> bool:
        """Disambiguate a lowercase i/v/x within an alphabetic sibling list."""
        for child in children:
            raw = next((child[key] for key in ('panel_label', 'panel', 'label', 'subfigure_label',
                                               'subfigure', 'figure_number', 'number')
                        if child.get(key) is not None), '')
            token = str(raw).strip().strip('()[]')
            if (len(token) == 1 and token.isascii() and token.isalpha()
                    and (token.isupper() or token not in {'i', 'v', 'x'})):
                return True
        return False

    @classmethod
    def _child_figure_label(cls, child: Dict, parent: Optional[int], *, alphabetic=False):
        """Use identical child ownership rules in counting and Markdown."""
        panel_key = next((key for key in ('panel_label', 'panel', 'label', 'subfigure_label', 'subfigure')
                          if child.get(key) is not None), None)
        raw = (child[panel_key] if panel_key else child.get('figure_number') or child.get('number') or '?')
        parsed = cls._parse_figure_label(raw)
        if parent is not None and (panel_key or child.get('figure_number') is None
                                   or (parsed and parsed[0] is None)):
            token = str(raw).strip().strip('()[]')
            if alphabetic and len(token) == 1 and token.isascii() and token.isalpha():
                raw = token.upper()
            try:
                return unit_label(parent, raw)
            except ValueError:
                if parsed and parsed[0] is None:
                    panels = {p.upper() if alphabetic and len(p) == 1 else p for p in parsed[1]}
                    return '/'.join(unit_label(parent, p) for p in sorted(panels))
        return raw

    @classmethod
    def _exclude_from_numbered_comparison(cls, fig: Dict) -> bool:
        """Standalone tables/unnumbered graphics have no numbered-figure caption.

        A table explicitly labelled as a figure panel (2B) is still that panel.
        Exclusion from this comparison does not remove an analysis from Markdown.
        """
        label = str(fig.get('figure_number') or fig.get('number') or '').strip()
        bare_label = re.sub(r'^fig(?:ure)?\.?\s+', '', label, flags=re.IGNORECASE)
        kind = str(fig.get('figure_type') or fig.get('type') or '').strip()
        if (fig.get('unnumbered') is True
                or cls._NON_FIGURE_LABEL_RE.search(bare_label)
                or re.search(r'\b(?:unnumbered|logos?)\b', f'{label} {kind}', re.IGNORECASE)):
            return True
        if re.match(r'^(?:tables?\b|supplement(?:ary|al)?\b|suppl\.?\b|extended\s+data\b)',
                    kind, re.IGNORECASE):
            parsed = cls._parse_figure_label(label)
            return not (re.match(r'^tables?\b', kind, re.IGNORECASE) and parsed and parsed[1])
        return False

    @classmethod
    def _figure_analysis_entries(cls, figures: List[Dict]) -> List[Dict]:
        """Flatten structured panels while retaining their numbered parent.

        A container and its children are not additional figure/panel units. Flat
        responses remain unchanged, and unnumbered graphics stay standalone.
        """
        flattened: List[Dict] = []

        def visit(fig, parent=None, depth=0, alphabetic=False):
            if not isinstance(fig, dict):
                return
            candidate = dict(fig)
            raw = candidate.get('figure_number') or candidate.get('number') or ''
            if parent is not None:
                raw = cls._child_figure_label(candidate, parent, alphabetic=alphabetic)
                candidate['figure_number'] = raw
            parsed = cls._parse_figure_label(raw)
            children = []
            if depth < 20 and parsed and parsed[0] is not None and not cls._exclude_from_numbered_comparison(candidate):
                for key in ('panels', 'subfigures'):
                    nested = candidate.get(key)
                    if isinstance(nested, dict):
                        children.extend({'panel_label': label, **child} if isinstance(child, dict)
                                        else {'panel_label': label, 'description': child}
                                        for label, child in nested.items() if isinstance(child, (dict, str)))
                    elif isinstance(nested, (list, tuple)):
                        children.extend(child for child in nested if isinstance(child, dict))
            if children:
                alphabetic_children = cls._alphabetic_panel_children(children)
                for child in children:
                    visit(child, parsed[0], depth + 1, alphabetic_children)
            else:
                groups = parse_analysis_labels(raw)
                numbers = {n for n, _ in groups if n is not None}
                if len(numbers) > 1 and not cls._exclude_from_numbered_comparison(candidate):
                    for number, panels in groups:
                        if number is not None:
                            for panel in sorted(panels) or [None]:
                                flattened.append({**candidate, 'figure_number': unit_label(number, panel)})
                else:
                    flattened.append(candidate)

        for fig in figures:
            visit(fig)
        return flattened

    @classmethod
    def _figure_analysis_counts(cls, figures: List[Dict]) -> Dict[str, int]:
        """Count unique numbered figures/panels, not parent-plus-panel entries."""
        numbered: Dict[int, Set[str]] = {}
        other = set()
        for fig in cls._figure_analysis_entries(figures):
            label = fig.get('figure_number') or fig.get('number') or ''
            parsed = (None if cls._exclude_from_numbered_comparison(fig)
                      else cls._parse_figure_label(label))
            if parsed and parsed[0] is not None:
                numbered.setdefault(parsed[0], set()).update(parsed[1])
            else:
                # Distinct unnumbered graphics can share the same label. Do not
                # collapse them just because both are called 'Unnumbered'.
                other.add((str(label), str(fig.get('title', '')), str(fig.get('description', ''))))
        for number, panels in numbered.items():
            if any(len(p) == 1 and p.isupper() for p in panels):
                numbered[number] = {p.upper() if len(p) == 1 else p for p in panels}
        panel_count = sum(len(panels) for panels in numbered.values())
        numbered_units = sum(max(1, len(panels)) for panels in numbered.values())
        return {'numbered_figure_count': len(numbered), 'labelled_panel_count': panel_count,
                'numbered_unit_count': numbered_units, 'other_graphic_entry_count': len(other),
                'analysis_unit_count': numbered_units + len(other)}

    @classmethod
    def _figure_coverage(cls, text: str, figures: List[Dict]) -> Optional[Tuple[int, List[str], List[str]]]:
        """Compare the figures and sub-figures the text captions with those the analysis described.

        Returns (captioned, undescribed, unmatched), or None when there is
        nothing to compare (no figure in the text, or no analysed figure):
          captioned    figures plus sub-figures the text names, e.g. 12 for four
                       figures captioned with 2, 4, 3 and 3 panels;
          undescribed  captioned figures or panels with no description ("2C");
          unmatched    numbered figures/panels the text never mentions.

        A whole-figure description ("2") covers all of that figure's panels and a
        panel description ("2C") covers one. A panel the caption does not list
        (the poster draws panels its caption never names) is not unmatched, so
        presenting sub-figures differently on each side cannot be penalised.
        When no analysed label names a figure at all, the sides can only be
        compared by count, and only at the level of whole figures, since one
        entry may cover all the panels of a figure."""
        captioned = cls._captioned_figures(text)
        if not captioned or not figures:
            return None
        expected = sum(max(1, len(listed)) for listed in captioned.values())
        entries = [fig for fig in cls._figure_analysis_entries(figures)
                   if not cls._exclude_from_numbered_comparison(fig)]
        if not entries:
            return None

        whole: Set[int] = set()
        panels: Dict[int, Set[str]] = {}
        loose: Set[str] = set()
        unmatched: List[str] = []
        for fig in entries:
            label = fig.get('figure_number') or fig.get('number')
            parsed = cls._parse_figure_label(label)
            if parsed is None:
                continue  # An unreadable/non-numbered label does not prove an extra numbered figure.
            elif parsed[0] is None:
                loose |= parsed[1]
            elif parsed[1]:
                panels.setdefault(parsed[0], set()).update(parsed[1])
            else:
                whole.add(parsed[0])

        if not (whole or panels or loose):
            unlabelled = {(str(fig.get('figure_number') or fig.get('number') or ''),
                          str(fig.get('title', '')), str(fig.get('description', ''))) for fig in entries}
            missing = max(0, len(captioned) - len(unlabelled))
            return len(captioned), ['(unlabelled)'] * missing, []

        for letter in sorted(loose):  # a bare "B": the first captioned figure with a panel B still undescribed
            owner = next((number for number in sorted(captioned)
                          if letter in captioned[number] and number not in whole
                          and letter not in panels.get(number, set())), None)
            if owner is None:
                unmatched.append(letter)
            else:
                panels.setdefault(owner, set()).add(letter)

        undescribed: List[str] = []
        for number in sorted(captioned):
            if number in whole:
                continue
            listed, seen = captioned[number], panels.get(number, set())
            seen = {letter.upper() if letter.upper() in listed else letter for letter in seen}
            if listed:
                undescribed.extend(unit_label(number, letter) for letter in sorted(listed - seen))
            elif not seen:
                undescribed.append(str(number))

        # A label for a figure the text never captions has no caption to match, but if the
        # text names that figure anywhere the caption was probably just not recognised
        # (it starts mid-line, or in a layout the reader does not know): never a mismatch.
        mentioned = {int(m.group(1)) for m in
                     re.finditer(cls._FIGURE_NUMBER, cls._SUPPLEMENTARY_FIGURE_RE.sub(' ', text or ''), re.IGNORECASE)}
        for number in sorted(whole | set(panels)):
            if number not in captioned and number not in mentioned:
                names = sorted(panels.get(number, set())) or [None]
                unmatched.extend(unit_label(number, name) for name in names)
        return expected, undescribed, sorted(set(unmatched))

    def calculate_quality_score(self, text: str, figures: List[Dict], sections: Dict,
                               extraction_method: str) -> Dict[str, Any]:
        """Calculate quality scores for the extracted content with enhanced checks

        Returns:
            Dictionary with quality metrics and overall score
        """
        scores = {}
        analysis_entries = self._figure_analysis_entries(figures)
        counts = self._figure_analysis_counts(figures)
        captioned = self._captioned_figures(text)
        coverage = self._figure_coverage(text, figures)
        scores['figure_counts'] = {**counts, 'raw_analysis_entry_count': len(figures),
                                  'captioned_numbered_figure_count': len(captioned),
                                  'captioned_labelled_panel_count': sum(len(p) for p in captioned.values())}
        scores['figure_coverage'] = {
            'status': 'assessed' if coverage is not None else 'unassessed',
            'expected_count': coverage[0] if coverage is not None else None,
            'covered_count': coverage[0] - len(coverage[1]) if coverage is not None else None,
            'missing_units': coverage[1] if coverage is not None else [],
            'unmatched_entries': coverage[2] if coverage is not None else [],
        }

        # Text extraction quality (0-10)
        text_score = 0
        if text and len(text) > 100:
            text_score = min(10, len(text) / 1000)  # Length-based

            # Check for fragmentation
            words = text.split()
            if words:
                tiny_words_ratio = sum(1 for w in words if len(w) <= 2) / len(words)
                if tiny_words_ratio < 0.3:
                    text_score += 2
                avg_word_len = sum(len(w) for w in words) / len(words)
                if avg_word_len > 4:
                    text_score += 2

            # Bonus for Vision OCR
            if 'vision' in extraction_method:
                text_score += 1

        scores['text_extraction'] = min(10, text_score)

        # Figure analysis quality (0-10)
        figure_score = 0
        if figures:
            figure_score = min(7, counts['analysis_unit_count'] * 1.5)
            bonus_entries = [fig for fig in [*figures, *analysis_entries] if isinstance(fig, dict)]

            # Check for detailed descriptions
            has_detailed = any('detailed_analysis' in fig for fig in bonus_entries)
            if has_detailed:
                figure_score += 2

            # Check for key findings
            has_findings = any(fig.get('key_findings') for fig in bonus_entries)
            if has_findings:
                figure_score += 1

        scores['figure_analysis'] = min(10, figure_score)

        # Structure quality (0-10). A poster is not organised like a paper, so this no longer looks for
        # Methods/Results/Conclusions. It measures what the output promises: the text is organised under
        # headings, and each described figure can be put where it sits (by its caption or its section)
        # instead of being listed at the end. The key keeps its old name so logs and callers do not change.
        headed = len(re.findall(r'^[ \t]*#{1,6}[ \t]+\S', text or '', re.MULTILINE))
        structure_score = 4.0 if headed >= 3 else (2.0 if headed >= 1 else 0.0)
        figure_entries = [fig for fig in figures if isinstance(fig, dict)]
        if figure_entries:
            placed, _ = self._place_figures(text or '', figure_entries)
            structure_score += 6.0 * len(placed) / len(figure_entries)
        else:
            structure_score += 6.0  # nothing to place
        scores['structure_parsing'] = min(10, round(structure_score, 2))

        # NEW: Template contamination check
        template_penalty = 0
        contamination_patterns = [
            'Genigraphics®',
            'Change Color Theme',
            'DO NOT POST',
            'PLEASE DO NOT DISTRIBUTE',
            'www.genigraphics.com',
            'dating back to',
            'anyone in the industry',
            'return to that after trying',
            'PowerPoint® software'
        ]
        contamination_count = sum(1 for pattern in contamination_patterns if pattern.lower() in text.lower())

        if contamination_count > 0:
            template_penalty = min(2.0, contamination_count * 0.5)  # -0.5 per artifact, max -2.0
            logger.warning(f"⚠ Template contamination detected: {contamination_count} artifacts (-{template_penalty} points)")

        scores['template_contamination'] = contamination_count

        # NEW: Caption coherence check
        caption_score = 10.0
        caption_issues = 0
        if figures:
            for fig in figures:
                # Check caption field
                caption = fig.get('caption', fig.get('caption_from_text', ''))
                if caption and len(caption) > 100:  # Long captions should make sense
                    # Check for template contamination in caption
                    if any(pattern.lower() in caption.lower() for pattern in contamination_patterns):
                        caption_score -= 2.0
                        caption_issues += 1
                        logger.warning(f"⚠ Figure {fig.get('figure_number', '?')} caption contains template artifacts")

        caption_score = max(0, caption_score)
        scores['caption_quality'] = caption_score

        # Compare identities at the same figure/panel level, never raw analysis
        # entry count against the number of whole-figure captions. Standalone
        # tables/unnumbered graphics are outside this numbered comparison.
        consistency_penalty = 0
        if coverage is not None:
            captioned_count, undescribed, unmatched = coverage
            logger.info(f"  Figure/panel comparison: {len(captioned)} numbered figures, "
                        f"{captioned_count} captioned figure/panel units; "
                        f"{counts['numbered_unit_count']} numbered units analysed; "
                        f"{counts['other_graphic_entry_count']} other graphic entries")
            mismatches = len(undescribed) + len(unmatched)
            # Allow some tolerance (±1 figure)
            if mismatches > 1:
                consistency_penalty = mismatches * self.CONSISTENCY_PENALTY_PER_MISMATCH
                # Cap penalty to prevent excessive point loss
                consistency_penalty = min(self.MAX_CONSISTENCY_PENALTY, consistency_penalty)
                logger.warning(f"⚠ Figure-caption mismatch: {captioned_count} captioned figures/panels, "
                               f"no description for [{', '.join(undescribed)}], "
                               f"no caption for [{', '.join(unmatched)}] (-{consistency_penalty} points)")

        scores['figure_caption_consistency'] = consistency_penalty

        # Calculate overall score with penalties
        base_weights = {'text_extraction': 0.25, 'figure_analysis': 0.35, 'structure_parsing': 0.25, 'caption_quality': 0.15}
        base_overall = sum(scores.get(k, 0) * base_weights.get(k, 0) for k in base_weights if k in scores)

        # Apply penalties
        overall = base_overall - template_penalty - consistency_penalty
        overall = max(0, min(10, overall))  # Clamp to 0-10
        scores['overall'] = round(overall, 1)

        # Store penalties for transparency
        scores['template_penalty'] = template_penalty
        scores['consistency_penalty'] = consistency_penalty

        if overall >= 8:
            scores['assessment'] = 'Excellent'
        elif overall >= self.QUALITY_GOOD_THRESHOLD:
            scores['assessment'] = 'Good'
        elif overall >= 4:
            scores['assessment'] = 'Fair'
        else:
            scores['assessment'] = 'Poor - Consider manual review'

        # Log quality details with enhanced debugging
        logger.info(f"  Quality breakdown:")
        logger.info(f"    Text: {scores['text_extraction']:.1f}/10 (weight 0.25) = {scores['text_extraction'] * 0.25:.2f}")
        logger.info(f"    Figures: {scores['figure_analysis']:.1f}/10 (weight 0.35) = {scores['figure_analysis'] * 0.35:.2f}")
        logger.info(f"    Structure: {scores['structure_parsing']:.1f}/10 (weight 0.25) = {scores['structure_parsing'] * 0.25:.2f}")
        logger.info(f"    Captions: {scores['caption_quality']:.1f}/10 (weight 0.15) = {scores['caption_quality'] * 0.15:.2f}")
        logger.info(f"    Base total: {base_overall:.2f}/10")
        if template_penalty > 0:
            logger.info(f"    Template penalty: -{template_penalty:.2f}")
        if consistency_penalty > 0:
            logger.info(f"    Consistency penalty: -{consistency_penalty:.2f}")
        logger.info(f"    FINAL SCORE: {overall:.1f}/10 (threshold: {self.QUALITY_GOOD_THRESHOLD})")

        return scores

    def validate_output_quality(self, text: str, figures: List[Dict], sections: Dict) -> List[str]:
        """Validate output quality and return list of issues

        Returns:
            List of quality issue strings (empty if no issues)
        """
        issues = []

        # Check text length
        if not text or len(text) < 500:
            issues.append("Very short text extraction (< 500 chars)")

        # Check fragmentation
        if text:
            words = text.split()
            if words:
                tiny_ratio = sum(1 for w in words if len(w) <= 2) / len(words)
                if tiny_ratio > 0.4:
                    issues.append("High text fragmentation detected")

        # Check figures
        if not figures:
            issues.append("No figures analyzed")
        elif len(figures) < 2:
            issues.append("Very few figures identified (expected more for typical poster)")

        # Check for figure descriptions
        if figures:
            missing_desc = [f for f in figures if not f.get('description') or len(f['description']) < 20]
            if missing_desc:
                issues.append(f"{len(missing_desc)} figures have inadequate descriptions")

        return issues

    def generate_markdown(self, poster_num: str, metadata_row: Optional[Dict],
                         text: str, figures: List[Dict], extraction_method: str,
                         pdf_path: Path = None, structure: Dict = None,
                         executive_summary: str = None, quality_scores: Dict = None) -> str:
        """Generate the poster markdown: a metadata header, then the poster's own text once, in reading
        order, with each figure's vision description added where that figure sits on the poster.

        There is no Abstract/Methods/Results/Conclusions template: posters do not follow the layout of
        a paper, and cutting their text into those slots duplicated it.

        Args:
            poster_num: Poster number
            metadata_row: Row from Excel metadata
            text: Extracted text, already in reading order
            figures: List of figure dictionaries with Vision AI analysis
            extraction_method: Method used for text extraction
            pdf_path: Unused, kept for compatibility
            structure: Optional poster structure from Vision AI (title, authors, affiliation)
            executive_summary: Unused, kept for compatibility
            quality_scores: Optional quality scores

        Returns:
            Formatted markdown string
        """
        figure_captions = self.extract_figure_captions(text)

        md = []

        # Fallback title (used when neither the metadata nor the vision structure gives one): the first
        # "# Title" heading of the text, which may come after a conference line, else its first line.
        text_lines = (text or '').splitlines()
        heading = next((ln for ln in text_lines if re.match(r'^\s*#\s+\S', ln)), None)
        first_line = heading if heading is not None else next((ln for ln in text_lines if ln.strip()), '')
        title = re.sub(r'^\s*#{1,6}\s*', '', first_line).strip()
        # YAML-style metadata header
        if metadata_row:
            title_col = self.column_map['title']
            meta_title = metadata_row.get(title_col) or metadata_row.get('title')
            if meta_title and str(meta_title) != 'nan':
                title = re.sub(r'<[^>]+>', '', str(meta_title)).strip()
        if structure and structure.get('title'):
            title = structure['title']

        # The numbers the poster itself prints. The file name is only an identifier for the output file; it is not
        # presented as the poster's number. A metadata sheet, when given, is the programme's own record and wins.
        printed = self.printed_numbers(text)
        poster_number = printed['poster']
        abstract_number = printed['abstract']
        if metadata_row:
            for col in ([self.column_map['poster_number']] if isinstance(self.column_map['poster_number'], str)
                        else self.column_map['poster_number']):
                if col in metadata_row and metadata_row[col] and str(metadata_row[col]) != 'nan':
                    poster_number = str(metadata_row[col]).strip()
                    break

        md.append("---\n")
        md.append(f"poster_number: {poster_number or self.NOT_STATED}\n")
        md.append(f"abstract_number: {abstract_number or self.NOT_STATED}\n")
        md.append(f"source_file_id: {poster_num}\n")
        if metadata_row:
            interested_col = self.column_map['interested']
            if interested_col != self.DEFAULT_COLUMN_MAP['interested']:
                cols_to_try = [interested_col] if isinstance(interested_col, str) else interested_col
            else:
                cols_to_try = ['Interested Colleagues', 'interested_people', 'Interested People', 'interested', 'contacts']
            for col in cols_to_try:
                if col in metadata_row and metadata_row[col] and str(metadata_row[col]) != 'nan':
                    md.append(f"interested_colleagues: {metadata_row[col]}\n")
                    break

            cov_col = self.column_map['covered_by']
            if cov_col in metadata_row and metadata_row[cov_col] and str(metadata_row[cov_col]) != 'nan':
                md.append(f"covered_by: {metadata_row[cov_col]}\n")

            session_fields = [
                ('session_number', 'session_number'),
                ('session_title', 'session_title'),
                ('session_type', 'session_type'),
                ('day', 'day'),
                ('session_start', 'session_start'),
                ('session_end', 'session_end'),
                ('location', 'location'),
            ]
            for yaml_key, role in session_fields:
                col = self.column_map[role]
                if col in metadata_row and metadata_row[col] and str(metadata_row[col]) != 'nan':
                    md.append(f"{yaml_key}: {metadata_row[col]}\n")

        # "native_low_quality" is an internal flag (the PDF's own text layer was fragmented, so OCR was tried). When the
        # vision step then rewrote the text from the image, that flag says nothing about the text in this file, so the
        # file shows the method without it and the footer says what was weak.
        shown_method = re.sub(r'native_low_quality', 'native', str(extraction_method))
        weak_native = 'native_low_quality' in str(extraction_method)
        md.append(f"extraction_method: {shown_method}\n")
        md.append(f"vision_model: {self.VISION_MODEL}\n")
        md.append(f"processing_date: {datetime.now().strftime('%Y-%m-%d')}\n")

        if quality_scores:
            md.append(f"quality_overall: {quality_scores['overall']}/10\n")
            md.append(f"quality_assessment: {quality_scores['assessment']}\n")
            if quality_scores.get('kept_below_threshold'):
                md.append("below_quality_threshold: true  # the pipeline scored this poster below its threshold and kept it on request\n")

        md.append("---\n\n")

        # Title and header
        md.append(f"# {title}\n\n")

        authors = None
        affiliation = None
        if metadata_row:
            auth_col = self.column_map['authors']
            inst_col = self.column_map['institution']
            if auth_col in metadata_row and metadata_row[auth_col] and str(metadata_row[auth_col]) != 'nan':
                authors = metadata_row[auth_col]
            if inst_col in metadata_row and metadata_row[inst_col] and str(metadata_row[inst_col]) != 'nan':
                affiliation = metadata_row[inst_col]
        if not authors and structure and structure.get('authors'):
            authors = structure['authors']
        if not affiliation and structure and structure.get('affiliation'):
            affiliation = structure['affiliation']

        # Header: title (above), authors, poster number, abstract number. What the poster does not state is
        # said so, not left out and not guessed.
        # "Not stated on the poster" is only said when the poster was actually read: if the structure step returned
        # nothing, the authors may well be in the text below, so that is what the header says instead.
        no_authors = ('not read separately; see the poster text below' if not structure
                      else self.NOT_STATED)
        md.append(f"**Authors**: {authors or no_authors}\n\n")
        md.append(f"**Poster number**: {poster_number or self.NOT_STATED}\n\n")
        md.append(f"**Abstract number**: {abstract_number or self.NOT_STATED}"
                  + (f" (the poster prints #{printed['unlabelled']} without saying which kind of number it is)"
                     if printed['unlabelled'] and not abstract_number and not poster_number else '')
                  + "\n\n")
        if affiliation:
            md.append(f"**Affiliation**: {affiliation}\n\n")

        md.append("---\n\n")

        # The poster's own text once, in reading order, with the figure descriptions where the figures sit.
        # The title is written above, so the one line of the text that only repeats it is not written twice.
        # That line is the first "# Title" heading (the poster may open with a conference line before it).
        body_text = (text or '').replace('\r\n', '\n').replace('\r', '\n')
        # The line is found by its words alone (emphasis marks, tags and punctuation ignored: "*word*" and "word" are the same
        # word), whether the model wrote it as a heading or as a plain line, among the first lines of the text. A short title
        # (under four words) is not matched, since an ordinary line could be the same few words.
        def _title_words(value: str) -> str:
            return re.sub(r'\W+', ' ', re.sub(r'<[^>]+>', '', re.sub(r'[*_`]', '', str(value)))).strip().lower()

        wanted = _title_words(title)
        lines = body_text.split('\n')
        if len(wanted.split()) >= 4:
            seen = 0
            for i, ln in enumerate(lines):
                if not ln.strip():
                    continue
                seen += 1
                if seen > self.TITLE_SEARCH_LINES:
                    break
                if _title_words(re.sub(r'^\s*#{1,6}\s*', '', ln)) == wanted:
                    del lines[i]
                    break
        # The authors and the affiliation are written above too, so the line of the text that gives them is
        # not written twice. Lines are compared by their words only (markdown marks, superscripts and
        # footnote symbols removed), and a line matches only when it carries most of the header's words.
        # The authors field can carry the reader's own remark in parentheses ("(presenting author, underlined; contact: ...)");
        # those words are not on the poster's name line, so they are left out of the comparison.
        def _words(value: str, drop_remarks: bool = False) -> List[str]:
            value = re.sub(r'\([^()]*\)', ' ', str(value)) if drop_remarks else str(value)
            return re.findall(r'[a-z]{2,}', re.sub(r'[\d¹²³⁴⁵⁶⁷⁸⁹⁰*†‡§]', ' ', value.lower()))

        for header_value, is_authors in ((authors, True), (affiliation, False)):
            header_words = _words(header_value, drop_remarks=is_authors) if header_value else []
            if len(header_words) < 3:
                continue
            for i, ln in enumerate(lines):
                if ln.lstrip().startswith('#') or not ln.strip():
                    continue
                line_words = _words(ln)
                if len(line_words) < 3:
                    continue
                shared = sum(1 for w in header_words if w in set(line_words))
                if shared >= 0.8 * len(header_words) and len(line_words) <= 1.5 * len(header_words) + 4:
                    del lines[i]
                    break
        # Removing a line can leave a run of blank lines behind. Three or more blank lines render exactly like one
        # in markdown, so they are collapsed; one or two blank lines are the poster's own and are left alone.
        body_text = re.sub(r'\n{4,}', '\n\n', '\n'.join(lines)).lstrip('\n')
        md.append(self._body_with_figures(body_text, figures, figure_captions))

        # Footer: how this file was made, kept short and after the content
        md.append("\n---\n\n")
        md.append("*Text read from the poster and put in reading order by the vision model; the quoted "
                  "\"Vision description\" blocks are the model's reading of each graphic, not the poster's wording.*\n\n")
        footer = [f"extraction: {shown_method}", f"model: {self.VISION_MODEL}"]
        if weak_native:
            footer.append("the PDF's own text layer was fragmented, so the text was read from the image")
        if figures:
            counts = self._figure_analysis_counts(figures)
            footer.append(f"figures described: {counts['numbered_unit_count']} numbered"
                          + (f" + {counts['other_graphic_entry_count']} other" if counts['other_graphic_entry_count'] else ''))
        if quality_scores:
            footer.append(f"quality: {quality_scores['overall']}/10 ({quality_scores['assessment']})")
            coverage = quality_scores.get('figure_coverage', {})
            if coverage.get('missing_units'):
                footer.append('not described: ' + ', '.join(coverage['missing_units']))
        footer.append(f"processed: {datetime.now().strftime('%Y-%m-%d')}")
        md.append(f"*{' | '.join(footer)}*\n")

        return ''.join(md)

    # ── Numbers printed on the poster ────────────────────────────────────────────────────────────
    # A poster prints its poster number and its abstract number in its header area, labelled ("Poster No. 1111",
    # "Abstract #2222", "Abstract Presentation Number # 333") or, for many, as a bare "#4444". Only the labelled
    # forms are filed under a name: a bare "#4444" is reported as printed without a label, because nothing in the
    # document says which number it is. An id that is a gene name ("Abstract GENE1"), a year ("Poster 2000"), a
    # board position ("Poster board #14") or a heading ("# CODE123 Title") is not a number.
    _PRINTED_ID = r'([A-Z]{0,4}[ \-]?\d{1,5}[A-Z]?)'
    _PRINTED_MARK = r'\s*(?:#\s*)?[:.]?\s*(?:#\s*)?'
    _POSTER_NUMBER_RE = re.compile(r'(?i)\bposter\s*(?:presentation\s*)?(?:no\.?|number|nr\.?|#|id)' + _PRINTED_MARK + _PRINTED_ID)
    _POSTER_BARE_RE = re.compile(r'(?<![\w/])[Pp]oster\s+([A-Z]{0,3}\d{2,5})(?![\w.\-])(?!\s*[:\-–]\s*[a-z])')
    _ABSTRACT_NUMBER_RE = re.compile(
        r'(?i)\b(?:abstract(?:\s+presentation)?|presentation)\s*(?:no\.?|number|nr\.?|#|id)' + _PRINTED_MARK + _PRINTED_ID)
    _ABSTRACT_COLON_RE = re.compile(r'(?<![\w])[Aa]bstract\s*:\s*((?:[A-Z]{1,3})?\d{3,5})\b')
    _BOARD_BEFORE_RE = re.compile(r'(?i)board\s*$')
    _UNLABELLED_NUMBER_RE = re.compile(
        r'^[ \t]*#[ \t]?((?:[A-Z]{1,2})?\d{3,5})[ \t]*$'
        r'|(?<![\w&#])(?<!^)#[ \t]?((?:[A-Z]{1,2})?\d{3,5})\b(?!\s*[-–]\s*\d)', re.MULTILINE)
    NOT_STATED = 'not stated on the poster'

    @classmethod
    def printed_numbers(cls, text: str, head_chars: int = 2500) -> Dict[str, Optional[str]]:
        """The poster number and abstract number a poster prints in its header area of the text.

        Returns {'poster', 'abstract', 'unlabelled'}; a value is None when the poster does not state it.
        'unlabelled' is a bare "#1234" and is only given when neither labelled number is found."""
        head = (text or '')[:head_chars]

        def first(rx):
            for match in rx.finditer(head):
                if cls._BOARD_BEFORE_RE.search(head[max(0, match.start() - 8):match.start()]):
                    continue
                value = re.sub(r'\s+', '', next(g for g in match.groups() if g)).strip('-')
                digits = re.sub(r'\D', '', value)
                if not digits:
                    continue
                if re.match(r'[A-Z]', value) and len(digits) < 3:
                    continue
                if rx is cls._POSTER_BARE_RE and value == digits and len(digits) == 4 and 2015 <= int(digits) <= 2035:
                    continue
                return value
            return None

        poster = first(cls._POSTER_NUMBER_RE) or first(cls._POSTER_BARE_RE)
        abstract = first(cls._ABSTRACT_NUMBER_RE) or first(cls._ABSTRACT_COLON_RE)
        unlabelled = None if (poster or abstract) else first(cls._UNLABELLED_NUMBER_RE)
        return {'poster': poster, 'abstract': abstract, 'unlabelled': unlabelled}

    # ── Placing figure descriptions inside the poster text ───────────────────────────────────────
    # The poster's text (already in reading order) is written once and unchanged. A figure's description is
    # added as its own paragraph at the END of that figure's block (its caption plus whatever follows it up
    # to the next heading or caption), so no sentence is ever split. Figures with a printed number go after
    # that figure's caption; the others go after the poster section whose wording they share; whatever
    # matches neither is listed once at the end, under its own heading. Nothing is dropped.
    _HEADING_LINE_RE = re.compile(r'^[ \t]*#{1,6}[ \t]+\S')
    _STOPWORDS = frozenset(
        'the of and in to a for with by on is are at as from vs versus between after before this that these those '
        'or an be was were its their into across using under over'.split())
    _PLACEMENT_MIN_SHARE = 0.5      # share of a figure's title words found in a section
    _PLACEMENT_MIN_MARGIN = 0.25    # ... and by how much it beats the next-best section

    @classmethod
    def _line_end(cls, text: str, pos: int) -> int:
        """Smallest offset >= pos that is the start of a line (never inside a line)."""
        if pos <= 0 or pos >= len(text) or text[pos - 1] == '\n':
            return min(max(pos, 0), len(text))
        newline = text.find('\n', pos)
        return len(text) if newline == -1 else newline + 1

    @classmethod
    def _figure_block_ends(cls, text: str) -> Dict[int, int]:
        """Offset at which each captioned figure's block ends, by figure number (first caption wins)."""
        text = text or ''
        starts = list(cls._CAPTION_START_RE.finditer(text))
        ends: Dict[int, int] = {}
        for i, start in enumerate(starts):
            number = int(start.group(1))
            if number in ends or number <= 0:
                continue
            limit = starts[i + 1].start() if i + 1 < len(starts) else len(text)
            end = limit
            pos = text.find('\n', start.end())
            while pos != -1 and pos < limit:
                line_end = text.find('\n', pos + 1)
                line = text[pos + 1:line_end if line_end != -1 else limit]
                if cls._HEADING_LINE_RE.match(line):
                    end = pos + 1
                    break
                pos = line_end
            ends[number] = cls._line_end(text, max(start.end(), min(end, limit)))
        return ends

    @classmethod
    def _content_words(cls, value: Any) -> Set[str]:
        return {w for w in re.findall(r'[a-z0-9][a-z0-9\-]{2,}', str(value or '').lower())
                if w not in cls._STOPWORDS}

    @classmethod
    def _poster_sections(cls, text: str) -> List[Tuple[str, int, int]]:
        """(heading, start, end) of each markdown-headed section of the poster text; end is where the section's block ends."""
        heads = [(m.start(), m.group(0).strip('# \t')) for m in re.finditer(r'^[ \t]*#{1,6}[ \t]+.+$', text or '', re.MULTILINE)]
        return [(title, pos, heads[i + 1][0] if i + 1 < len(heads) else len(text))
                for i, (pos, title) in enumerate(heads)]

    def _place_figures(self, text: str, figures: List[Dict]) -> Tuple[List[Tuple[int, Dict, str]], List[Dict]]:
        """Decide where each figure's description goes.

        Returns (placed, unplaced). `placed` holds (offset, figure, basis) with basis 'caption' or 'section';
        `unplaced` holds the figures that match neither and go at the end."""
        ends = self._figure_block_ends(text)
        sections = self._poster_sections(text)
        placed: List[Tuple[int, Dict, str]] = []
        unplaced: List[Dict] = []
        for fig in figures:
            if not isinstance(fig, dict):
                continue
            parsed = self._parse_figure_label(fig.get('figure_number') or fig.get('number'))
            if parsed and parsed[0] is not None and parsed[0] in ends and not self._exclude_from_numbered_comparison(fig):
                placed.append((ends[parsed[0]], fig, 'caption'))
                continue
            query = self._content_words(fig.get('title'))
            if len(query) >= 2 and sections:
                scored = sorted(((len(query & self._content_words(f'{title} {text[a:b]}')) / len(query), b)
                                 for title, a, b in sections), reverse=True)
                second = scored[1][0] if len(scored) > 1 else 0.0
                if scored[0][0] >= self._PLACEMENT_MIN_SHARE and scored[0][0] - second >= self._PLACEMENT_MIN_MARGIN:
                    placed.append((self._line_end(text, scored[0][1]), fig, 'section'))
                    continue
            unplaced.append(fig)
        return placed, unplaced

    def _body_with_figures(self, text: str, figures: List[Dict], figure_captions: Dict[str, str]) -> str:
        """The poster text once and unchanged, with each figure's description inserted where the figure sits."""
        text = (text or '').replace('\r\n', '\n').replace('\r', '\n')
        placed, unplaced = self._place_figures(text, figures)
        by_offset: Dict[int, List[Tuple[Dict, str]]] = {}
        for offset, fig, basis in placed:
            by_offset.setdefault(offset, []).append((fig, basis))
        out: List[str] = []
        last = 0
        for offset in sorted(by_offset):
            out.append(text[last:offset])
            before = ''.join(out)
            lead = '' if before.endswith('\n\n') or not before else ('\n' if before.endswith('\n') else '\n\n')
            out.append(lead)
            for fig, basis in by_offset[offset]:
                out.append(self._format_figure_markdown(fig, figure_captions, placement=basis))
            last = offset
        out.append(text[last:])
        body = ''.join(out).rstrip('\n') + '\n'
        if unplaced:
            body += ("\n## Figures not matched to a place in the poster text\n\n"
                     "These graphics have no printed figure number and their titles do not point to one section, "
                     "so their descriptions are listed together.\n\n")
            for fig in unplaced:
                body += self._format_figure_markdown(fig, figure_captions, placement='unplaced')
        return body

    @staticmethod
    def _figure_label(raw: Any) -> str:
        """Readable label for a figure entry: "2A" -> "Figure 2A"; "Table 1" and "Unnumbered" stay as they are."""
        label = re.sub(r'^figure\s+', '', str(raw if raw is not None else '?').strip(), flags=re.IGNORECASE) or '?'
        if re.match(r'^\d{1,2}(?:[\s.\-(]?[A-Za-z0-9]{1,3}\)?)?$', label):
            return f'Figure {label}'
        return label

    def _format_figure_markdown(self, fig: Dict, figure_captions: Dict[str, str], *, _depth: int = 0,
                                placement: str = 'caption') -> str:
        """Format one figure's vision description as a block quote that sits inside the poster text.

        The poster's own caption is already in the text just above, so it is not repeated. The quote
        marks the block as the vision model's reading of the graphic, not the poster's wording.
        `placement` says how the block was positioned: 'caption', 'section' or 'unplaced'."""
        lines: List[str] = []

        fig_num_raw = fig.get('figure_number') or fig.get('number') or '?'
        label = self._figure_label(fig_num_raw)
        fig_title = str(fig.get('title') or '').strip()
        fig_desc = str(fig.get('description') or '').strip()
        fig_type = fig.get('figure_type') or fig.get('type') or ''
        if fig.get('unnumbered') is True and 'unnumbered' not in str(fig_type).lower():
            fig_type = f"Unnumbered {fig_type}".strip()
        key_findings = fig.get('key_findings') or []
        if isinstance(key_findings, str):
            key_findings = [key_findings]
        stat_notes = str(fig.get('statistical_notes') or '').strip()
        detailed = str(fig.get('detailed_analysis') or '').strip()

        # A graphic with no printed number is headed by its title alone: "Unnumbered: ..." says nothing the note
        # after it does not already say. The model sometimes writes that prefix into the title as well.
        fig_title = re.sub(r'^\W*unnumbered\s*[:\-–]\s*', '', fig_title, flags=re.IGNORECASE)
        if re.match(r'^\W*unnumbered\b', label, re.IGNORECASE) and fig_title:
            head = f"**{fig_title}**"
        else:
            head = f"**{label}" + (f": {fig_title}" if fig_title else '') + '**'
        note = {'section': ' (placed by section: no printed figure number)',
                'unplaced': ' (no printed figure number)'}.get(placement, '')
        lines.append(f"> **[Vision description]** {head}{note}")
        if fig_type:
            lines.append(f"> *{fig_type}*")
        if fig_desc:
            lines.append(">")
            lines.append(f"> {fig_desc}")
        if key_findings:
            lines.append(">")
            lines.append("> Key findings:")
            lines.extend(f"> - {finding}" for finding in key_findings)
        if stat_notes:
            lines.append(">")
            lines.append(f"> Statistics: {stat_notes}")
        if detailed:
            rows = detailed.split('\n')
            # The analysis often opens with its own "Figure 1A Analysis: ..." title (sometimes as a markdown
            # heading), which only repeats the label written in the first line of this block.
            while rows and (not rows[0].strip() or re.match(
                    r'^[#*\s]*figure\s+\S+\s+(?:analysis|detailed analysis)\b', rows[0], re.IGNORECASE)):
                rows = rows[1:]
            if rows:
                lines.append(">")
                # The model writes markdown headings into its analysis ("## 1. Axes and units"). Left as headings
                # they would read as sections of the poster, so they are turned into bold lines.
                rows = [('**' + re.sub(r'^\s*#{1,6}\s*(.+?)\s*#*\s*$', r'\1', row).replace('**', '').strip() + '**')
                        if re.match(r'^\s*#{1,6}\s', row) else row for row in rows]
                lines.extend(f"> {row}" if row.strip() else ">" for row in rows)
        md = ['\n'.join(lines) + '\n\n']

        # Render nested panel analyses with the same parent labels used in scoring.
        parsed = self._parse_figure_label(fig_num_raw)
        parent = parsed[0] if parsed else None
        excluded = (fig.get('unnumbered') is True or
                    re.match(r'^(?:tables?\b|logos?\b|unnumbered\b|supplement(?:ary|al)?\b|suppl\.?\b|extended\s+data\b)',
                             str(fig_num_raw), re.IGNORECASE) or
                    re.match(r'^(?:tables?\b|logos?\b|unnumbered\b|supplement(?:ary|al)?\b|suppl\.?\b|extended\s+data\b)',
                             str(fig_type), re.IGNORECASE))
        if _depth < 20 and not excluded:
            for key in ('panels', 'subfigures'):
                nested = fig.get(key)
                if isinstance(nested, dict):
                    children = [dict(panel_label=label, **child) if 'panel_label' not in child
                                else dict(child) for label, child in nested.items() if isinstance(child, dict)]
                    children.extend({'panel_label': label, 'description': child}
                                    for label, child in nested.items() if isinstance(child, str))
                elif isinstance(nested, (list, tuple)):
                    children = [dict(child) for child in nested if isinstance(child, dict)]
                else:
                    children = []
                alphabetic_children = self._alphabetic_panel_children(children)
                for child in children:
                    child['figure_number'] = self._child_figure_label(child, parent,
                                                                   alphabetic=alphabetic_children)
                    md.append(self._format_figure_markdown(child, figure_captions, _depth=_depth + 1))

        return ''.join(md)

    def _extract_first_author_lastname(self, authors_str: str) -> str:
        """Extract last name of first author from an authors string."""
        if not authors_str or str(authors_str) == 'nan':
            return "Unknown"
        first_author = authors_str.split(',')[0].strip()
        parts = first_author.split()
        if not parts:
            return "Unknown"
        lastname = parts[-1].rstrip('¹²³⁴⁵⁶⁷⁸⁹⁰*†‡§')
        return re.sub(r'[^a-zA-Z]', '', lastname) or "Unknown"

    def _sanitize_filename_part(self, text: str) -> str:
        """Remove special characters and join words with underscores."""
        clean = re.sub(r'[^a-zA-Z0-9\s]', '', text)
        return '_'.join(clean.split())

    def generate_filename(self, poster_num: str, metadata_row: Optional[Dict], structure: Dict = None) -> str:
        """Generate output filename based on naming scheme."""
        if self.naming == 'default':
            return f"poster_{poster_num}.md"

        # Standardized naming: Poster_{Author}_{Conference}_{Year}_{Title}.md
        authors_str = None
        auth_col = self.column_map['authors']
        if metadata_row and metadata_row.get(auth_col) and str(metadata_row.get(auth_col)) != 'nan':
            authors_str = metadata_row[auth_col]
        if not authors_str and structure and structure.get('authors'):
            authors_str = structure['authors']
        author = self._extract_first_author_lastname(authors_str)

        conference = self._sanitize_filename_part(self.conference) if self.conference else "NoConference"

        year = self.year
        if not year and metadata_row:
            for col in [self.column_map['day'], self.column_map['session_start']]:
                val = metadata_row.get(col)
                if val and str(val) != 'nan':
                    year_match = re.search(r'20\d{2}', str(val))
                    if year_match:
                        year = year_match.group(0)
                        break
        if not year:
            year = "NoYear"

        title = None
        if structure and structure.get('title'):
            title = structure['title']
        elif metadata_row:
            title_col = self.column_map['title']
            meta_title = metadata_row.get(title_col) or metadata_row.get('title')
            if meta_title and str(meta_title) != 'nan':
                title = re.sub(r'<[^>]+>', '', str(meta_title)).strip()
        if not title:
            title = poster_num

        title_clean = re.sub(r'[^a-zA-Z0-9\s]', '', title)
        title_words = title_clean.split()[:5]
        title_slug = '_'.join(w for w in title_words) or poster_num

        return f"Poster_{author}_{conference}_{year}_{title_slug}.md"

    def process_single_poster(self, pdf_path: Path, metadata_df=None,
                             force_ocr: bool = False, skip_existing: bool = True,
                             ocr_dpi: int = 200, enable_detailed_analysis: bool = True) -> bool:
        """Process a single poster PDF with enhanced pipeline

        Args:
            pdf_path: Path to PDF file
            metadata_df: DataFrame with metadata
            force_ocr: Force OCR even if native text available
            skip_existing: Skip if already processed
            ocr_dpi: DPI for Tesseract OCR
            enable_detailed_analysis: Enable two-stage figure analysis

        Returns:
            True if successful, False otherwise
        """

        logger.info(f"\n{'='*60}")
        logger.info(f"Processing: {pdf_path.name}")
        logger.info(f"{'='*60}")

        # File size check
        file_size_mb = pdf_path.stat().st_size / (1024 * 1024)
        if file_size_mb > self.MAX_PDF_SIZE_MB:
            logger.error(f"  File too large: {file_size_mb:.1f}MB (max {self.MAX_PDF_SIZE_MB}MB) — skipping")
            return False

        # Extract poster number
        poster_num = self.extract_poster_number(pdf_path)
        if not poster_num:
            logger.warning(f"Could not extract poster number from {pdf_path.name}")
            self.unrecognized_posters.append(pdf_path.name)
            return False

        logger.info(f"File '{pdf_path.name}' -> Poster {poster_num}")

        # Check if already processed (by poster number)
        if skip_existing and self.check_if_processed(poster_num):
            logger.info(f"Poster {poster_num} already processed - skipping")
            return True

        # Get metadata (if available) using O(1) lookup
        metadata_row = None
        if metadata_df is not None:
            if hasattr(self, '_poster_lookup') and self._poster_lookup:
                metadata_row = self._poster_lookup.get(str(poster_num))
                if metadata_row:
                    logger.info(f"✓ Found metadata for poster {poster_num}")
                else:
                    logger.warning(f"⚠ Poster {poster_num} not found in metadata lookup")
            else:
                # Fallback if lookup wasn't built (e.g., no metadata file)
                possible_columns = self.column_map['poster_number']
                if isinstance(possible_columns, str):
                    possible_columns = [possible_columns]
                for col_name in possible_columns:
                    if col_name in metadata_df.columns:
                        matches = metadata_df[metadata_df[col_name].astype(str).str.strip() == str(poster_num)]
                        if not matches.empty:
                            metadata_row = matches.iloc[0].to_dict()
                            logger.info(f"✓ Found metadata for poster {poster_num} in '{col_name}' column")
                            break
                if not metadata_row:
                    logger.warning(f"⚠ Poster {poster_num} not found in Excel metadata")
        else:
            logger.warning("⚠ No metadata DataFrame provided")

        # PERFORMANCE OPTIMIZATION: Convert PDF to image once and encode to base64
        logger.info("\n--- IMAGE CONVERSION & ENCODING (One-time) ---")
        poster_image = self.convert_pdf_to_image(pdf_path, dpi=self.DEFAULT_VISION_DPI)

        if not poster_image:
            logger.error("Failed to convert PDF to image")
            return False

        logger.info(f"✓ Image converted: {self.DEFAULT_VISION_DPI} DPI ({poster_image.size[0]}x{poster_image.size[1]})")

        # Encode once — reused by all Vision AI calls
        encoded_image = self.encode_image_to_base64(poster_image, format="JPEG")
        if encoded_image[0] is None:
            logger.error("Failed to encode image to base64")
            return False
        logger.info(f"✓ Image encoded to base64 ({len(encoded_image[0]) / 1024:.0f} KB)")
        del poster_image  # Free PIL image memory

        # STEPS 1+2 (parallel): Structure extraction (API) + Base text extraction (local)
        logger.info("\n--- STEPS 1+2: Structure + Text Extraction (parallel) ---")

        def _extract_base_text():
            ref_text = None
            meth = "unknown"
            if force_ocr:
                logger.info("Force OCR mode enabled")
                ref_text, meth = self.extract_text_ocr(pdf_path, dpi=ocr_dpi)
            else:
                ref_text, meth = self.extract_text_native(pdf_path)
                if meth == "native_low_quality" or not ref_text or len(ref_text.strip()) < 100:
                    logger.warning("Native extraction insufficient - attempting OCR...")
                    ocr_text, ocr_method = self.extract_text_ocr(pdf_path, dpi=ocr_dpi)
                    if ocr_text and len(ocr_text) > len(ref_text or ""):
                        ref_text, meth = ocr_text, ocr_method
                        logger.info(f"✓ OCR produced better results: {len(ref_text)} chars")
            return ref_text, meth

        with ThreadPoolExecutor(max_workers=2) as executor:
            structure_future = executor.submit(self.extract_poster_structure_vision, pdf_path, encoded_image=encoded_image)
            text_future = executor.submit(_extract_base_text)

            try:
                structure = structure_future.result()
            except Exception as e:
                logger.error(f"Structure extraction failed: {e}")
                structure = {}

            try:
                reference_text, method = text_future.result()
            except Exception as e:
                logger.error(f"Text extraction failed: {e}")
                return False

        if not reference_text or len(reference_text.strip()) == 0:
            logger.error("Failed to extract any base text (native/OCR)")
            return False

        logger.info(f"✓ Base extraction: {len(reference_text)} chars using {method}")

        # PHASE 2: MANDATORY Vision AI RAG enhancement
        # RAG = Retrieval-Augmented Generation: Uses extracted text as retrieval context
        # to guide Vision AI in correcting reading order, OCR errors, and removing artifacts
        logger.info("Phase 2.2: MANDATORY Vision AI RAG enhancement...")
        logger.info(f"  RAG context: {len(reference_text)} chars from {method} extraction")

        enhanced_text, enhanced_method = self.extract_text_vision_with_rag(
            pdf_path,
            reference_text=reference_text,
            original_method=method,
            encoded_image=encoded_image
        )

        if enhanced_text and len(enhanced_text.strip()) > 0:
            text, method = enhanced_text, enhanced_method
            # Detailed characterization already logged in extract_text_vision_with_rag()
        else:
            logger.warning("⚠ Vision AI enhancement failed - using base extraction")
            text, method = reference_text, f"{method}_no_vision"

        # PHASE 3: Template artifact removal
        logger.info("Phase 2.3: Cleaning template artifacts...")
        cleaned_text = self.remove_template_artifacts(text)
        if len(cleaned_text) < len(text):
            text = cleaned_text
            logger.info(f"✓ Text cleaned: {len(text)} chars remain")

        if not text or len(text.strip()) == 0:
            logger.error(f"Failed to extract any text from {pdf_path.name}")
            return False

        logger.info(f"✓ Text extraction complete: {len(text)} chars, final method: {method}")

        # STEP 3: Figure analysis (MANDATORY Vision AI)
        logger.info("\n--- STEP 3: Figure Analysis ---")

        if enable_detailed_analysis:
            figures = self.analyze_figures_two_stage(pdf_path, poster_num, extracted_text=text, encoded_image=encoded_image)
        else:
            figures = self.analyze_figures_with_vision(pdf_path, poster_num, extracted_text=text, encoded_image=encoded_image)

        if not figures:
            logger.warning("⚠ No figures identified by Vision AI")
        else:
            logger.info(f"✓ {len(figures)} figures analyzed (captions included from Stage 1)")

        # STEP 4: Quality assessment (the poster's own text is kept as it is: no section extraction)
        logger.info("\n--- STEP 4: Quality Assessment ---")
        quality_scores = self.calculate_quality_score(text, figures, {}, method)
        logger.info(f"✓ Quality score: {quality_scores['overall']}/10 - {quality_scores['assessment']}")

        issues = self.validate_output_quality(text, figures, {})
        if issues:
            logger.warning("Quality issues detected:")
            for issue in issues:
                logger.warning(f"  - {issue}")

        # Check quality threshold - skip markdown generation if POOR or FAIR, unless the caller asked to keep them
        if quality_scores['assessment'] in ['Poor - Consider manual review', 'Fair'] and self.keep_below_threshold:
            logger.warning(f"⚠ Quality {quality_scores['assessment']} ({quality_scores['overall']}/10) is below the "
                           f"threshold; keeping the poster because keep_below_threshold is on")
            quality_scores = {**quality_scores, 'kept_below_threshold': True}
        elif quality_scores['assessment'] in ['Poor - Consider manual review', 'Fair']:
            logger.warning(f"⚠ Quality {quality_scores['assessment']} - SKIPPING markdown generation")
            logger.warning(f"   Poster {poster_num} requires manual review or better extraction")

            # Log to quality log
            self.log_quality(poster_num, quality_scores, saved=False, filename=pdf_path.name)

            # Track failed poster
            self.failed_posters.append({
                'poster_num': poster_num,
                'quality': quality_scores['overall'],
                'assessment': quality_scores['assessment'],
                'reason': 'Quality too low'
            })

            return False

        # STEP 5: Generate markdown
        logger.info("\n--- STEP 5: Markdown Generation ---")
        markdown = self.generate_markdown(
            poster_num=poster_num,
            metadata_row=metadata_row,
            text=text,
            figures=figures,
            extraction_method=method,
            pdf_path=pdf_path,
            structure=structure,
            quality_scores=quality_scores
        )

        # Save output
        output_filename = self.generate_filename(poster_num, metadata_row, structure=structure)
        output_path = self.output_dir / output_filename

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(markdown)
        self._existing_files.add(output_path.stem)

        logger.info(f"\n✓ Successfully saved to: {output_path}")
        logger.info(f"  - Text: {len(text)} chars ({len(text.split())} words)")
        logger.info(f"  - Figures: {len(figures)}")
        logger.info(f"  - Method: {method}")
        logger.info(f"  - Quality: {quality_scores['overall']}/10")

        # Log to quality log
        self.log_quality(poster_num, quality_scores, saved=True, filename=pdf_path.name)

        return True

    def process_all_posters(self, force_ocr: bool = False, skip_existing: bool = True,
                           ocr_dpi: int = 200, enable_detailed_analysis: bool = True):
        """Process all posters in the SharePoint folder

        Args:
            force_ocr: Force OCR for all files
            skip_existing: Skip already processed files
            ocr_dpi: DPI for Tesseract OCR
            enable_detailed_analysis: Enable two-stage figure analysis
        """

        logger.info("="*70)
        logger.info("ENHANCED POSTER PROCESSING PIPELINE")
        logger.info("="*70)
        logger.info(f"SharePoint folder: {self.sharepoint_folder}")
        logger.info(f"Output directory: {self.output_dir}")
        logger.info(f"Vision AI: MANDATORY ({self.VISION_MODEL})")
        logger.info(f"OCR DPI: {ocr_dpi}")
        logger.info(f"Detailed figure analysis: {'ENABLED' if enable_detailed_analysis else 'DISABLED'}")
        logger.info("="*70)

        # Initialize quality log file with header (only if file doesn't exist or is empty)
        if not self.quality_log_path.exists() or self.quality_log_path.stat().st_size == 0:
            with open(self.quality_log_path, 'w', encoding='utf-8') as f:
                f.write("TIMESTAMP\tPOSTER_NUM\tQUALITY_SCORE\tASSESSMENT\tSTATUS\tFILENAME\n")
            logger.info(f"Created new quality log: {self.quality_log_path}")
        else:
            logger.info(f"Appending to existing quality log: {self.quality_log_path}")

        # Load metadata (optional - pipeline continues without it)
        metadata_df = self.load_metadata()

        # Get all PDFs
        pdf_files = self.list_pdf_files()

        if not pdf_files:
            logger.error("No PDF files found")
            return

        # Process each poster
        success_count = 0
        fail_count = 0

        for i, pdf_path in enumerate(pdf_files):
            logger.info(f"\n{'='*70}")
            logger.info(f"POSTER {i+1}/{len(pdf_files)}")
            logger.info(f"{'='*70}")

            try:
                success = self.process_single_poster(
                    pdf_path,
                    metadata_df,
                    force_ocr=force_ocr,
                    skip_existing=skip_existing,
                    ocr_dpi=ocr_dpi,
                    enable_detailed_analysis=enable_detailed_analysis
                )
                if success:
                    success_count += 1
                else:
                    fail_count += 1
            except Exception as e:
                logger.error(f"Unexpected error processing {pdf_path.name}: {e}")
                import traceback
                logger.error(traceback.format_exc())
                fail_count += 1

        # Summary
        logger.info(f"\n{'='*70}")
        logger.info("PROCESSING COMPLETE")
        logger.info(f"{'='*70}")
        logger.info(f"Total files: {len(pdf_files)}")
        logger.info(f"Successful: {success_count}")
        logger.info(f"Failed: {fail_count}")
        logger.info(f"Success rate: {success_count/len(pdf_files)*100:.1f}%")
        logger.info(f"Output directory: {self.output_dir}")

        # Report failed posters (low quality)
        if self.failed_posters:
            logger.info(f"\n{'='*70}")
            logger.info(f"⚠ QUALITY ISSUES - {len(self.failed_posters)} POSTER(S) SKIPPED")
            logger.info(f"{'='*70}")
            logger.info("The following posters did not meet quality threshold (FAIR/POOR):")
            logger.info("These require manual review or better extraction:")
            logger.info("")
            for failed in self.failed_posters:
                logger.info(f"  • Poster {failed['poster_num']}: Quality {failed['quality']}/10 ({failed['assessment']})")
            logger.info("")
            logger.info(f"See {self.quality_log_path} for complete quality log")
            logger.info(f"{'='*70}")

        # Report unrecognized posters (filename could not be matched to metadata)
        if self.unrecognized_posters:
            logger.info(f"\n{'='*70}")
            logger.info(f"UNRECOGNIZED POSTERS - {len(self.unrecognized_posters)} FILE(S) NOT MATCHED TO METADATA")
            logger.info(f"{'='*70}")
            logger.info("The following files could not be matched to any poster number:")
            logger.info("")
            for filename in self.unrecognized_posters:
                logger.info(f"  • {filename}")
            logger.info("")
            logger.info(f"{'='*70}")

            # Append to quality log
            with open(self.quality_log_path, 'a', encoding='utf-8') as f:
                for filename in self.unrecognized_posters:
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    f.write(f"{timestamp}\t{filename}\t-\tUNRECOGNIZED\tSkipped\n")

        logger.info(f"{'='*70}")


def main():
    """Main entry point for enhanced poster processing pipeline."""
    import argparse

    parser = argparse.ArgumentParser(
        description='Process scientific posters to structured markdown with AI',
        epilog='Note: Vision AI (Claude) is required for all processing.'
    )
    parser.add_argument('--input', '--sharepoint', dest='sharepoint', type=str, required=True,
                       help='Path to folder containing poster PDFs')
    parser.add_argument('--metadata', type=str, required=False, default=None,
                       help='Path to Excel metadata file (optional, enriches output with session info)')
    parser.add_argument('--output', type=str, default='output',
                       help='Output directory for markdown files (default: output)')
    parser.add_argument('--force-ocr', action='store_true',
                       help='Force OCR even if native text extraction works')
    parser.add_argument('--no-skip', action='store_true',
                       help='Reprocess files that already exist')
    parser.add_argument('--single', type=str,
                       help='Process single PDF file (provide full path)')
    parser.add_argument('--ocr-dpi', type=int, default=200,
                       help='DPI for Tesseract OCR (default: 200, higher=better quality but slower)')
    parser.add_argument('--keep-below-threshold', action='store_true',
                       help='Write posters that score below the quality threshold too (their header says so). '
                            'By default they are logged and not written.')
    parser.add_argument('--no-detailed-analysis', action='store_true',
                       help='Disable two-stage detailed figure analysis (faster but less detail)')
    parser.add_argument('--recursive', action='store_true',
                       help='Recursively search subfolders for PDF files')
    parser.add_argument('--naming', default='default',
                       choices=['default', 'standardized'],
                       help="Output filename scheme: "
                            "'default' = poster_{NUM}; "
                            "'standardized' = Poster_{Author}_{Conference}_{Year}_{Title}")
    parser.add_argument('--conference', type=str, default=None,
                       help='Conference name for standardized naming (e.g., AACR, ASCO)')
    parser.add_argument('--year', type=str, default=None,
                       help='Year for standardized naming (e.g., 2026)')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose/debug logging')

    col_group = parser.add_argument_group('Metadata Column Configuration',
        'Map logical roles to actual Excel column names. Only specify columns that differ from defaults.')
    col_group.add_argument('--sheet', type=str, default=None,
                           help='Excel sheet name (default: Full_Program_Copy)')
    col_group.add_argument('--col-poster-number', type=str, default=None,
                           help='Comma-separated columns for poster number matching '
                                '(default: "Presentation Number,Poster Number,Abstract Number,Session Number")')
    col_group.add_argument('--col-title', type=str, default=None,
                           help='Title column (default: "Presentation Title")')
    col_group.add_argument('--col-authors', type=str, default=None,
                           help='Authors column (default: "authors")')
    col_group.add_argument('--col-institution', type=str, default=None,
                           help='Institution/affiliation column (default: "institution")')
    col_group.add_argument('--col-session-number', type=str, default=None,
                           help='Session number column (default: "Session Number")')
    col_group.add_argument('--col-session-title', type=str, default=None,
                           help='Session title column (default: "Session Title")')
    col_group.add_argument('--col-session-type', type=str, default=None,
                           help='Session type column (default: "Session Type Name")')
    col_group.add_argument('--col-day', type=str, default=None,
                           help='Day/date column (default: "Day")')
    col_group.add_argument('--col-session-start', type=str, default=None,
                           help='Session start time column (default: "Session Start")')
    col_group.add_argument('--col-session-end', type=str, default=None,
                           help='Session end time column (default: "Session End")')
    col_group.add_argument('--col-location', type=str, default=None,
                           help='Location column (default: "Location")')
    col_group.add_argument('--col-covered-by', type=str, default=None,
                           help='Coverage person column (default: "Covered by")')
    col_group.add_argument('--col-interested', type=str, default=None,
                           help='Interested people column (default: "Interested Colleagues")')

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Validate paths
    try:
        validate_path(args.sharepoint, must_exist=True, allow_dir=True, allow_file=False)
        validate_output_path(args.output)
        if args.metadata:
            validate_path(args.metadata, must_exist=True, allow_file=True, allow_dir=False)
        if args.single:
            validate_path(args.single, must_exist=True, allow_file=True, allow_dir=False)
    except (ValueError, FileNotFoundError) as e:
        logger.error(f"Path validation failed: {e}")
        return

    # Build column overrides from CLI args
    column_overrides = {}
    cli_to_role = {
        'col_poster_number': 'poster_number',
        'col_title': 'title',
        'col_authors': 'authors',
        'col_institution': 'institution',
        'col_session_number': 'session_number',
        'col_session_title': 'session_title',
        'col_session_type': 'session_type',
        'col_day': 'day',
        'col_session_start': 'session_start',
        'col_session_end': 'session_end',
        'col_location': 'location',
        'col_covered_by': 'covered_by',
        'col_interested': 'interested',
    }
    for cli_attr, role in cli_to_role.items():
        val = getattr(args, cli_attr, None)
        if val is not None:
            if role == 'poster_number':
                column_overrides[role] = [v.strip() for v in val.split(',')]
            else:
                column_overrides[role] = val

    try:
        # Initialize pipeline
        logger.info("Initializing Enhanced Poster Pipeline...")
        pipeline = PosterPipeline(
            sharepoint_folder=args.sharepoint,
            metadata_excel=args.metadata,
            output_dir=args.output,
            recursive=args.recursive,
            naming=args.naming,
            conference=args.conference,
            year=args.year,
            sheet=args.sheet,
            column_overrides=column_overrides if column_overrides else None,
            keep_below_threshold=args.keep_below_threshold,
        )

        # Process
        if args.single:
            logger.info(f"Single file mode: {args.single}")
            pdf_path = Path(args.single)
            if not pdf_path.exists():
                logger.error(f"File not found: {pdf_path}")
                return

            # Single mode: always overwrite existing files
            pipeline.process_single_poster(
                pdf_path,
                pipeline.load_metadata(),
                force_ocr=args.force_ocr,
                skip_existing=False,  # Always process in single mode
                ocr_dpi=args.ocr_dpi,
                enable_detailed_analysis=not args.no_detailed_analysis
            )
        else:
            logger.info("Batch processing mode")
            # Batch mode: skip existing by default (use --no-skip to reprocess)
            pipeline.process_all_posters(
                force_ocr=args.force_ocr,
                skip_existing=not args.no_skip,
                ocr_dpi=args.ocr_dpi,
                enable_detailed_analysis=not args.no_detailed_analysis
            )

    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
