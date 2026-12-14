# Scientific Talk Processing Pipeline

Automated extraction and analysis of scientific conference talk slides (PDF screenshots) using AI-powered vision processing. Converts multi-slide presentation PDFs into structured, searchable markdown with comprehensive slide content extraction, executive summaries, and metadata integration.

**Powered by Claude Vision AI (newest Sonnet on your endpoint)**: every slide is read by the model, one call per slide, with an optional OCR pre-pass as a reference where Tesseract is installed.

---

## Table of Contents

- [Quick Start](#quick-start)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
  - [Command-Line Interface](#command-line-interface)
  - [Python API](#python-api)
  - [Processing a Single Talk](#processing-a-single-talk)
  - [Processing All Talks](#processing-all-talks)
- [Pipeline Architecture](#pipeline-architecture)
  - [Processing Stages](#processing-stages)
  - [Key Features](#key-features)
- [Output Format](#output-format)
- [Excel Metadata Requirements](#excel-metadata-requirements)
- [Processing Log & Quality Assessment](#processing-log--quality-assessment)
- [Performance & Scalability](#performance--scalability)
- [Troubleshooting](#troubleshooting)
- [Known Limitations](#known-limitations)

---

## Quick Start

```bash
# 1. Activate environment
conda activate ds_env

# 2. Process all talks in a folder (no abstracts workbook needed)
python talk_pipeline.py --input "C:\path\to\talks" --output "output_talks"

# 3. Process a single talk
python talk_pipeline.py --single "path/to/06_ED03_J.Doe_Title of the talk.pdf"

# 4. With the abstracts workbook (adds the abstract, session title and abstract number when a talk matches one)
python talk_pipeline.py --talks "C:\path\to\talks" --metadata "AACR2026_Abstracts.xlsx" --output "output_talks"

# 5. Reprocess all (ignore previously generated files)
python talk_pipeline.py --no-skip
```

The pipeline will process all PDFs and generate markdown files in `output_talks/`.

---

## Installation & Setup

See [setup.md](setup.md) for complete installation instructions.

**Prerequisites:**
- Miniconda (Python 3.11)
- Required packages: `pymupdf`, `pandas`, `openpyxl`, `anthropic`, `pytesseract`, `pillow`
- API credentials: `ANTHROPIC_AUTH_TOKEN` and `ANTHROPIC_BASE_URL`

**Additional for OCR pre-pass:**
- Tesseract OCR installed and accessible
- `TESSDATA_PREFIX` configured (auto-detected in conda environments)

---

## Usage

### Command-Line Interface

```bash
python talk_pipeline.py [OPTIONS]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--input` / `--talks` | *(required)* | Folder containing talk PDFs |
| `--metadata` | *(none)* | Optional Excel file with abstract metadata. A path that does not exist is ignored with a warning |
| `--output` | `output_talks` | Output directory for markdown files |
| `--single` | *(none)* | Process a single PDF file only |
| `--recursive` | `False` | Recursively search subfolders for PDF files |
| `--no-skip` | `False` | Reprocess files that already exist |
| `--naming` | `default` | Filename scheme: `default`, `detailed`, or `dated` |
| `--verbose` | `False` | Enable debug logging |

### Python API

```python
from talk_pipeline import TalkPipeline

pipeline = TalkPipeline(
    talks_folder="path/to/talks",
    metadata_excel=None,   # or "path/to/AACR2026_Abstracts.xlsx"; optional
    output_dir="output_talks",
    recursive=False,
    naming="default"
)
```

### Processing a Single Talk

```python
from pathlib import Path

pipeline.process_single_talk(
    Path("path/to/04_ED03_C.Bunne_Toward virtual patients.pdf"),
    skip_existing=False
)
```

### Processing All Talks

```python
# Process all, skip already-processed files
pipeline.process_all_talks(skip_existing=True)

# Reprocess everything
pipeline.process_all_talks(skip_existing=False)
```

---

## Pipeline Architecture

The pipeline handles multi-slide presentation PDFs where each page is a screenshot image (no extractable text). Every slide is read by the vision model in its own call, and the slide's number is its page number.

### Processing Stages

#### 1. Filename Parsing & Metadata Matching

- Parses structured filename: `NN_SESSION_Speaker_Title.pdf`. This is only a fallback and the source of the session code: the title and speaker in the file are read from the first slides
- Extracts talk number, session code, speaker name, title
- If a workbook was given, matches to abstract in Excel by speaker last name + title keyword similarity
- 44 of 77 AACR 2026 talks have matching abstracts (minisymposia oral presentations)
- 33 talks are invited/plenary speakers without submitted abstracts — processed from slides only

#### 2. Slide Rendering

- Renders each slide page at 150 DPI using PyMuPDF (at half that if a page is too large to render)
- Trims a black frame or white margin around the slide (recordings and photographs of screens), so the model reads it at a higher effective resolution
- Handles talks with 13-70 slides

#### 3. OCR Pre-Pass (optional reference)

- Where Tesseract is installed, runs OCR on each slide and passes the text to the model as a reference, to be checked against the image
- Where it is not, this step is skipped and the slides are read from the image alone
- OCR text may contain errors: the model uses it as a guide, not ground truth

#### 4. Slide Reading and Header (Core)

- One model call per slide, 4 slides of a talk at a time; the results are put back in page order, so slide N is always page N
- Each slide gives, in this order: its **text content** as printed, a detailed **vision description** if the slide shows a figure, chart, photo or diagram (axes, series, values, statistics, conclusion), and one **key point** sentence
- The text content is complete (every bullet, label, legend entry, footnote and every number printed on a chart, such as axis ticks, bar values, n= and p-values) and is grouped the way the slide groups it ("Green circles: ...", "Top left panel, y-axis ticks: ..."). It is asked not to describe shapes or position in sentences
- Text hidden by a webcam or glare is marked `[hidden]`, not completed from guesswork
- A call that fails is tried again after 10, 30 and 90 seconds; a reply that is cut off is retried with a larger output limit. A slide that still cannot be read is named in the file and listed in the front matter (`slides_not_fully_read`), never dropped
- The header (title, speaker(s), affiliation, event) is read by a separate call from the first 3 slides, widening to the first 8 when those give neither a title nor a speaker

#### 5. Executive Summary & Key Takeaways (Single API Call)

- Sends the text, key point and figure description of **every** slide + abstract (if available) to Vision AI
- A talk whose slides exceed 40K chars is cut into parts at slide boundaries; each part is condensed to notes (every number, name and result kept) and the summary is written from the notes of the whole talk. No slide is left out of the summary
- Generates both outputs in one API call
- **Executive summary**: 3-5 paragraph scientific prose covering research question, methods, key results, implications
- **Key takeaways**: 4-7 bullet points focusing on novel results, clinical implications, methodological advances

#### 6. Quality Assessment

- Scores 5 talk-specific dimensions on 0-10 scale (see [Quality Assessment](#processing-log--quality-assessment))
- Overall score: weighted combination, clamped to 0-10
- Assessment label: Excellent / Good / Fair / Poor

#### 7. Markdown Generation

- Structured format with YAML frontmatter (quality scores included)
- Header (title, speaker(s), affiliation, event, session), then the executive summary, the abstract (if available), one section per slide, and the key takeaways
- If the slides state no title, the heading is the file name and the file says so; the same for the speaker

---

## Key Features

### Vision AI per Slide
- **One call per slide**: a failed or cut-off slide is retried alone and flagged, and does not take other slides down with it
- **Page-order numbering**: slide numbers come from the page index, not from the model
- **Figures described separately**: text and figure description are separate parts of each slide
- **Optional OCR reference**: used where Tesseract is installed

### Intelligent Metadata Matching
- **Speaker-based matching**: Finds abstracts by speaker last name + title keywords
- **Optional**: the workbook is not required; without it every talk is processed from its slides
- **Graceful degradation**: Talks without abstracts proceed with slide-only extraction
- **Rich metadata**: Session title, start time, abstract URL, authors, affiliations

### Production Ready
- **Resume capability**: `skip_existing=True` allows interrupted runs to continue
- **Processing log**: Tab-separated log with quality scores for all processed talks
- **Quality frontmatter**: Scores embedded in each markdown file
- **Merck Foundry integration**: Uses internal AI proxy
- **Cached API client**: Single Anthropic client instance reused across all calls

---

## Output Format

### Generated Files

```
output_talks/
├── talk_06_ED03_Doe_title_of_the_talk.md
├── talk_52_MSMCB0701_Roe_title_of_another_talk.md
├── processing_log.txt
└── ...
```

### Filename Convention

```
talk_{NUMBER}_{SESSION}_{Speaker}_{title_slug}.md
```

### Markdown Structure

```markdown
---
talk_number: 06
session_code: ED03
session_title: "AI and Foundation Models in Medicine"
speaker: "J. Doe"
title: "Title of the talk"
num_slides: 13
abstract_number: 12345
abstract_url: "https://www.abstractsonline.com/..."
start_time: "4/17/2026 10:00:00 AM"
processing_date: 2026-04-29
vision_model: claude-sonnet-5-5
quality_overall: 8.4/10
quality_assessment: Excellent
---

# Example talk title: a subtitle

**Speaker(s)**: Jane Doe, MD

**Affiliation(s)**: Example Institute

**Event**: Example Meeting, April 17 2026

**Session**: ED03 — AI and Foundation Models in Medicine
(or "ED03 (session code from the file name; no session title available)" without a workbook)

**Authors (abstract)**: (only if an abstract matched)

**Slides**: 13

---

## Executive Summary

AI-generated 3-5 paragraph scientific summary capturing the full
narrative arc of the presentation...

---

## Abstract

Published abstract text from AACR (if matched from Excel metadata)...

---

## Slide Content

### Slide 1

**Text content**:

Title: Example talk title: a subtitle
Speaker: Jane Doe, MD

**Key point**: Opens the talk on its subject.

### Slide 2

**Text content**:

Title: Example slide title
- First bullet
- Second bullet

> **[Vision description]**
>
> A schematic drawn as a horizontal timeline... (only for a slide that shows a figure, chart or image)

**Key point**: One sentence on what the slide communicates.

[... additional slides ...]

---

## Key Takeaways

- Key finding or message #1
- Key finding or message #2
- Key finding or message #3
- Key finding or message #4
- Key finding or message #5
```

---

## Excel Metadata Requirements

The Excel file should be `AACR2026_Abstracts.xlsx` with a sheet named `Sheet1` containing:

| Column | Description |
|--------|-------------|
| `Abstract Title` | Title of the abstract (HTML-formatted) |
| `Abstract Text` | Full abstract text (HTML-formatted) |
| `Abstract Number` | Unique abstract identifier |
| `Abstract Authors` | Author list with affiliations (HTML superscripts) |
| `Abstract Companies` | Institutional affiliations |
| `Activity` | "Invited Speaker", "Abstract Submission", "Late Breaking..." |
| `Session Title` | Session name |
| `Start` | Presentation start time |
| `AbstractUrl` | Link to online abstract |

The workbook is optional. Without it the abstract, session title, abstract number and start time are simply left out.

**Matching logic**: The pipeline searches `Abstract Authors` for the speaker's last name, then ranks matches by title keyword overlap (minimum score of 2 required).

---

## Processing Log & Quality Assessment

### Processing Log

After processing, check `output_talks/processing_log.txt`:

```
TIMESTAMP           TALK_NUM  SESSION     SPEAKER  SLIDES  OCR_CHARS  CONTENT_CHARS  SUMMARY_CHARS  ABSTRACT_MATCH  QUALITY  ASSESSMENT  STATUS
2026-04-29 15:23:09 06        ED03        Doe      13      3460       17355          4122           No              8.4      Excellent   SAVED
2026-04-29 15:30:15 52        MSMCB0701   Roe      18      4820       33689          3382           Yes             9.1      Excellent   SAVED
2026-04-29 15:35:00 01        ED54        Poe      16      0          0              0              No                                   FAILED_EXTRACTION
```

### Quality Dimensions

| Dimension | Weight | What it Measures | Score 10 = |
|-----------|--------|------------------|------------|
| Content Coverage | 0.30 | Chars extracted per slide | >= 800 chars/slide |
| OCR Support | 0.15 | OCR text available as ratio of final content (left out, and the other weights scaled up, when OCR did not run) | ~67% ratio |
| Summary Quality | 0.25 | Executive summary length + takeaway count | 3000+ chars + 5 takeaways |
| Slide Coverage | 0.20 | % of slides that were read completely (a slide that failed or was cut off does not count) | 100% coverage |
| Abstract Enrichment | 0.10 | Whether abstract metadata was matched | Yes = 10, No = 5 |

### Quality Thresholds

- **Excellent** (8-10): Comprehensive extraction, rich summaries, full coverage
- **Good** (5.5-8): High quality, most slides captured, good summary
- **Fair** (4-5.5): Partial extraction, some slides missed
- **Poor** (<4): Major extraction failures

### Status Values

- `SAVED`: Successfully processed and markdown generated
- `SAVED_INCOMPLETE`: Markdown generated, but some slides could not be fully read (listed in the front matter)
- `FAILED_CONVERSION`: Could not open the PDF or it has no pages
- `FAILED_EXTRACTION`: No slide could be read

---

## Performance & Scalability

### Processing Time

Typical times, without OCR (Tesseract not installed):

- **A short talk (about 15 slides)**: under a minute
- **A medium talk (about 20 slides)**: a few minutes
- **A long talk (30 to 45 slides)**: a few minutes to five minutes
- The time grows with the number of slides (one call per slide, 4 at a time within a talk), and with how busy the model service is: the same talk is slower when other talks run alongside it

### API Usage

Each talk makes:
- one call per slide (one image, with a limit of 8192 output tokens, asked again with 16384 when a reply is still cut off; only the tokens a reply uses are billed, and most slides use far fewer)
- one call for the header (the first 3 slides, or 8 when those give no title or speaker; 1 to 2 calls)
- one call for the executive summary + key takeaways combined; a talk whose slide text exceeds 40K characters adds one condensing call per 40K characters before it

**Total per talk**: slides + 2 to 4 calls. A 40-slide talk is about 42 calls.

### Optimization Features

- **Cached API client**: Single Anthropic client instance reused across all calls
- **Concurrent slides**: 4 slides of a talk are read at the same time; each slide is rendered and encoded inside its own call
- **Combined summary call**: Executive summary + key takeaways in one API call (saves 1 call per talk)
- **Whole-talk summary**: a long talk is condensed in parts at slide boundaries, so the summary covers every slide
- **Image resizing**: Max 1568px dimension reduces API payload size
- **JPEG quality 85**: Balances image size and readability
- **Cached existing files**: Output directory scanned once at startup
- **Skip-existing mode**: Fast reruns after interruption (`--no-skip` to override)
- **TESSDATA_PREFIX auto-detection**: Configured once at initialization from conda environment

---

## Troubleshooting

### API Credentials Missing

```powershell
# Set credentials (Windows PowerShell - Administrator mode)
[Environment]::SetEnvironmentVariable("ANTHROPIC_AUTH_TOKEN", "your-token", "User")
[Environment]::SetEnvironmentVariable("ANTHROPIC_BASE_URL", "https://palantir.mcloud.merckgroup.com/language-model-service/api/proxy/anthropic", "User")

# Restart terminal to load new variables
```

### OCR Not Working

```bash
# Check Tesseract is installed
tesseract --version

# If missing in conda:
conda install -c conda-forge tesseract -y

# Verify TESSDATA_PREFIX
python -c "import pytesseract; print(pytesseract.get_tesseract_version())"
```

The pipeline gracefully handles OCR failures — it proceeds with Vision AI only (quality may be slightly lower).

### Excel Permission Errors

If `PermissionError` occurs when reading the Excel file:
- Close the file in Excel
- Or use pandas (which handles some lock scenarios): the pipeline uses `pd.read_excel()` which is more resilient

### OneDrive Sync Delays

The talks folder is on OneDrive. If files appear missing or processing is slow:
- Ensure OneDrive has synced the folder locally
- Check file availability (cloud-only files need to download first)
- Large PDFs (50-125 MB) may take time to sync

### Low Quality Scores

If talks score FAIR or POOR:
- Check if the PDF is corrupted or has unusual formatting
- Very dark slides or low-contrast text may reduce OCR quality
- Animated slides captured as screenshots may have overlapping content
- Review the `processing_log.txt` for patterns

---

## Known Limitations

1. **Image-only PDFs**: Relies entirely on Vision AI for content extraction (no native text available)
2. **Batch granularity**: 5 slides per batch may miss inter-slide context; narrative flow between batches is inferred
3. **Abstract matching**: Speaker name matching may fail for common surnames or hyphenated names
4. **Animated content**: Slides captured mid-animation may have overlapping or partial content
5. **Language**: Optimized for English scientific presentations
6. **Large presentations**: Talks with 40+ slides consume significant API tokens
7. **OneDrive latency**: File access from OneDrive synced folders can be slow for large PDFs
8. **No quality gate**: All talks generate markdown regardless of quality score (no FAIR/POOR filtering)

---

## License

Internal tool for Merck Group - Conference talk processing

**Confidential & Proprietary**
