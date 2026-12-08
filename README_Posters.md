# Scientific Poster Processing Pipeline

Automated extraction and analysis of scientific conference posters (PDF) using AI-powered vision processing. Converts single-page poster PDFs into structured, searchable markdown with comprehensive figure analysis, quality assessment, and metadata integration.

**Powered by Claude Vision AI (newest Sonnet on your endpoint)** with mandatory RAG enhancement for high-accuracy text extraction from complex multi-column poster layouts.

---

## Table of Contents

- [Quick Start](#quick-start)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
  - [Command-Line Interface](#command-line-interface)
  - [Python API](#python-api)
  - [Processing a Single Poster](#processing-a-single-poster)
  - [Processing All Posters](#processing-all-posters)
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

# 2. Process all posters with metadata
python poster_pipeline.py --sharepoint "path/to/poster_pdfs" --metadata "path/to/metadata.xlsx"

# 3. Process all posters without metadata
python poster_pipeline.py --sharepoint "path/to/poster_pdfs"

# 4. Process a single poster
python poster_pipeline.py --sharepoint "test_poster" --metadata "metadata.xlsx" --single "test_poster/160.pdf"

# 5. Standardized filenames (Poster_Author_Conference_Year_Title.md)
python poster_pipeline.py --sharepoint "posters" --naming standardized --conference AACR --year 2026

# 6. Custom metadata format (different sheet and column names)
python poster_pipeline.py --sharepoint "posters" --metadata "custom.xlsx" --sheet "Abstracts" --col-title "Abstract Title" --col-authors "Speaker"

# 7. Custom output directory
python poster_pipeline.py --sharepoint "posters" --metadata "metadata.xlsx" --output "output_posters"

# 8. Reprocess all (ignore previously generated files)
python poster_pipeline.py --sharepoint "posters" --metadata "metadata.xlsx" --no-skip
```

The pipeline will process all PDFs and generate markdown files in `output/`.

---

## Installation & Setup

See [setup.md](setup.md) for complete installation instructions.

**Prerequisites:**
- Miniconda (Python 3.11)
- Required packages: `pdfplumber`, `pymupdf`, `pandas`, `openpyxl`, `anthropic`, `pytesseract`, `pillow`
- API credentials: `ANTHROPIC_AUTH_TOKEN` and `ANTHROPIC_BASE_URL`

**Additional for OCR fallback:**
- Tesseract OCR installed and accessible
- `TESSDATA_PREFIX` configured (auto-detected in conda environments)

**Optional: a gateway that serves models at `/model/{model}`.** By default the poster pipeline uses the same client as the other pipelines. If your endpoint is a gateway of that kind, `poster_gateway.py` can talk to it directly. Nothing about the gateway is written in the code: it is chosen with one setting and uses the host of `ANTHROPIC_BASE_URL`.

| Variable | Meaning |
|----------|---------|
| `POSTER_API_ROUTING` | `model` to use the gateway. Any other value (`auto`, the default, or `anthropic`) uses the shared client, as the other pipelines do. |
| `ANTHROPIC_BASE_URL` | The gateway's address: `https://<host>` or `https://<host>/model`. It must be HTTPS, a plain host name (not an IP address), the default port, with no credentials, query or fragment. |
| `ANTHROPIC_API_KEY` | The key, sent in the header below. It is read from the environment and never stored. |
| `VISION_MODEL` | The model name (required on this route). |
| `POSTER_API_KEY_HEADER` | Header that carries the key (default `x-api-key`). |
| `POSTER_API_TIMEOUT_SECONDS` | Timeout, at most 600 (default 300). |

The route is never chosen by the URL alone: with `POSTER_API_ROUTING` unset, the pipeline uses the shared client whatever `ANTHROPIC_BASE_URL` says, so a missing setting cannot send your key to a different server.

**Turning the route on.** If your `ANTHROPIC_BASE_URL` already points at the gateway, the one thing to add is:

```
POSTER_API_ROUTING=model
```

Together with `VISION_MODEL` and `ANTHROPIC_API_KEY` (this route sends an API key; a bearer token is not used). The pipelines read these from the **process environment**; no `.env` file is read by the code, so set them in the way your shell or tool loads its environment:

```bash
# bash / zsh, for the current session
export POSTER_API_ROUTING=model
```
```powershell
# PowerShell, kept for your user (open a new terminal afterwards)
[Environment]::SetEnvironmentVariable("POSTER_API_ROUTING", "model", "User")
```

If you keep your settings in a `.env` file, it only has an effect when something loads it into the environment before the pipeline starts (for example your shell, your IDE's run configuration or a tool such as `dotenv run`). Note that the credential loader (`.anthropic-credentials.toml` and the Windows registry fallback) only supplies `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN` and `ANTHROPIC_API_KEY`, so `POSTER_API_ROUTING` and `VISION_MODEL` are not taken from there.

The settings are checked when the poster pipeline creates its client, before any slide or page is sent, so a wrong or missing value stops the run at the start with a message that names the variable to fix. They are fixed from that moment: changing them while a run is going makes the next call fail with "configuration changed; start a new session", so set them before starting.

---

## Usage

### Command-Line Interface

```bash
python poster_pipeline.py [OPTIONS]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--input` / `--sharepoint` | *(required)* | Folder containing PDF posters |
| `--metadata` | *(optional)* | Excel file with poster metadata (enriches output) |
| `--output` | `output` | Output directory for markdown files |
| `--single` | *(none)* | Process a single PDF file only |
| `--recursive` | `False` | Recursively search subfolders for PDF files |
| `--no-skip` | `False` | Reprocess files that already exist |
| `--force-ocr` | `False` | Force OCR even if native text extraction works |
| `--ocr-dpi` | `200` | DPI for Tesseract OCR |
| `--no-detailed-analysis` | `False` | Skip Stage 2 figure analysis (faster) |
| `--naming` | `default` | Filename scheme: `default` or `standardized` |
| `--conference` | *(none)* | Conference name for standardized naming (e.g., AACR) |
| `--year` | *(none)* | Year for standardized naming (e.g., 2026) |
| `--verbose` | `False` | Enable debug logging |

**Metadata Column Configuration** — only needed when the Excel file uses different column names:

| Option | Default | Description |
|--------|---------|-------------|
| `--sheet` | `Full_Program_Copy` | Excel sheet name to read |
| `--col-poster-number` | `Presentation Number,Poster Number,...` | Comma-separated columns for poster number matching |
| `--col-title` | `Presentation Title` | Title column |
| `--col-authors` | `authors` | Authors column |
| `--col-institution` | `institution` | Institution/affiliation column |
| `--col-session-number` | `Session Number` | Session number column |
| `--col-session-title` | `Session Title` | Session title column |
| `--col-session-type` | `Session Type Name` | Session type column |
| `--col-day` | `Day` | Day/date column |
| `--col-session-start` | `Session Start` | Session start time column |
| `--col-session-end` | `Session End` | Session end time column |
| `--col-location` | `Location` | Location column |
| `--col-covered-by` | `Covered by` | Coverage person column |
| `--col-interested` | `Interested Colleagues` | Interested people column |

### Python API

```python
from poster_pipeline import PosterPipeline

# With metadata
pipeline = PosterPipeline(
    sharepoint_folder="path/to/posters",
    metadata_excel="path/to/AACR26_Selected_Apr13.xlsx",
    output_dir="output"
)

# Without metadata
pipeline = PosterPipeline(
    sharepoint_folder="path/to/posters",
    output_dir="output"
)

# With standardized naming
pipeline = PosterPipeline(
    sharepoint_folder="path/to/posters",
    output_dir="output",
    naming="standardized",
    conference="AACR",
    year="2026"
)

# With custom metadata column mapping
pipeline = PosterPipeline(
    sharepoint_folder="path/to/posters",
    metadata_excel="path/to/custom_export.xlsx",
    output_dir="output",
    sheet="Abstracts",
    column_overrides={
        "poster_number": ["ID", "Abstract ID"],
        "title": "Abstract Title",
        "authors": "Speaker",
        "institution": "Organization",
    }
)
```

### Processing a Single Poster

```python
from pathlib import Path

pipeline.process_single_poster(
    Path("path/to/160.pdf"),
    skip_existing=False
)
```

### Processing All Posters

```python
# Process all, skip already-processed files
pipeline.process_all_posters(skip_existing=True)

# Reprocess everything
pipeline.process_all_posters(skip_existing=False)

# Fast mode (no detailed figure analysis)
pipeline.process_all_posters(enable_detailed_analysis=False)
```

---

## Pipeline Architecture

The pipeline handles single-page scientific poster PDFs using a multi-stage approach combining native PDF text extraction, OCR fallback, and mandatory Vision AI enhancement.

### Processing Stages

#### 1. Poster Number Extraction & Metadata Matching

- Extracts poster number from filename (e.g., `160.pdf` → "160", `LB197.pdf` → "LB197")
- Requires at least 2 digits to avoid false matches on gene names (B7, CD3)
- When metadata is available: verifies candidate number exists in metadata before accepting
- When metadata is unavailable: accepts all regex-matched candidates directly
- **Title-based fallback** (requires metadata): If regex extraction fails, matches filename against metadata `Presentation Title` using:
  - Trailing number pattern (e.g., `Some Title - 348.pdf`)
  - Exact substring matching against metadata titles
  - Fuzzy matching (SequenceMatcher, threshold ≥0.75)
- Searches Excel metadata across multiple columns (Presentation Number, Poster Number, Abstract Number, Session Number)
- Returns full metadata row with session info, colleagues, scheduling
- Tracks unrecognized filenames that cannot be matched to any poster number

#### 2. PDF-to-Image Conversion & Encoding

- Converts poster PDF to PIL Image at 300 DPI using PyMuPDF
- Uses `Image.frombytes()` for direct pixel transfer (no PNG roundtrip)
- Resizes to max 2048px dimension (preserving aspect ratio) for API efficiency
- Encodes to base64 JPEG (quality 85) once — reused across all Vision AI calls
- Frees PIL image from memory after encoding

#### 3. Parallel: Structure Extraction + Text Extraction

Runs two operations concurrently via ThreadPoolExecutor:

- **Thread 1 — Structure Extraction (Vision AI)**: Identifies layout type (single-column, multi-column, irregular), section positions, reading order, figure locations
- **Thread 2 — Base Text Extraction**: Attempts native PDF text (pdfplumber), falls back to OCR (Tesseract) if quality is poor

#### 4. Mandatory Vision AI Enhancement (RAG)

- Always runs, regardless of base extraction quality
- Uses extracted text as RAG (Retrieval-Augmented Generation) context
- Corrects reading order issues from multi-column layouts
- Fixes OCR errors (character misrecognition: l vs 1, O vs 0)
- Preserves scientific terminology and formatting
- Result method: `{original_method}_vision_enhanced`

#### 5. Template Artifact Removal

- Detects and removes 20+ printing template patterns
- Cleans Genigraphics instructions, PowerPoint tips, "DO NOT POST" warnings
- Applied after Vision AI enhancement to clean final text

#### 6. Figure Analysis (Two-Stage with Parallel Processing)

- **Stage 1 — Figure Identification**: Identifies all figures, extracts numbers/titles/types, generates initial descriptions, includes caption extraction
- **Stage 2 — Detailed Analysis (Parallel)**: Deep per-figure analysis with up to 5 concurrent API calls; extracts axis labels, statistical values, p-values, data series, color coding, legends
- Fallback: If no figures detected in Stage 1, retries with more explicit prompt

#### 7. Quality Assessment & Filtering

- Scores 4 dimensions on 0-10 scale (see [Quality Assessment](#processing-log--quality-assessment))
- Applies penalties for template contamination and figure-caption mismatches
- Only generates markdown for GOOD (≥5.5) or EXCELLENT (≥8.0) quality
- FAIR/POOR posters logged but not saved
- There is no section-extraction step: a poster is not a paper, so its text is not cut into Abstract/Methods/Results/Conclusions

#### 8. Markdown Generation

- YAML frontmatter, then the title, poster number, authors and affiliation
- The poster's own text, **once and unchanged**, in reading order, with its own headings
- Each figure's vision description is inserted right after that figure's caption block, as a quoted block marked `[Vision description]` so the poster's words and the model's words stay distinct
- A figure with a printed number goes after that figure's caption; one without goes under the poster section whose wording its title shares; anything that matches neither is listed once at the end under its own heading. No description is dropped
- A short footer states the extraction method, model and quality score

---

## Key Features

### Vision AI with RAG Enhancement
- **Mandatory enhancement**: All posters processed with Vision AI (not optional)
- **RAG-powered**: Uses extracted text as context for better accuracy
- **Multi-column support**: Handles complex poster layouts with correct reading order
- **Error correction**: Fixes OCR character misrecognition against visual content

### Intelligent Figure Analysis
- **Two-stage approach**: Quick identification + deep per-figure analysis
- **Parallel Stage 2**: Up to 5 figures analyzed simultaneously
- **Caption extraction**: Spatially identifies and extracts figure captions
- **Rich output**: Axis labels, statistical values, key findings per figure

### Production Ready
- **Resume capability**: `skip_existing=True` allows interrupted runs to continue
- **Quality filtering**: Only saves high-quality outputs (GOOD or EXCELLENT)
- **Processing log**: Tab-separated log with quality scores for all posters
- **Merck Foundry integration**: Uses internal AI proxy
- **Cached API client**: Single Anthropic client instance reused across all calls

---

## Output Format

### Generated Files

```
output/
├── poster_160.md
├── poster_LB197.md
├── quality_log.txt
└── ...
```

### Naming Schemes

| Scheme | Flag | Pattern | Example |
|--------|------|---------|---------|
| Default | `--naming default` | `poster_{NUM}.md` | `poster_160.md` |
| Standardized | `--naming standardized` | `Poster_{Author}_{Conference}_{Year}_{Title}.md` | `Poster_Ziblat_AACR_2026_FGFR3_impairs_DC1sCD8_T_cell.md` |

Standardized naming extracts:
- **Author** — first author's last name (from Vision AI poster analysis, or metadata if available)
- **Conference** — from `--conference` CLI argument
- **Year** — from `--year` CLI argument (falls back to metadata session date if available)
- **Title** — first 5 words of the poster title, sanitized for filesystem safety

### Markdown Structure

```markdown
---
poster_number: 160
interested_colleagues: John Doe, Jane Smith
session_number: S01
session_title: "Biomarkers Predictive of Therapeutic Benefit"
session_type: Poster Session
day: 04/19/2026
session_start: "4/19/2026 2:00:00 PM"
session_end: "4/19/2026 5:00:00 PM"
location: Section 40
extraction_method: native_vision_enhanced
vision_model: claude-sonnet-5-5
processing_date: 2026-04-21
quality_overall: 8.5/10
quality_assessment: Excellent
---

# Poster Title

**Poster Number**: #160
**Authors**: First Author, PhD; Second Author, MD
**Affiliation**: Institution One; Institution Two

---

## BACKGROUND

The poster's own text, exactly as it reads on the poster, under the poster's own heading...

## RESULTS

**Figure 1.** The poster's own caption for the figure, with its panel list...

> **[Vision description]** **Figure 1A: Dose-response of compound X in cell line Y**
> *Line plot (dose-response curve)*
>
> What the graphic shows...
>
> Key findings:
> - First major finding from the figure
>
> Statistics: p<0.001, n=50 per group
>
> Detailed analysis: axis labels, data series, statistical values, legend...

> **[Vision description]** **Figure 1B: ...**

**Figure 2.** The next caption, followed by its own vision description...

## CONCLUSIONS

The poster's own conclusion text...

---

*Text read from the poster and put in reading order by the vision model; the quoted "Vision description" blocks are the model's reading of each graphic, not the poster's wording.*

*extraction: native_vision_enhanced | model: claude-sonnet-5-5 | figures described: 5 numbered | quality: 8.5/10 (Excellent) | processed: 2026-04-21*
```

The headings above (`BACKGROUND`, `RESULTS`, ...) are whatever the poster itself uses; they are not a fixed template and differ from poster to poster. Posters whose graphics have no printed figure number get their descriptions under the poster section the graphic belongs to, marked "placed by section"; any that cannot be tied to a section are listed together at the end under *Figures not matched to a place in the poster text*.

---

## Excel Metadata (Optional)

Metadata is **optional**. Without it, the pipeline still extracts all content from the poster image using Vision AI — including title, authors, and affiliation. When no metadata file is provided, the pipeline logs:

> *Unfortunately, no additional metadata is available for the poster extraction. Poster extraction proceeds without additional information.*

When metadata **is** provided, the pipeline enriches the output with session info, interested colleagues, and scheduling data. By default, the pipeline reads a sheet named `Full_Program_Copy` and expects these columns:

| Column (default name) | Role | Description |
|--------|------|-------------|
| Presentation Number / Poster Number / Abstract Number / Session Number | `poster_number` | Poster identifier (searched across multiple columns) |
| Presentation Title | `title` | Used for title-based fuzzy matching when filename is not numeric |
| authors | `authors` | Poster authors |
| institution | `institution` | Affiliation/institution |
| Interested Colleagues | `interested` | Names of colleagues who flagged this poster |
| Covered by | `covered_by` | Assigned reviewer |
| Session Number | `session_number` | Session identifier |
| Session Title | `session_title` | Session name |
| Session Type Name | `session_type` | e.g., "Poster Session" |
| Day | `day` | Presentation date |
| Session Start | `session_start` | Start time |
| Session End | `session_end` | End time |
| Location | `location` | Physical location |

**Flexible metadata**: If your Excel file uses different column names or a different sheet, use `--sheet` and `--col-*` flags to remap them. Only specify columns that differ from the defaults — any column not present in the spreadsheet is silently skipped:

```bash
python poster_pipeline.py --sharepoint posters \
  --metadata export.xlsx \
  --sheet "Abstracts" \
  --col-title "Abstract Title" \
  --col-authors "Speaker" \
  --col-poster-number "ID,Number"
```

**Matching logic**: The pipeline extracts a poster number from the filename, then searches across the configured poster number columns. Falls back to full-row scan if no match found. For title-based filenames, uses substring and fuzzy matching against the configured title column (threshold ≥0.75).

---

## Processing Log & Quality Assessment

### Processing Log

After processing, check `output/quality_log.txt`:

```
TIMESTAMP            POSTER_NUM  QUALITY_SCORE  ASSESSMENT                      STATUS   FILENAME
2026-04-21 14:23:15  160         8.5            Excellent                       SAVED    160.pdf
2026-04-21 14:25:30  LB197       7.2            Good                            SAVED    LB197.pdf
2026-04-21 14:28:01  2956        2.7            Poor - Consider manual review   SKIPPED  2956.pdf
2026-04-21 14:30:12  1887        5.3            Fair                            SKIPPED  1887.pdf
```

### Quality Dimensions

| Dimension | Weight | What it Measures | Score 10 = |
|-----------|--------|------------------|------------|
| Text Extraction | 0.25 | Length, coherence, low fragmentation | >10K chars, low tiny-word ratio |
| Figure Analysis | 0.35 | Figure count, detail level, key findings | 7+ figures with detailed analysis |
| Structure Parsing | 0.25 | Text organised under at least 3 headings (4 pts); share of figure descriptions that can be placed by caption or section instead of listed at the end (6 pts) | Headed text and every figure placed |
| Caption Quality | 0.15 | Clean captions without template contamination | All captions clean |

### Quality Penalties

| Penalty | Amount | Trigger |
|---------|--------|---------|
| Template contamination | -0.5 per artifact | Genigraphics, PowerPoint tips detected |
| Template cap | -2.0 max | Multiple template artifacts |
| Figure-caption mismatch | -0.5 per mismatch | Missing figure/panel units or unmentioned numbered figures (one mismatch tolerated) |
| Figure-caption mismatch cap | -2.0 max | Consistency penalty capped to prevent excessive point loss |
| Caption artifacts | -2.0 per contaminated | Template text found in figure captions |

Figure consistency compares numbered figure/panel identities, not raw analysis
entries against main captions. Named panels replace their parent as counting
units; nonconsecutive labels are preserved and duplicates do not inflate counts.
Unnumbered graphics and standalone tables are not extra numbered figures. Logs
and Markdown report these counts separately. Weights, bonuses and penalty limits
are unchanged.

### Quality Thresholds

- **Excellent** (8-10): Comprehensive extraction, rich figure analysis, no issues → **Markdown generated**
- **Good** (5.5-8): High quality, minor issues → **Markdown generated**
- **Fair** (4-5.5): Partial extraction, figures missing or not placeable → **Skipped, logged for review**
- **Poor** (<4): Major extraction failures → **Skipped, manual review required**

### Status Values

- `SAVED`: Successfully processed and markdown generated
- `SKIPPED`: Quality below threshold (FAIR/POOR)
- `FAILED`: Processing error (PDF conversion, API failure)
- `UNRECOGNIZED`: Filename could not be matched to any poster number in metadata

---

## Performance & Scalability

### Processing Time

- **Single poster** (few figures): ~1.5-2 minutes
- **Single poster** (many figures): ~2.5-4 minutes
- **Full batch** (100+ posters): ~3-5 hours estimated
- **Fast mode** (`--no-detailed-analysis`): ~60% faster

### API Usage

Each poster makes approximately:
- 1 API call for structure extraction (parallel with text)
- 1 API call for Vision AI text enhancement (~10K tokens)
- 1 API call for figure identification — Stage 1 (~8K tokens)
- N API calls for detailed figure analysis — Stage 2 (~5K tokens each, parallel)
- 1 API call for section extraction + executive summary combined (~3K tokens)

**Total per poster**: 4+N API calls, ~30K-60K tokens (varies by figure count)

### Optimization Features

- **Cached API client**: Single Anthropic client instance reused across all calls
- **Pre-encoded image**: Base64 JPEG encoded once, passed to all Vision AI calls
- **Parallel Steps 1+2**: Structure extraction and text extraction run concurrently
- **Parallel figure analysis**: Up to 5 concurrent Stage 2 API calls
- **Combined section+summary call**: One API call generates both (saves 1 call per poster)
- **Image.frombytes()**: Direct pixel buffer transfer, no PNG encode/decode roundtrip
- **Max 2048px resize**: Images resized to max dimension before encoding, reduces API payload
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

### Package Import Errors

```bash
# Activate environment
conda activate ds_env

# Install all dependencies
conda install -c conda-forge pdfplumber pymupdf pandas openpyxl pytesseract pillow -y
pip install anthropic

# Verify installations
python -c "import pdfplumber, anthropic, pandas, pytesseract; print('All packages OK')"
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

The pipeline gracefully handles OCR failures — it proceeds with Vision AI only.

### Excel Permission Errors

If `PermissionError` occurs when reading the Excel file:
- Close the file in Excel
- Or use pandas (which handles some lock scenarios): the pipeline uses `pd.read_excel()` which is more resilient

### Low Quality Scores

If many posters are being skipped (FAIR/POOR quality):
- Check PDF quality — ensure they're not corrupted
- Verify PDFs are text-based or have good scan quality
- Try `--force-ocr` for scanned posters
- Review `output/quality_log.txt` for specific issues
- Check for excessive template contamination

---

## Known Limitations

1. **Language**: Optimized for English scientific posters
2. **Image quality**: Very low-resolution scans may have reduced accuracy
3. **Non-standard formats**: Highly irregular layouts may have reading order issues
4. **Figure types**: 3D molecular structures and complex schematics may have limited analysis
5. **Math equations**: Complex LaTeX equations may not extract perfectly
6. **API dependency**: Requires active Merck Foundry access
7. **Quality gate**: FAIR/POOR posters are not saved — may miss recoverable content

---

## License

Internal tool for Merck Group - Conference poster processing

**Confidential & Proprietary**
