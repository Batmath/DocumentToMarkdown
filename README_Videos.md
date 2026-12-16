# Session Video Pipeline

Turns recorded conference sessions into slide decks and notes. The recordings show the slide large, with the speaker in a small
picture-in-picture inset and, at times, a camera shot of the stage only. One video usually holds a whole session: several talks by
different speakers, with the chair's introductions, Q&A and sometimes a panel.

The notes and the slide PDFs go to two folder trees of the same shape, so the PDFs can be uploaded on their own (for example to the
conference SharePoint):

```
output_videos/
  notes/<Day>/<Session>/    00_Session_Overview.md, the talk notes, the panel note, <Session_Name>_transcript.md
  slides/<Day>/<Session>/   the talk PDFs
  _work/<Day>/<Session>/    the cache
```

The notes name other files by file name and folder, not by wikilinks: a talk note gives its PDF as
"01_Sahin_Immunotherapy_Innovations.pdf (63 slides), in the slides folder under Day3/Michel Clavel Lecture Immunotherapy Innovations"
(and as `slides_pdf` in the front matter), and the overview and panel notes name the talk notes, which sit in the same folder. A session
written in the earlier layout (notes and PDFs together in `output_videos/<Day>/<Session>/`) is moved into the two trees the next time the
pipeline sees it, also when it skips the session as done.

For every talk in a video the pipeline writes:

- **`NN_Speaker_Title.pdf`**: the talk's slides. Only the slide area is kept (no speaker inset, no stage shots), one page per slide in
  its final build state. Laser-pointer and cursor movements do not create new pages and are removed from the page image. A slide the speaker
  returns to appears once.
- **`NN_Speaker_Title.md`**: front matter, executive summary, the published abstract (when the abstract book has the talk), the speaker's
  introduction, then per slide the slide content (text, figure description, key point, read by the vision model) and **what was said**
  about it (a summary of the transcript while the slide was shown), then the Q&A and the key takeaways.

And per session:

- **`00_Session_Overview.md`**: session title, chairs, a table of the talks (time, speaker, title, slides, abstract number, note
  completeness, transcript confidence, the file name of each note), the moderation summaries, and a short summary of the panel
  discussion with the file name of its note.
- **`NN_Panel_discussion_<session>.md`** (only when the session has a panel): the panelists with their affiliation, their talk and its
  note's file name, and a few sentences on it, so the discussion reads on its own; a summary of the discussion; every question with who asked and who
  answered.
- **`<Session_Name>_transcript.md`** (for example `Plenary_Session_4_ADCs_transcript.md`): the full transcript with a time stamp about
  every 30 seconds. The name is the video's, words joined by underscores. A session that has the older `transcript.md` is renamed, and the
  talk notes that name it are updated, the next time the pipeline sees it.

Everything else (talk segmentation, slide readings, transcripts, voice prints, the note checks, contact sheets) stays in the work cache
(`output_videos/_work/<Day>/<session>/`), so a session's notes folder holds only the notes and the transcript, and its slides folder
only the PDFs.

## Quick Start

```bash
conda activate ds_env
pip install faster-whisper imageio-ffmpeg     # once

# all session videos (Day1, Day2, ... sub-folders), with the abstract book
python video_pipeline.py --input "C:\...\ENA 2026\Presentations" --recursive ^
    --abstract-book "C:\...\ENA 2026\ENA 2026_Abstract Book.pdf"

# one video, with contact sheets of the detected slides for a visual check
python video_pipeline.py --input "C:\...\Presentations" --single "C:\...\Presentations\Day2\Plenary Session 3 ....mp4" ^
    --abstract-book "C:\...\ENA 2026_Abstract Book.pdf" --debug
```

Output goes to `output_videos/notes/<Day>/<Session>/` and `output_videos/slides/<Day>/<Session>/`. Give `--input` together with `--single` so the day folder is kept in the output path.

## Command-Line Interface

| Flag | Description |
|------|-------------|
| `--input` | Folder with session videos (or one video) |
| `--single` | Process one video |
| `--output` | Output folder (default `output_videos`) |
| `--abstract-book` | Abstract book PDF. Used to name the talks, help the speech recogniser spell drug and author names, and add the abstract to each matched talk |
| `--recursive` | Also look in sub-folders |
| `--whisper-model` | `small` (default, about 1/4 to 1/3 of real time on a laptop CPU) or `medium` (more accurate, about 3x slower); also `tiny`, `base`, `large-v3` |
| `--language` | Spoken language as a two letter code (`en`, `de`, `fr` ...). By default it is detected for each video from five 30 second stretches of speech (the result and its confidence are logged; below 60% sure, English is taken). The notes are written in English whatever the language spoken. The code is stored as `spoken_language` in each note |
| `--sample-fps` | Frames per second sampled for slide detection (default 1) |
| `--reuse-segments` | Reuse the cached talk segmentation when rebuilding the notes after a pipeline change (skips the talk-finding calls) |
| `--no-skip` | Redo videos that already have a session overview |
| `--debug` | Also write `debug_slides_N.jpg` contact sheets to the work cache (every detected slide with its time and talk number) |

## How It Works

Every stage caches its result in `output_videos/_work/<Day>/<Session>/`, so an interrupted run resumes where it stopped and a later stage
can be redone without the earlier ones.

| Stage | What happens | Time for a 90 min session |
|---|---|---|
| 1. Sample | One sequential ffmpeg pass decodes a small grey thumbnail per second | about 6 min (the file is read once; on a SharePoint-synced folder this also downloads it) |
| 2. Layout | The slide area and the speaker inset are found (see below) | seconds |
| 3. Slides | Slide segmentation and full-resolution page images | 1 to 3 min |
| 4. Transcript | faster-whisper on the CPU, voice-activity filtered, with word time stamps; the session's drug codes and author names, and the terms on the slides shown in each 3 minute stretch, are given as vocabulary | about 25 to 35 min with `small` |
| 5. Talks | One model call splits the session into moderation, talks, Q&A and panel parts, with speaker, title and abstract number; a second places each boundary on the change of speaker; the presenter's voice then checks each talk start | 3 to 6 min |
| 6. Read | One vision call per slide: the slide image plus what was said while it was shown (dense slides enlarged, plain slides on the summary model) | 3 to 6 min |
| 7. Write | Intro, Q&A and moderation summaries, executive summary per talk, PDFs and notes | 1 to 3 min |

### Layout

- The recording's own frame (the borders of the slide area and of the inset, the conference banner) consists of lines that are present in
  almost every frame. A camera shot of the stage hides them, so frames that lack them are not slide frames.
- The speaker inset is where the picture changes in most consecutive frames (a talking head), snapped to its border lines.
- The slide area is the largest region whose picture varies across frames (slides change there), outside the inset, snapped to its border
  lines and corrected to a 16:9 or 4:3 shape.
- When the inset sits on top of a full-screen slide, it is painted over with the slide's background colour on the page images (what it
  hides cannot be recovered).

### Slides

- Consecutive frames whose slide area does not change, apart from a small moving spot (laser pointer, cursor), form one stable picture.
- A picture that keeps the edges of the previous one and adds to them is a **build step**: the slide continues, and its page image moves
  to the fuller picture. The old content must also stay as it was: two tables or charts in the same template share most of their edges,
  but the numbers in them change in place, so they are two slides.
- A picture that matches an earlier slide is a **return** to it: the time is added to that slide and no page is added.
- Pictures shown for under 2 seconds (transitions) are skipped, and blank screens are dropped. A slide with a moving part (an embedded video
  or animation) still gives one page.
- The page image is the per-pixel median of the slide's last stable frames at full resolution, which removes a laser dot that moves between them.
- A slide with an embedded video or animation (moving for at least 8 seconds and a quarter of its time) also keeps up to 3 **key frames**,
  chosen to differ most from each other. They follow the slide in the PDF and are sent with it to the vision call.

### Transcript vocabulary

The speech model gets a prompt with the session's drug codes and author names (from the abstract book) and, for each 3 minute stretch,
the codes, gene names and drug names printed on the slides shown in it. Words found on many slides (footers, logos) and long words in
capitals (headings) are left out. A stretch that still comes out broken (a line mostly in capitals, a word repeated three times) is
recognised again without the slide terms.

### What was said

The speech for a slide is the transcript while the slide was on screen (all its visits), cut at sentence ends using the word time
stamps (a sentence belongs to the slide on screen when it starts, so a sentence begun just before a slide change goes to the new slide),
and extended into a short camera shot right after it. It never runs past its own talk and Q&A, so the chair's thanks and the
introduction of the next speaker stay out of a talk's first and last slides.
The vision call reads the slide and summarises that speech in the same reply ("SPOKEN"), so the summary can refer to what the slide shows.
"What was said" keeps every fact the speaker added beyond the slide: each number, sample size, dose, comparison, drug, trial, reason,
caveat and opinion, spelled as the slide spells it. It adds nothing from the model's own knowledge (no background, no explanation, no
naming of what a misheard word means unless the slide prints it) and keeps the speaker's qualifiers ("early", "may", "needs validation").
The executive summary and key takeaways follow the same rule: results with their context, as strongly as the speaker put them, and
facts only the abstract gives are introduced as such.

- **Dense slides** (over 180 OCR words) are sent enlarged (2576 px) so their small print can be read. The numbers the OCR text holds
  that the reading lacks are listed in the cache (`ocr_numbers_missing`) for checking; they are mostly axis ticks and OCR misreads.
- **Plain slides** (under 40 words, a plain background: disclosures, section slides) are read by the summary model.
- The instructions are sent as a cached system prompt, so they are paid for in full once per session.
It leaves out what repeats on every slide (conference banner, society logos, slide numbers), and gives disclosure and acknowledgement
slides one summarising line instead of the full list of companies or names.
Speech before a talk's first slide is summarised as its **Introduction**, and the Q&A part after it as its **Q&A**. These text summaries
(and the moderation and panel summaries) use the smaller summary model (`SUMMARY_MODEL`, Haiku by default) and get the chairs' and speakers'
names from the talk segmentation, so that names the transcript mishears are spelled right. The Q&A, panel and moderation text is
labelled by voice (each sentence's speaker matched to the presenters' voice prints, the chair, or "another speaker"), so the Q&A comes as
question and answer pairs with who asked and who answered. A long Q&A or panel is sent in parts split between speaker turns, and a
part whose reply comes back cut off is done again in halves, so no answer is lost. The summary model is called without extended
thinking: its tasks need none, and on long talks the thinking used up the reply limit. A slide shown while the chair speaks (a session
agenda, a sponsor slide) is listed in the session overview, not in a talk.

### Abstract book

The abstract book is parsed once (cached as `output_videos/abstract_index.json`) using the PDF's fonts: bold header, kind, title; plain
authors; italic affiliations. The session in each video's file name is matched to the book's session headings ("Plenary Session 3 ..."
to "Plenary Session 3: Proffered Papers: Clinical Trials"). For ENA 2026 the book holds the proffered papers and late-breaking abstracts
of Plenary Sessions 1, 2, 3, 6 and 7. Workshops, lectures and invited talks have no abstract in the book: those talks are named from their
title slide and the chair's introduction alone, and their notes say `abstract_number: none`. For those talks the speaker, affiliation,
title and co-authors are read from the title slide reading by the summary model.

### Quality

Each talk note records two checks in its front matter (also columns in the session overview), kept apart so that a weak transcript is
not blamed on the note:

- **`note_completeness`**: the talk's key points (findings, numbers, arguments, examples, recommendations, conclusions) are listed
  once from the transcript alone, so that completeness measures what the note leaves out of what was said and not what the note
  happens to cover. The list is cached per talk. The check then says for each point whether the note or the sources give it.
  Misheard words are judged by meaning ("CTA4" is CTLA-4), slide text the speaker never talked about is not counted, and it works for
  a talk on any subject.
- **`unsupported_statements`**: the check is given what was written from the speech (introduction, what was said, Q&A, summary,
  takeaways) apart from its sources (the slide readings and the abstract), which are not checked. For each doubtful statement it
  first writes what the transcript and the sources say about it, then judges it: supported (not counted), not said, stronger than
  said (a dropped hedge, a subgroup made the whole, a question made a conclusion) or different. A number printed on a slide supports
  a statement even when the speaker did not say it aloud.
- **Check model and repeatability**: the check runs on the larger model (`CHECK_MODEL`, Sonnet by default). The models accept no
  temperature 0, so two checks of the same text differ a little. In a test with six planted errors (changed numbers, dropped hedges,
  an invented sentence) in each of three notes, the larger model found 4, 4 and 6 of them in every run, with 0 to 2 findings on the
  unchanged notes; the smaller model found 3 to 4, 0 and 2 to 3, and its runs disagreed with each other. The smaller model
  (`CHECK_MODEL=<haiku id>`) therefore runs three times and a finding counts only if at least two runs make it; set `CHECK_RUNS` to
  change the number of runs.
- **Correction**: when the check finds unsupported statements, the summary model is given them with their evidence (what the
  transcript and the sources say) and proposes the smallest edits that make the note say only that, as strongly as it was said: a
  dropped qualifier put back, a generalisation narrowed, an added explanation removed, a number corrected. The check quotes claims
  loosely, so each finding is given the note's own sentence it is about (the sentence sharing the most words with the claim) to copy
  from. An edit is applied only where its text occurs exactly once in the note. The edited note is then checked again, and each
  edit is judged by that recheck: an edit whose new text the recheck still flags is dropped (that statement stays as written), the
  others are kept. Findings the recheck makes in text no edit touched are not held against the edits, because the check finds a
  somewhat different set each time; they go to the next round. A round is dropped as a whole if the note lost completeness (beyond one
  key point, which is within the model's own noise). This runs for up to two rounds (`CORRECTION_ROUNDS`). `unsupported_statements` is the count after this step, and `corrected_statements` the number of
  edits kept. In a test with three planted errors in a summary, all three were found and corrected, with completeness unchanged.
- The missed points and the unsupported statements, each with what was said instead, the first check and the edits are listed in
  `quality.json` in the work cache. The check reads the whole talk with the larger model, so check and correction cost roughly
  25 to 50 cents per talk (about 2 cents with the smaller model).
- **`transcript_confidence`**: the speech recogniser's mean confidence in the words of the talk (0 to 1). A low value means poor audio,
  a strong accent or crosstalk.

## Finding the talks

The talks are found automatically in three steps:

1. One model call reads the slide list, the no-slide stretches, the transcript (in 30 second lines) and the session's abstracts, and
   splits the session into moderation, talk, Q&A and panel parts.
2. A second call looks at the transcript's own lines around every change of part and moves each boundary to the line where the new
   speaker starts: a talk begins with the presenter's first words, and the chair's thanks and introduction of the next speaker become a
   short moderation part of their own. A title slide that goes up while the chair is still speaking opens the talk.
3. The presenter's voice checks each talk start. A local speaker model (WeSpeaker ResNet34, run on the CPU) makes a voice print of every
   transcript line. The presenter's print is taken from the middle of the talk, the chair's from the moderation parts. The talk then
   starts where the presenter's voice begins and holds, even when the title slide is not up yet or the chair and the presenter share one
   transcript line (the line is then read in half-second windows). Voice prints are cached as `voices.npy`; this step adds 3 to 5
   minutes of CPU time per session.

### Checks on the split

The split into talks is the model's reading of the video and no later step corrects it, so the pipeline lists what looks wrong: in the
log, in the session overview (section "To check in the split of this session") and as a count in `processing_log.txt`. It reports a
talk shorter than 4 minutes, a talk without slides (or with fewer than 3 in 10 minutes or more), a talk with almost no speech (under 40
words a minute), a talk whose speaker was not identified, two talks with the same speaker, a slide that stays on screen across the
boundary of two talks, a session in which no talk was found, and a number of talks that differs from the abstracts the book lists for
the session (naming the abstract that no talk matched). The limits are class constants (`MIN_TALK_SECONDS`, `FEW_SLIDES`,
`MIN_WORDS_PER_MINUTE`).

## Privacy and cost

- Speech recognition and the voice prints run locally; the audio never leaves the machine. The speech model and the speaker model are
  downloaded once from Hugging Face on first use.
- The model service receives the slide images, the transcript text and the abstracts: roughly one call per slide plus a few per talk.

## Known Limitations

- The language is detected from five stretches of the recording. A talk in which the language changes (a talk with a long passage in a
  second language) is transcribed in the language detected; give `--language` to force one. The notes are always written in English;
  a German test talk came out as an English summary, though the prompts do not demand it.
- The transcript is automatic: names and drug codes may be misspelled. The vision reading uses the slide's spelling, and the abstract
  vocabulary helps, but "What was said" can still carry a misheard word.
- Text under an inset that overlaps the slide cannot be recovered.
- A slide whose content changes completely within one build (rather than adding to it) counts as a new slide.
- Slides that look very much alike (a series of the same chart with only a few values changed) may be merged into one page when their
  edges agree to over 92% and under 30% of the old ink changed.
- Talk boundaries depend on the model reading the transcript and on the presenter's voice check.
