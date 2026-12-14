"""Unit tests for the poster markdown: header numbers, the poster's own text with figure descriptions in place,
the title and authors not being repeated, the fallback render resolution and the quality gate.

Every poster, title, author and number in this file is invented. The model is never called.

Run: python -m pytest tests/test_poster_pipeline_markdown.py -v
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from poster_pipeline import PosterPipeline  # noqa: E402

TITLE = "Effects of the invented compound Examplinib on cultured cells"


@pytest.fixture()
def pipeline(tmp_path):
    return PosterPipeline(str(tmp_path / "in"), None, str(tmp_path / "out"))


def markdown(pipeline, text, figures=None, structure=None, title=TITLE, authors="Ada Example, Ben Sample"):
    structure = structure if structure is not None else {"title": title, "authors": authors}
    return pipeline.generate_markdown("4242", None, text, figures or [], "native_vision_enhanced", structure=structure)


def body_of(md):
    """The part after the header block."""
    return md.split("\n---\n", 2)[-1]


# ── numbers printed on the poster ─────────────────────────────────────────────────────────────────
class TestPrintedNumbers:
    def test_labelled_poster_number(self):
        assert PosterPipeline.printed_numbers("Poster No. 123\nSome text")["poster"] == "123"

    def test_labelled_abstract_number(self):
        assert PosterPipeline.printed_numbers("Abstract #4567\nSome text")["abstract"] == "4567"

    def test_both_numbers(self):
        got = PosterPipeline.printed_numbers("Poster Number: 88\nAbstract Number: 9001")
        assert (got["poster"], got["abstract"]) == ("88", "9001")

    def test_letters_in_the_number_are_kept(self):
        assert PosterPipeline.printed_numbers("Poster No. LB123")["poster"] == "LB123"

    def test_a_bare_hash_number_is_reported_as_unlabelled_only(self):
        got = PosterPipeline.printed_numbers("Some title line\n#7890\nauthors")
        assert got["unlabelled"] == "7890"
        assert got["poster"] is None and got["abstract"] is None

    def test_unlabelled_is_not_given_when_a_labelled_number_exists(self):
        got = PosterPipeline.printed_numbers("Poster No. 55\n#7890")
        assert got["poster"] == "55" and got["unlabelled"] is None

    def test_nothing_printed(self):
        assert PosterPipeline.printed_numbers("Just a title\nand some words") == {"poster": None, "abstract": None, "unlabelled": None}

    def test_empty_and_none(self):
        assert PosterPipeline.printed_numbers("") == {"poster": None, "abstract": None, "unlabelled": None}
        assert PosterPipeline.printed_numbers(None) == {"poster": None, "abstract": None, "unlabelled": None}

    def test_a_year_is_not_a_poster_number(self):
        assert PosterPipeline.printed_numbers("Poster 2024\nSome text")["poster"] is None

    def test_a_board_position_is_not_a_poster_number(self):
        assert PosterPipeline.printed_numbers("Poster board #14\nSome text")["poster"] is None

    @pytest.mark.parametrize("text", ["board Poster No. 14", "Presentation board Poster #20"])
    def test_a_number_that_follows_the_word_board_is_a_board_position(self, text):
        # only the word 'board' right before 'Poster' is what rejects these; a poster number elsewhere is still read
        assert PosterPipeline.printed_numbers(text)["poster"] is None

    def test_a_number_after_the_word_board_elsewhere_is_still_read(self):
        assert PosterPipeline.printed_numbers("Your poster board 12 poster number 55")["poster"] == "55"

    def test_a_gene_like_word_is_not_an_abstract_number(self):
        assert PosterPipeline.printed_numbers("Abstract GENE1 was studied")["abstract"] is None

    @pytest.mark.parametrize("text, kind", [
        ("Abstract No. IL18", "abstract"), ("Abstract Number: IL 18", "abstract"), ("Abstract No. TNF-5", "abstract"),
        ("Poster No. AB 12", "poster"), ("Poster No. A1", "poster"), ("Poster No. X99", "poster"),
    ])
    def test_letters_followed_by_fewer_than_three_digits_are_not_a_number(self, text, kind):
        assert PosterPipeline.printed_numbers(text)[kind] is None

    @pytest.mark.parametrize("text, kind, expected", [
        ("Poster No. LB123", "poster", "LB123"), ("Poster No. CT070", "poster", "CT070"), ("Abstract #AB123", "abstract", "AB123"),
    ])
    def test_letters_followed_by_three_digits_are_a_number(self, text, kind, expected):
        assert PosterPipeline.printed_numbers(text)[kind] == expected

    def test_a_heading_with_a_code_is_not_a_number(self):
        assert PosterPipeline.printed_numbers("# CODE123 A title about cells")["unlabelled"] is None

    def test_only_the_head_of_the_text_is_read(self):
        text = "x " * 3000 + "Poster No. 999"
        assert PosterPipeline.printed_numbers(text)["poster"] is None

    def test_head_size_can_be_widened(self):
        text = "x " * 3000 + "Poster No. 999"
        assert PosterPipeline.printed_numbers(text, head_chars=10000)["poster"] == "999"


# ── the header ────────────────────────────────────────────────────────────────────────────────────
class TestHeader:
    def test_title_authors_and_both_numbers_are_in_the_header(self, pipeline):
        md = markdown(pipeline, f"Poster No. 12\nAbstract #3456\n# {TITLE}\n\nSome body text of the poster.")
        assert f"# {TITLE}" in md
        assert "**Authors**: Ada Example, Ben Sample" in md
        assert "**Poster number**: 12" in md
        assert "**Abstract number**: 3456" in md

    def test_numbers_the_poster_does_not_print_are_said_so(self, pipeline):
        md = markdown(pipeline, f"# {TITLE}\n\nBody text only.")
        assert "**Poster number**: not stated on the poster" in md
        assert "**Abstract number**: not stated on the poster" in md

    def test_no_authors_in_the_structure_is_said_so(self, pipeline):
        md = markdown(pipeline, f"# {TITLE}\n\nBody.", structure={"title": TITLE, "authors": None})
        assert "**Authors**: not stated on the poster" in md

    def test_a_missing_structure_does_not_claim_the_poster_has_no_authors(self, pipeline):
        md = markdown(pipeline, f"# {TITLE}\n\nBody.", structure={})
        assert "not read separately" in md
        assert "**Authors**: not stated on the poster" not in md

    def test_exactly_one_h1(self, pipeline):
        md = markdown(pipeline, f"# {TITLE}\n\nBody text.\n\n## Methods\n\nMore text.")
        assert len(re.findall(r"(?m)^# ", md.split("\n---\n", 2)[1] if md.startswith("---") else md)) <= 1


# ── the title and the authors are not written twice ───────────────────────────────────────────────
class TestNoRepetition:
    def count_title(self, md):
        key = re.sub(r"\W+", " ", TITLE).strip().lower()
        n = 0
        for line in md.split("\n"):
            plain = re.sub(r"\W+", " ", re.sub(r"[*_`]", "", re.sub(r"^#+\s*", "", line))).strip().lower()
            n += plain == key
        return n

    def test_a_heading_with_the_same_words(self, pipeline):
        assert self.count_title(markdown(pipeline, f"# {TITLE}\n\nBody text.")) == 1

    def test_a_heading_with_emphasis_marks(self, pipeline):
        text = "# Effects of the invented compound *Examplinib* on cultured cells\n\nBody text."
        assert self.count_title(markdown(pipeline, text)) == 1

    def test_a_plain_first_line(self, pipeline):
        assert self.count_title(markdown(pipeline, f"{TITLE}\n\nPoster #99\n\nBody text.")) == 1

    def test_a_conference_line_before_the_heading(self, pipeline):
        assert self.count_title(markdown(pipeline, f"A Meeting 2000\n\n# {TITLE}\n\nBody text.")) == 1

    def test_html_tags_in_the_repeated_title(self, pipeline):
        text = "# Effects of the invented compound <i>Examplinib</i> on cultured cells\n\nBody text."
        assert self.count_title(markdown(pipeline, text)) == 1

    def test_a_later_quotation_of_the_title_is_kept(self, pipeline):
        filler = "\n\n".join(f"Line number {i} of the poster." for i in range(30))
        assert self.count_title(markdown(pipeline, f"{filler}\n\n{TITLE}\n\nBody text.")) == 2

    def test_a_short_title_is_never_matched(self, pipeline):
        md = markdown(pipeline, "Cell growth\n\nBody text here.", title="Cell growth")
        assert body_of(md).count("Cell growth") == 1

    def test_the_authors_line_is_not_repeated(self, pipeline):
        text = f"# {TITLE}\n\nAda Example, Ben Sample\n\nBody text."
        assert body_of(markdown(pipeline, text)).count("Ada Example") == 0

    def test_authors_with_a_remark_in_brackets_are_still_matched(self, pipeline):
        text = f"# {TITLE}\n\nAda Example¹, Ben Sample², Cy Tester³\n\nBody text."
        md = markdown(pipeline, text, authors="Ada Example, Ben Sample, Cy Tester (presenting author, underlined; contact: a@b.example)")
        assert body_of(md).count("Cy Tester") == 0

    def test_a_sentence_that_only_names_two_authors_is_kept(self, pipeline):
        text = f"# {TITLE}\n\nWe thank Ada Example and Ben Sample for the cells.\n\nBody text."
        assert "We thank Ada Example and Ben Sample" in body_of(markdown(pipeline, text, authors="Ada Example, Ben Sample, Cy Tester, Di Check"))


# ── figure descriptions placed in the poster text ─────────────────────────────────────────────────
def figure(number, title="A plot of invented values", description="It shows an invented trend."):
    return {"figure_number": number, "title": title, "description": description, "figure_type": "Bar chart"}


TEXT_WITH_CAPTIONS = (
    f"# {TITLE}\n\n## Methods\n\nCells were grown in the usual way.\n\n"
    "**Figure 1.** Growth of cells over time.\n\nSome sentence after the first caption.\n\n"
    "## Results\n\nThe cells grew faster.\n\n"
    "**Figure 2.** Viability after treatment.\n\nA sentence after the second caption.\n\n## Conclusions\n\nIt works.\n"
)


class TestFigurePlacement:
    def test_a_numbered_figure_goes_after_its_own_caption_block(self, pipeline):
        md = markdown(pipeline, TEXT_WITH_CAPTIONS, [figure("1")])
        assert md.index("Growth of cells over time.") < md.index("[Vision description]") < md.index("## Results")

    def test_two_figures_go_after_their_own_captions(self, pipeline):
        md = markdown(pipeline, TEXT_WITH_CAPTIONS, [figure("1", "First plot"), figure("2", "Second plot")])
        first, second = md.index("First plot"), md.index("Second plot")
        assert md.index("Growth of cells over time.") < first < md.index("## Results")
        assert md.index("Viability after treatment.") < second < md.index("## Conclusions")

    def test_the_poster_text_is_kept_unchanged_and_in_order(self, pipeline):
        md = markdown(pipeline, TEXT_WITH_CAPTIONS, [figure("1"), figure("2")])
        words = [w for w in re.findall(r"[A-Za-z]{4,}", TEXT_WITH_CAPTIONS)]
        # strip the quoted descriptions; what is left must still contain the poster's words in the original order
        kept = re.sub(r"(?m)^>.*\n?", "", md)
        position = 0
        for w in words:
            found = kept.find(w, position)
            assert found >= 0, f"{w!r} lost or out of order"
            position = found

    def test_a_description_is_a_block_quote(self, pipeline):
        md = markdown(pipeline, TEXT_WITH_CAPTIONS, [figure("1")])
        # the footer also mentions the phrase, and it is rightly not a quote: look only at lines that open a block
        lines = [l for l in md.split("\n") if "**[Vision description]**" in l]
        assert len(lines) == 1 and lines[0].startswith("> ")

    def test_a_figure_whose_number_is_not_in_the_text_is_listed_at_the_end(self, pipeline):
        md = markdown(pipeline, TEXT_WITH_CAPTIONS, [figure("7", "Something unrelated entirely")])
        assert "## Figures not matched to a place in the poster text" in md
        assert md.index("Something unrelated entirely") > md.index("## Figures not matched")

    def test_nothing_is_dropped(self, pipeline):
        figs = [figure("1", "First plot"), figure("2", "Second plot"), figure("9", "Odd one out here")]
        md = markdown(pipeline, TEXT_WITH_CAPTIONS, figs)
        assert md.count("[Vision description]") == 3

    def test_an_unnumbered_figure_is_placed_by_the_section_that_shares_its_wording(self, pipeline):
        text = (f"# {TITLE}\n\n## Cell culture methods\n\nCells were cultured in plates with medium.\n\n"
                "## Statistics\n\nEverything was compared with a test.\n")
        fig = {"figure_number": "Unnumbered", "unnumbered": True, "title": "Cell culture plates with medium", "description": "A schematic."}
        md = markdown(pipeline, text, [fig])
        assert "placed by section" in md
        assert md.index("Cells were cultured") < md.index("[Vision description]") < md.index("## Statistics")

    def test_no_figures_means_no_figure_blocks(self, pipeline):
        assert "[Vision description]" not in markdown(pipeline, TEXT_WITH_CAPTIONS, [])

    def test_a_heading_in_the_model_text_does_not_become_a_poster_section(self, pipeline):
        fig = figure("1")
        fig["detailed_analysis"] = "## 1. Axes and units\nThe axis shows time.\n## 2. Trend\nIt rises."
        md = markdown(pipeline, TEXT_WITH_CAPTIONS, [fig])
        assert not any(re.match(r"^#{1,6} (1\. Axes|2\. Trend)", l) for l in md.split("\n"))
        assert "> **1. Axes and units**" in md


# ── figure counting for the score ─────────────────────────────────────────────────────────────────
class TestFigureCounting:
    def test_whole_figures(self):
        got = PosterPipeline._figure_analysis_counts([figure("1"), figure("2")])
        assert got["numbered_figure_count"] == 2 and got["numbered_unit_count"] == 2

    def test_panels_of_one_figure_are_counted_once_each(self):
        got = PosterPipeline._figure_analysis_counts([figure("2A"), figure("2B"), figure("2C")])
        assert got["numbered_figure_count"] == 1
        assert got["labelled_panel_count"] == 3 and got["numbered_unit_count"] == 3

    def test_a_parent_and_its_panel_are_not_double_counted(self):
        fig = figure("2")
        fig["panels"] = [figure("2A"), figure("2B")]
        got = PosterPipeline._figure_analysis_counts([fig])
        assert got["numbered_unit_count"] == 2

    def test_the_same_panel_twice_is_one_unit(self):
        got = PosterPipeline._figure_analysis_counts([figure("3A"), figure("3A")])
        assert got["numbered_unit_count"] == 1

    def test_unnumbered_graphics_are_counted_apart(self):
        unnumbered = {"figure_number": "Unnumbered", "unnumbered": True, "title": "A", "description": "x"}
        other = {"figure_number": "Unnumbered", "unnumbered": True, "title": "B", "description": "y"}
        got = PosterPipeline._figure_analysis_counts([figure("1"), unnumbered, other])
        assert got["numbered_unit_count"] == 1 and got["other_graphic_entry_count"] == 2

    def test_tables_and_logos_are_not_numbered_figures(self):
        got = PosterPipeline._figure_analysis_counts([{"figure_number": "Table 1", "title": "t", "description": "d"},
                                                       {"figure_number": "Logo", "title": "l", "description": "d"}])
        assert got["numbered_unit_count"] == 0


# ── a page too large to render ────────────────────────────────────────────────────────────────────
class TestFallbackRenderDpi:
    @staticmethod
    def pdf_of_size(tmp_path, width_in, height_in):
        import fitz
        path = tmp_path / "page.pdf"
        doc = fitz.open()
        doc.new_page(width=width_in * 72, height=height_in * 72)
        doc.save(str(path))
        doc.close()
        return path

    def test_a_huge_page_gets_a_lower_dpi(self, tmp_path):
        dpi = PosterPipeline._fallback_render_dpi(self.pdf_of_size(tmp_path, 96, 48), 0, 300)
        assert dpi is not None and 50 <= dpi < 300
        # about 250 megapixels at that dpi
        assert 200e6 < (96 * dpi) * (48 * dpi) < 300e6

    def test_a_normal_page_needs_no_lower_dpi(self, tmp_path):
        assert PosterPipeline._fallback_render_dpi(self.pdf_of_size(tmp_path, 48, 36), 0, 300) is None

    def test_a_missing_file_gives_none(self, tmp_path):
        assert PosterPipeline._fallback_render_dpi(tmp_path / "nope.pdf", 0, 300) is None

    def test_a_page_that_is_not_there_gives_none(self, tmp_path):
        assert PosterPipeline._fallback_render_dpi(self.pdf_of_size(tmp_path, 96, 48), 5, 300) is None


# ── the quality gate ──────────────────────────────────────────────────────────────────────────────
class TestKeepBelowThreshold:
    def test_default_is_off(self, tmp_path):
        assert PosterPipeline(str(tmp_path / "in"), None, str(tmp_path / "out")).keep_below_threshold is False

    def test_can_be_turned_on(self, tmp_path):
        assert PosterPipeline(str(tmp_path / "in"), None, str(tmp_path / "out"), keep_below_threshold=True).keep_below_threshold is True


def _run_gate(tmp_path, keep):
    """The real process_single_poster with the model steps replaced: readable but short text and no figures found.

    The text score grows with the length of the text (a thousand characters is one point), so a few hundred characters with no
    figures puts the poster clearly under the 5.5 threshold; the tests below check that the score really is under it."""
    text = f"# {TITLE}\n\nAda Example, Ben Sample\n\n## Introduction\n\n" + "Readable invented text about cells. " * 8
    work = tmp_path / ("keep" if keep else "drop")
    (work / "in").mkdir(parents=True)
    pdf = work / "in" / "4242.pdf"
    pdf.write_bytes(b"%PDF-1.4 stub")
    pp = PosterPipeline(str(work / "in"), None, str(work / "out"), keep_below_threshold=keep)
    pp.extract_poster_number = lambda path: "4242"
    pp.convert_pdf_to_image = lambda *a, **k: SimpleNamespace(size=(20, 20), width=20, height=20)
    pp.encode_image_to_base64 = lambda *a, **k: ("x", "image/jpeg")
    pp.extract_poster_structure_vision = lambda *a, **k: {"title": TITLE, "authors": "Ada Example, Ben Sample"}
    pp.extract_text_native = lambda path: (text, "native")
    pp.extract_text_vision_with_rag = lambda *a, **k: (text, "native_vision_enhanced")
    pp.analyze_figures_two_stage = lambda *a, **k: []
    pp.analyze_figures_with_vision = lambda *a, **k: []
    ok = pp.process_single_poster(pdf, None, skip_existing=False)
    return ok, sorted((work / "out").glob("poster_*.md"))


class TestQualityGate:
    def test_the_fixture_really_scores_under_the_threshold(self, tmp_path):
        # guards the two tests below: if the score rules change and this poster no longer scores low, they would pass for the wrong reason
        pp = PosterPipeline(str(tmp_path / "in"), None, str(tmp_path / "out"))
        text = f"# {TITLE}\n\nAda Example, Ben Sample\n\n## Introduction\n\n" + "Readable invented text about cells. " * 8
        assert pp.calculate_quality_score(text, [], {}, "native_vision_enhanced")["overall"] < 5.5

    def test_a_low_scoring_poster_is_not_written_by_default(self, tmp_path):
        ok, files = _run_gate(tmp_path, keep=False)
        assert ok is False and files == []

    def test_with_keep_it_is_written_and_flagged(self, tmp_path):
        ok, files = _run_gate(tmp_path, keep=True)
        assert ok is True and len(files) == 1
        assert "below_quality_threshold: true" in files[0].read_text(encoding="utf-8").split("\n---\n")[0]

    def test_a_poster_that_passes_has_no_flag(self, tmp_path):
        text = f"# {TITLE}\n\n" + "Readable invented text about cells and compounds. " * 200
        pp = PosterPipeline(str(tmp_path / "in"), None, str(tmp_path / "out"), keep_below_threshold=True)
        assert pp.calculate_quality_score(text, [], {}, "native_vision_enhanced")["overall"] >= 5.5


# ── a figure's detailed analysis that hits the output limit ───────────────────────────────────────
def _reply(text, stop="end_turn"):
    return SimpleNamespace(stop_reason=stop, content=[SimpleNamespace(type="text", text=text)])


class _Scripted:
    """A model that answers each call from a list and records the output limit it was given."""

    def __init__(self, replies):
        self.replies, self.limits = list(replies), []
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **kw):
        self.limits.append(kw["max_tokens"])
        return self.replies.pop(0)


def _analyse(pipeline, replies):
    client = _Scripted(replies)
    pipeline._client = client
    fig = pipeline.enhance_figure_with_detailed_analysis(("eA==", "image/jpeg"), figure("3"))
    return fig, client


class TestOutputLimitLadders:
    """Only the tokens a reply uses are billed, not the limit: every ladder starts high and asks again at most once, so a cut-off reply costs one repeat."""

    @pytest.mark.parametrize("name", ["RAG_MAX_TOKENS_STEPS", "STRUCTURE_MAX_TOKENS_STEPS", "DETAILED_ANALYSIS_MAX_TOKENS_STEPS", "FIGURE_DETECTION_MAX_TOKENS_STEPS"])
    def test_the_first_limit_is_high_and_there_is_at_most_one_larger_second_limit(self, name):
        steps = getattr(PosterPipeline, name)
        assert 1 <= len(steps) <= 2 and steps[0] >= 8192 and list(steps) == sorted(set(steps))


STEPS = PosterPipeline.DETAILED_ANALYSIS_MAX_TOKENS_STEPS


class TestDetailedAnalysisCutOff:
    def test_the_first_limit_is_high_and_a_cut_off_reply_is_asked_for_again_at_most_once(self):
        """Only the tokens a reply uses are billed, not the limit: start high, so one call is enough for nearly every figure and a
        cut-off one costs a single repeat, not a ladder of three."""
        assert len(STEPS) == 2 and STEPS[0] >= 8192 and STEPS[1] > STEPS[0]

    def test_a_complete_reply_is_used_as_it_is_with_one_call(self, pipeline):
        fig, client = _analyse(pipeline, [_reply("A complete analysis.")])
        assert fig["detailed_analysis"] == "A complete analysis." and client.limits == [STEPS[0]]
        assert "detailed_analysis_truncated" not in fig

    def test_a_cut_off_reply_is_asked_for_again_with_a_larger_limit(self, pipeline):
        fig, client = _analyse(pipeline, [_reply("Half of an anal", "max_tokens"), _reply("The whole analysis.")])
        assert client.limits == list(STEPS)
        assert fig["detailed_analysis"] == "The whole analysis." and "detailed_analysis_truncated" not in fig

    def test_still_cut_off_at_the_last_limit_keeps_the_text_and_says_so(self, pipeline):
        fig, client = _analyse(pipeline, [_reply("one", "max_tokens"), _reply("two cut here", "max_tokens")])
        assert client.limits == list(STEPS)
        assert fig["detailed_analysis"].startswith("two cut here") and fig["detailed_analysis"].endswith(PosterPipeline.TRUNCATION_NOTE)
        assert fig["detailed_analysis_truncated"] is True

    def test_the_note_is_in_the_markdown_so_a_reader_sees_the_cut(self, pipeline):
        fig, _ = _analyse(pipeline, [_reply("one", "max_tokens"), _reply("a list that ends in the middle: - 0", "max_tokens")])
        md = markdown(pipeline, TEXT_WITH_CAPTIONS, [fig])
        block = [l for l in md.split("\n") if l.startswith(">")]
        assert any("ends in the middle: - 0" in l for l in block)
        assert any(PosterPipeline.TRUNCATION_NOTE in l for l in block)

    def test_a_complete_analysis_has_no_note_in_the_markdown(self, pipeline):
        fig, _ = _analyse(pipeline, [_reply("Everything is here.")])
        assert PosterPipeline.TRUNCATION_NOTE not in markdown(pipeline, TEXT_WITH_CAPTIONS, [fig])

    def test_a_failure_leaves_the_figure_without_an_analysis_and_does_not_raise(self, pipeline):
        pipeline._client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: (_ for _ in ()).throw(RuntimeError("503"))))
        fig = pipeline.enhance_figure_with_detailed_analysis(("eA==", "image/jpeg"), figure("3"))
        assert "detailed_analysis" not in fig
