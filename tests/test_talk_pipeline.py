"""Unit tests for talk_pipeline: reading slides, the summary, the header, the markdown layout, the score and the constructor.

The model is replaced by a fake client and every talk is a small PDF generated here, so nothing is read from any collection and
no network call is made. Every title, name and slide text is invented.

Run: python -m pytest tests/test_talk_pipeline.py -v
"""
from __future__ import annotations

import re
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import talk_pipeline as tp  # noqa: E402
from talk_pipeline import TalkPipeline  # noqa: E402


# ── helpers ───────────────────────────────────────────────────────────────────────────────────────
def reply(text, stop="end_turn"):
    return SimpleNamespace(stop_reason=stop, content=[SimpleNamespace(type="text", text=text)])


class FakeClient:
    """A model that answers from a script (a list of replies or exceptions) or from a function."""

    def __init__(self, script=None, fn=None):
        self.script, self.fn, self.calls, self.prompts = list(script or []), fn, 0, []
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **kwargs):
        self.calls += 1
        blocks = kwargs["messages"][0]["content"]
        self.prompts.append(blocks if isinstance(blocks, str) else " ".join(b.get("text", "") for b in blocks if b.get("type") == "text"))
        if self.fn:
            return self.fn(**kwargs)
        item = self.script.pop(0) if self.script else RuntimeError("503")
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    """The retries wait 10, 30 and 90 seconds; the tests record the waits and do not sleep."""
    waits = []
    monkeypatch.setattr(tp.time, "sleep", lambda s: waits.append(s))
    return waits


@pytest.fixture()
def pipeline(tmp_path):
    with mock.patch.object(TalkPipeline, "_init_processing_log", lambda self: None):
        return TalkPipeline(str(tmp_path / "in"), None, output_dir=str(tmp_path / "out"))


def make_pdf(tmp_path, pages=4, name="talk.pdf"):
    import fitz
    path = tmp_path / name
    doc = fitz.open()
    for i in range(pages):
        doc.new_page(width=400, height=300).insert_text((40, 60), f"invented slide {i + 1}")
    doc.save(str(path))
    doc.close()
    return path


SLIDE = "TEXT:\nTitle: A slide\n- a bullet\n\nVISUAL:\nnone\n\nKEY POINT:\nIt makes a point."
SLIDE_WITH_FIGURE = "TEXT:\nTitle: A chart slide\n\nVISUAL:\nA bar chart of invented values.\n\nKEY POINT:\nValues rise."


def slides_of(n, size=5):
    return [{"text": f"MARK-{i} " + "word " * size, "key_point": f"kp {i}", "visual": "", "complete": True, "error": None} for i in range(1, n + 1)]


FILE_INFO = {"talk_number": "06", "session_code": "ED03", "title": "T", "speaker": "J.Doe", "speaker_formatted": "J. Doe", "speaker_last_name": "Doe"}


# ── splitting a reply ─────────────────────────────────────────────────────────────────────────────
class TestSplitSlideReply:
    split = staticmethod(TalkPipeline._split_slide_reply)

    def test_three_parts(self):
        got = self.split(SLIDE_WITH_FIGURE)
        assert got["text"].startswith("Title: A chart slide")
        assert got["visual"] == "A bar chart of invented values."
        assert got["key_point"] == "Values rise."

    def test_none_means_no_visual(self):
        assert self.split(SLIDE)["visual"] == ""

    def test_none_is_recognised_with_punctuation_and_case(self):
        assert self.split("TEXT:\nx\n\nVISUAL:\n  None. \n\nKEY POINT:\nk")["visual"] == ""

    def test_the_parts_may_come_in_any_order(self):
        got = self.split("KEY POINT:\nk\n\nTEXT:\nsome words\n\nVISUAL:\nfig")
        assert (got["text"], got["key_point"], got["visual"]) == ("some words", "k", "fig")

    def test_bold_markers(self):
        got = self.split("**TEXT:**\nbold markers\n**KEY POINT:** inline\n**VISUAL:** none")
        assert (got["text"], got["key_point"], got["visual"]) == ("bold markers", "inline", "")

    def test_a_reply_without_markers_is_taken_as_text(self):
        got = self.split("just words with no markers")
        assert got == {"text": "just words with no markers", "key_point": "", "visual": ""}

    def test_a_marker_word_inside_a_sentence_is_not_a_marker(self):
        got = self.split("TEXT:\nthe word VISUAL: appears mid-line\n\nKEY POINT:\nk\n\nVISUAL:\nnone")
        assert got["text"] == "the word VISUAL: appears mid-line"

    def test_multiline_text_is_kept_whole(self):
        got = self.split("TEXT:\nline one\nline two\nline three\n\nKEY POINT:\nk\n\nVISUAL:\nnone")
        assert got["text"] == "line one\nline two\nline three"


# ── the model call: retries and cut-off replies ───────────────────────────────────────────────────
class TestCall:
    blocks = [{"type": "text", "text": "hi"}]

    def test_success_at_once(self, pipeline, no_waiting):
        pipeline._client = FakeClient([reply("ok")])
        assert pipeline._call(self.blocks, (2048, 4096)) == ("ok", True)
        assert no_waiting == []

    def test_failures_are_retried_after_waits(self, pipeline, no_waiting):
        pipeline._client = FakeClient([RuntimeError("503"), RuntimeError("503"), reply("ok")])
        assert pipeline._call(self.blocks, (2048,)) == ("ok", True)
        assert no_waiting == [10, 30]

    def test_it_gives_up_after_every_retry(self, pipeline, no_waiting):
        pipeline._client = FakeClient([RuntimeError("503")] * 10)
        assert pipeline._call(self.blocks, (2048,)) == ("", False)
        assert no_waiting == [10, 30, 90] and pipeline._client.calls == 4

    def test_a_cut_off_reply_is_retried_with_a_larger_limit(self, pipeline):
        client = FakeClient(fn=None, script=[reply("part", "max_tokens"), reply("whole")])
        limits = []
        original = client.create
        client.create = lambda **kw: (limits.append(kw["max_tokens"]), original(**kw))[1]
        client.messages = SimpleNamespace(create=client.create)
        pipeline._client = client
        assert pipeline._call(self.blocks, (2048, 4096)) == ("whole", True)
        assert limits == [2048, 4096]

    def test_still_cut_off_at_the_last_limit_is_reported_incomplete(self, pipeline):
        pipeline._client = FakeClient([reply("part", "max_tokens"), reply("longer part", "max_tokens")])
        assert pipeline._call(self.blocks, (2048, 4096)) == ("longer part", False)

    def test_a_failure_inside_a_later_step_is_also_retried(self, pipeline):
        pipeline._client = FakeClient([reply("part", "max_tokens"), RuntimeError("503"), reply("whole")])
        assert pipeline._call(self.blocks, (2048, 4096)) == ("whole", True)

    def test_no_client_gives_an_empty_incomplete_result(self, pipeline):
        pipeline._client = None
        with mock.patch.object(pipeline, "get_anthropic_client", return_value=None):
            assert pipeline._call(self.blocks, (2048,)) == ("", False)


# ── reading slides from a PDF ─────────────────────────────────────────────────────────────────────
class TestReadSlides:
    def test_slide_n_is_page_n_even_when_slides_finish_out_of_order(self, pipeline, tmp_path):
        pdf = make_pdf(tmp_path, pages=6)
        pipeline._client = FakeClient(fn=lambda **kw: reply(SLIDE))
        real = pipeline.read_slide

        def slow_first(path, index, ocr=""):
            threading.Event().wait(0.06 * (6 - index))      # later pages finish first
            result = real(path, index, ocr)
            result["text"] = f"PAGE-{index + 1}"
            return result

        pipeline.read_slide = slow_first
        assert [s["text"] for s in pipeline.read_slides(pdf, 6)] == [f"PAGE-{i}" for i in range(1, 7)]

    def test_a_slide_that_cannot_be_read_carries_an_error_and_the_others_still_work(self, pipeline, tmp_path, no_waiting):
        pdf = make_pdf(tmp_path, pages=3)
        pipeline.RETRY_WAITS = ()
        pipeline._client = FakeClient(fn=lambda **kw: reply(SLIDE))
        results = pipeline.read_slides(pdf, 3)
        assert all(r["error"] is None for r in results)
        pipeline._client = FakeClient(fn=lambda **kw: (_ for _ in ()).throw(RuntimeError("503")))
        failed = pipeline.read_slide(pdf, 0)
        assert failed["error"] and failed["complete"] is False and failed["text"] == ""

    def test_the_parts_of_a_reply_reach_the_slide(self, pipeline, tmp_path):
        pdf = make_pdf(tmp_path, pages=1)
        pipeline._client = FakeClient([reply(SLIDE_WITH_FIGURE)])
        got = pipeline.read_slide(pdf, 0)
        assert got["visual"] == "A bar chart of invented values." and got["key_point"] == "Values rise." and got["error"] is None

    def test_each_slide_is_one_call(self, pipeline, tmp_path):
        pdf = make_pdf(tmp_path, pages=5)
        pipeline._client = FakeClient(fn=lambda **kw: reply(SLIDE))
        pipeline.read_slides(pdf, 5)
        assert pipeline._client.calls == 5

    def test_a_slide_is_asked_for_with_a_high_first_limit_and_at_most_one_larger_second_limit(self, pipeline, tmp_path):
        """Only the tokens a reply uses are billed, not the limit: a slide that needs 3000 tokens must not first be cut off at 2048."""
        steps = TalkPipeline.SLIDE_MAX_TOKENS_STEPS
        assert 1 <= len(steps) <= 2 and steps[0] >= 8192 and list(steps) == sorted(set(steps))
        limits = []
        pipeline._client = FakeClient(fn=lambda **kw: (limits.append(kw["max_tokens"]), reply(SLIDE))[1])
        pipeline.read_slide(make_pdf(tmp_path, pages=1), 0)
        assert limits == [steps[0]]

    def test_rendering_a_page_that_does_not_exist_raises(self, pipeline, tmp_path):
        # the page count is taken from the PDF before any slide is read, so this is not reachable in a run; it pins the behaviour
        pdf = make_pdf(tmp_path, pages=1)
        with pytest.raises(Exception):
            pipeline.render_slide(pdf, 9)

    def test_a_page_too_large_for_the_renderer_is_rendered_again_at_half_the_resolution(self, pipeline, tmp_path, monkeypatch):
        pdf = make_pdf(tmp_path, pages=1)
        import fitz
        seen = []
        real = fitz.Page.get_pixmap

        def fussy(self, matrix=None, **kw):
            seen.append(round(matrix.a * 72))
            if len(seen) == 1:
                raise RuntimeError("Overly large image")
            return real(self, matrix=matrix, **kw)

        monkeypatch.setattr(fitz.Page, "get_pixmap", fussy)
        assert pipeline.render_slide(pdf, 0) is not None
        assert seen == [TalkPipeline.RENDER_DPI, TalkPipeline.RENDER_DPI // 2]

    def test_a_page_that_cannot_be_rendered_at_all_gives_none_and_an_error_slide(self, pipeline, tmp_path, monkeypatch):
        pdf = make_pdf(tmp_path, pages=1)
        import fitz
        monkeypatch.setattr(fitz.Page, "get_pixmap", lambda self, **kw: (_ for _ in ()).throw(RuntimeError("no")))
        assert pipeline.render_slide(pdf, 0) is None
        pipeline._client = FakeClient([reply(SLIDE)])
        assert pipeline.read_slide(pdf, 0)["error"] == "the page could not be rendered"

    def test_the_slide_prompt_asks_for_every_printed_number_and_forbids_describing_the_layout(self):
        prompt = TalkPipeline.SLIDE_PROMPT
        assert "axis tick values" in prompt and "sample sizes" in prompt
        assert "do not write sentences about the layout" in prompt
        assert "[hidden]" in prompt


# ── trimming the frame around a slide ─────────────────────────────────────────────────────────────
class TestTrimMargins:
    @staticmethod
    def framed(frame=(0, 0, 0), size=(800, 450), inner=(100, 60, 700, 390), fill=(230, 230, 240)):
        from PIL import Image, ImageDraw
        img = Image.new("RGB", size, frame)
        draw = ImageDraw.Draw(img)
        draw.rectangle(inner, fill=fill)
        draw.rectangle((inner[0] + 40, inner[1] + 40, inner[0] + 200, inner[1] + 80), fill=(20, 40, 160))     # something on the slide
        return img

    def test_a_black_frame_is_cut_away(self):
        img = self.framed()
        out = TalkPipeline.trim_margins(img)
        assert out.size[0] < img.size[0] and out.size[1] < img.size[1]
        assert out.size[0] >= 600 and out.size[1] >= 330           # the slide itself is kept

    def test_a_white_margin_is_cut_away(self):
        img = self.framed(frame=(255, 255, 255), fill=(30, 30, 60))
        out = TalkPipeline.trim_margins(img)
        assert out.size[0] < img.size[0]

    def test_a_slide_that_fills_the_page_is_left_alone(self):
        from PIL import Image
        img = Image.new("RGB", (800, 450), (30, 90, 160))
        assert TalkPipeline.trim_margins(img).size == img.size

    def test_a_blank_page_is_left_alone(self):
        from PIL import Image
        for colour in ("white", "black"):
            img = Image.new("RGB", (800, 450), colour)
            assert TalkPipeline.trim_margins(img).size == img.size

    def test_a_small_margin_is_not_worth_cutting(self):
        img = self.framed(size=(800, 450), inner=(10, 8, 790, 442))
        assert TalkPipeline.trim_margins(img).size == img.size

    def test_text_near_the_corner_is_not_lost(self):
        from PIL import Image
        img = Image.new("RGB", (800, 450), "white")
        img.paste(Image.new("RGB", (60, 20), "black"), (4, 4))
        out = TalkPipeline.trim_margins(img)
        assert out.size[0] >= 60 and out.size[1] >= 20

    def test_it_never_cuts_to_a_sliver(self):
        from PIL import Image
        img = Image.new("RGB", (800, 450), "black")
        img.paste(Image.new("RGB", (20, 10), "white"), (400, 200))      # a tiny bright dot on a black page
        assert TalkPipeline.trim_margins(img).size == img.size

    def test_a_result_is_always_an_image_even_for_an_unreadable_input(self):
        assert TalkPipeline.trim_margins("not an image") == "not an image"

    def test_a_small_border_is_kept_around_what_is_on_the_slide(self):
        # the lit area is exactly 600 x 330 pixels; the crop keeps 1% of the longest side (8 pixels) on every side of it
        out = TalkPipeline.trim_margins(self.framed(size=(800, 450), inner=(100, 60, 699, 389)))
        assert out.size == (600 + 16, 330 + 16)

    def test_the_slide_is_trimmed_before_it_is_encoded(self, pipeline):
        import base64
        from io import BytesIO
        from PIL import Image
        framed = self.framed(size=(1200, 700), inner=(150, 90, 1049, 609))
        data, _ = pipeline._encode_slide(framed)
        decoded = Image.open(BytesIO(base64.b64decode(data)))
        assert decoded.size[0] < 1200 and decoded.size[1] < 700

    def test_the_encoded_slide_is_at_most_the_maximum_size(self, pipeline):
        from PIL import Image
        big = Image.new("RGB", (4000, 2250), (200, 200, 200))
        data, media = pipeline._encode_slide(big)
        import base64
        from io import BytesIO
        decoded = Image.open(BytesIO(base64.b64decode(data)))
        assert media == "image/jpeg" and max(decoded.size) <= TalkPipeline.MAX_IMAGE_DIMENSION


# ── the header ────────────────────────────────────────────────────────────────────────────────────
class TestReadHeader:
    def test_title_and_speaker_are_read(self, pipeline, tmp_path):
        pdf = make_pdf(tmp_path, pages=10)
        pipeline._client = FakeClient([reply('{"title": "A talk", "speakers": "Jane Doe", "authors": null, "affiliations": "Example Institute", "event": "A Meeting"}')])
        header = pipeline.read_header(pdf, 10)
        assert header == {"title": "A talk", "speakers": "Jane Doe", "authors": None, "affiliations": "Example Institute", "event": "A Meeting"}
        assert pipeline._client.calls == 1

    def test_the_header_call_gets_the_first_three_slides(self, pipeline, tmp_path):
        pdf = make_pdf(tmp_path, pages=10)
        seen = []

        def fn(**kw):
            seen.append(sum(1 for b in kw["messages"][0]["content"] if b.get("type") == "image"))
            return reply('{"title": "T", "speakers": "S", "authors": null, "affiliations": null, "event": null}')

        pipeline._client = FakeClient(fn=fn)
        pipeline.read_header(pdf, 10)
        assert seen == [3]

    def test_a_short_talk_uses_all_its_slides(self, pipeline, tmp_path):
        pdf = make_pdf(tmp_path, pages=2)
        seen = []
        pipeline._client = FakeClient(fn=lambda **kw: (seen.append(sum(1 for b in kw["messages"][0]["content"] if b.get("type") == "image")),
                                                         reply('{"title": "T", "speakers": "S"}'))[1])
        pipeline.read_header(pdf, 2)
        assert seen == [2]

    def test_when_neither_speaker_nor_authors_are_found_it_looks_at_more_slides(self, pipeline, tmp_path):
        pdf = make_pdf(tmp_path, pages=12)
        counts = []

        def fn(**kw):
            counts.append(sum(1 for b in kw["messages"][0]["content"] if b.get("type") == "image"))
            return reply('{"title": "T", "speakers": null, "authors": null}' if len(counts) == 1 else '{"title": "T", "speakers": "Late Speaker"}')

        pipeline._client = FakeClient(fn=fn)
        header = pipeline.read_header(pdf, 12)
        assert counts == [3, 8] and header["speakers"] == "Late Speaker"

    def test_authors_alone_are_enough_not_to_look_further(self, pipeline, tmp_path):
        pdf = make_pdf(tmp_path, pages=12)
        pipeline._client = FakeClient([reply('{"title": "T", "speakers": null, "authors": "A One, B Two"}')])
        header = pipeline.read_header(pdf, 12)
        assert pipeline._client.calls == 1 and header["authors"] == "A One, B Two" and header["speakers"] is None

    def test_a_reply_that_is_not_json_gives_an_empty_header(self, pipeline, tmp_path):
        pdf = make_pdf(tmp_path, pages=2)
        pipeline._client = FakeClient([reply("sorry, no idea"), reply("still no idea")])
        header = pipeline.read_header(pdf, 2)
        assert not header.get("title") and not header.get("speakers")

    def test_null_strings_are_not_kept(self, pipeline, tmp_path):
        pdf = make_pdf(tmp_path, pages=2)
        pipeline._client = FakeClient([reply('{"title": "T", "speakers": "null", "authors": "", "affiliations": null, "event": null}')])
        header = pipeline.read_header(pdf, 2)
        assert header["speakers"] is None and header["authors"] is None

    def test_the_prompt_does_not_let_a_list_of_authors_choose_a_speaker(self):
        assert "does not say which of them presents" in TalkPipeline.HEADER_PROMPT


# ── the markdown ──────────────────────────────────────────────────────────────────────────────────
HEADER = {"title": "A real title", "speakers": "Jane Doe", "authors": None, "affiliations": "Example Institute", "event": "A Meeting 2000"}
SLIDES = [
    {"text": "# Big title\n- a bullet", "key_point": "It says A.", "visual": "A drawing\n## Fig\nA plot of X.", "complete": True, "error": None},
    {"text": "", "key_point": "", "visual": "", "complete": False, "error": "the model returned nothing for this slide"},
    {"text": "cut off here", "key_point": "k", "visual": "", "complete": False, "error": None},
    {"text": "plain", "key_point": "", "visual": "", "complete": True, "error": None},
]


def md_of(pipeline, header=HEADER, slides=SLIDES, abstract=None, summary="The executive summary.", takeaways="- one\n- two", name="06_ED03_J.Doe_Talk.pdf"):
    score = pipeline.calculate_quality_score("x" * 2000, summary, takeaways, len(slides), 0, abstract is not None, slides=slides)
    return pipeline.generate_markdown(FILE_INFO, abstract, slides, summary, takeaways, len(slides), score, header, name)


class TestMarkdownLayout:
    def test_one_h1_and_it_is_the_title_read_from_the_slides(self, pipeline):
        md = md_of(pipeline)
        assert [l for l in md.split("\n") if l.startswith("# ")] == ["# A real title"]

    def test_the_header_lines(self, pipeline):
        md = md_of(pipeline)
        for line in ("**Speaker(s)**: Jane Doe", "**Affiliation(s)**: Example Institute", "**Event**: A Meeting 2000", "**Slides**: 4"):
            assert line in md

    def test_the_header_comes_before_the_summary_then_the_slides_then_the_takeaways(self, pipeline):
        md = md_of(pipeline)
        assert md.index("**Speaker(s)**") < md.index("## Executive Summary") < md.index("## Slide Content") < md.index("## Key Takeaways")

    def test_one_numbered_section_per_slide_in_order(self, pipeline):
        assert re.findall(r"(?m)^### Slide (\d+)$", md_of(pipeline)) == ["1", "2", "3", "4"]

    def test_every_readable_slide_has_a_text_content_marker(self, pipeline):
        assert md_of(pipeline).count("**Text content**:") == 3          # the unreadable slide has none

    def test_text_then_description_then_key_point(self, pipeline):
        md = md_of(pipeline)
        assert md.index("a bullet") < md.index("> **[Vision description]**") < md.index("**Key point**: It says A.")

    def test_a_slide_without_a_figure_has_text_then_key_point(self, pipeline):
        md = md_of(pipeline)
        assert "> **[Vision description]**" in md.split("### Slide 2")[0] and md.index("cut off here") < md.index("**Key point**: k")
        assert "[Vision description]" not in md.split("### Slide 3")[1].split("### Slide 4")[0]

    def test_headings_in_model_text_do_not_become_structure(self, pipeline):
        md = md_of(pipeline)
        assert not any(re.match(r"^#{1,6} (Big title|Fig)", l) for l in md.split("\n"))
        assert "**Big title**" in md and "> **Fig**" in md

    def test_the_only_headings_are_the_fixed_ones(self, pipeline):
        headings = [l for l in md_of(pipeline).split("\n") if l.startswith("#")]
        assert all(l.startswith(("# ", "## Executive Summary", "## Slide Content", "## Key Takeaways", "### Slide ")) for l in headings)

    def test_an_unreadable_slide_is_named_and_not_dropped(self, pipeline):
        assert "*This slide could not be read: the model returned nothing for this slide.*" in md_of(pipeline)

    def test_a_cut_off_slide_is_flagged(self, pipeline):
        assert "reply for this slide was cut off" in md_of(pipeline)

    def test_unread_slides_are_listed_in_the_front_matter(self, pipeline):
        assert "slides_not_fully_read: [2, 3]" in md_of(pipeline)

    def test_no_front_matter_entry_when_all_slides_are_read(self, pipeline):
        assert "slides_not_fully_read" not in md_of(pipeline, slides=slides_of(3))

    def test_the_old_visual_elements_block_is_gone(self, pipeline):
        assert "Visual elements" not in md_of(pipeline)

    def test_a_slide_with_no_text_says_so(self, pipeline):
        slide = {"text": "", "key_point": "k", "visual": "", "complete": True, "error": None}
        assert "*No text on this slide.*" in md_of(pipeline, slides=[slide])

    def test_the_footer_says_the_summary_is_written_by_the_model(self, pipeline):
        assert "written by the model" in md_of(pipeline)

    def test_the_abstract_is_added_when_there_is_one(self, pipeline):
        md = md_of(pipeline, abstract={"abstract_text": "An invented abstract.", "session_title": "A Session", "authors": "A. Writer", "companies": "Some Lab",
                                       "abstract_number": "555", "match_score": 3})
        assert "## Abstract" in md and "An invented abstract." in md and "**Authors (abstract)**: A. Writer" in md and "abstract_number: 555" in md


class TestHeaderCases:
    def test_no_title_the_heading_is_the_file_name_and_it_says_so(self, pipeline):
        md = md_of(pipeline, header={"title": None, "speakers": "Jane Doe"}, name="06_ED03_J.Doe_Talk.pdf")
        assert "# 06_ED03_J.Doe_Talk" in md
        assert "**Title**: not stated on the first slides (the heading above is the file name)" in md

    def test_no_speaker_is_said_not_guessed_from_the_file_name(self, pipeline):
        md = md_of(pipeline, header={"title": "T", "speakers": None})
        assert "**Speaker(s)**: not stated on the first slides" in md

    def test_authors_without_a_speaker_do_not_make_an_author_the_speaker(self, pipeline):
        md = md_of(pipeline, header={"title": "T", "speakers": None, "authors": "A One, B Two"})
        assert "**Speaker(s)**: not stated on the first slides (the title slide lists the authors below)" in md
        assert "**Authors (title slide)**: A One, B Two" in md

    def test_a_speaker_with_other_authors_shows_both(self, pipeline):
        md = md_of(pipeline, header={"title": "T", "speakers": "Jane Doe", "authors": "Jane Doe, John Roe"})
        assert "**Speaker(s)**: Jane Doe" in md and "**Authors (title slide)**: Jane Doe, John Roe" in md

    def test_a_speaker_who_is_the_only_author_is_not_repeated(self, pipeline):
        md = md_of(pipeline, header={"title": "T", "speakers": "Jane Doe", "authors": "Jane Doe"})
        assert "**Authors (title slide)**" not in md


class TestSession:
    def test_a_session_title_from_the_workbook_wins(self, pipeline):
        assert pipeline._session_line(FILE_INFO, {"session_title": "A Session"}) == "ED03 — A Session"

    def test_without_a_workbook_the_code_from_the_file_name_is_used_and_labelled(self, pipeline):
        line = pipeline._session_line(FILE_INFO, None)
        assert line.startswith("ED03") and "from the file name" in line

    @pytest.mark.parametrize("code", ["Some-Title-With-Dashes", "Plenary", "", "1.First-Of-Several", "x"])
    def test_something_that_is_not_a_session_code_is_not_presented_as_one(self, pipeline, code):
        line = pipeline._session_line({**FILE_INFO, "session_code": code}, None)
        assert "from the file name" not in line and "not stated" in line


# ── the summary sees every slide ──────────────────────────────────────────────────────────────────
def summary_client():
    def fn(**kw):
        text = kw["messages"][0]["content"][0]["text"]
        if text.startswith("These are slides from part"):
            return reply("NOTES: " + " ".join(re.findall(r"MARK-\d+", text)))
        return reply("Summary of the talk.\n\n---TAKEAWAYS---\n- one\n- two")

    return FakeClient(fn=fn)


class TestSummary:
    def test_a_short_talk_is_summarised_in_one_call_with_every_slide(self, pipeline):
        pipeline._client = summary_client()
        summary, takeaways = pipeline.generate_summary_and_takeaways(slides_of(10, 20), FILE_INFO, None)
        assert pipeline._client.calls == 1
        assert len(set(re.findall(r"MARK-\d+", pipeline._client.prompts[-1]))) == 10
        assert (summary, takeaways) == ("Summary of the talk.", "- one\n- two")

    def test_a_long_talk_is_condensed_in_parts_and_no_slide_is_left_out(self, pipeline):
        pipeline._client = summary_client()
        pipeline.generate_summary_and_takeaways(slides_of(60, 300), FILE_INFO, None)
        parts = [p for p in pipeline._client.prompts if p.startswith("These are slides from part")]
        final = pipeline._client.prompts[-1]
        assert len(parts) >= 2
        assert len(set(re.findall(r"MARK-\d+", final))) == 60
        assert "MARK-60" in final and "covering ALL 60 slides" in final

    def test_no_part_is_larger_than_the_limit(self, pipeline):
        pipeline._client = summary_client()
        pipeline.generate_summary_and_takeaways(slides_of(60, 300), FILE_INFO, None)
        parts = [p for p in pipeline._client.prompts if p.startswith("These are slides from part")]
        assert all(len(p) < TalkPipeline.SUMMARY_PART_CHARS + 2000 for p in parts)

    def test_an_unreadable_slide_is_flagged_in_the_prompt(self, pipeline):
        pipeline._client = summary_client()
        slides = slides_of(3)
        slides[1] = {"text": "", "key_point": "", "visual": "", "complete": False, "error": "x"}
        pipeline.generate_summary_and_takeaways(slides, FILE_INFO, None)
        assert "this slide could not be read" in pipeline._client.prompts[-1]

    def test_the_speaker_read_from_the_slides_is_used_in_the_prompt(self, pipeline):
        pipeline._client = summary_client()
        pipeline.generate_summary_and_takeaways(slides_of(2), FILE_INFO, None, {"title": "Read Title", "speakers": "Read Speaker"})
        assert "Read Speaker" in pipeline._client.prompts[-1] and "Read Title" in pipeline._client.prompts[-1]

    def test_the_abstract_is_given_to_the_summary_when_there_is_one(self, pipeline):
        pipeline._client = summary_client()
        pipeline.generate_summary_and_takeaways(slides_of(2), FILE_INFO, {"abstract_text": "An invented abstract."})
        assert "An invented abstract." in pipeline._client.prompts[-1]

    def test_a_reply_without_the_delimiter_is_all_summary(self, pipeline):
        pipeline._client = FakeClient([reply("Only a summary, no takeaways.")])
        assert pipeline.generate_summary_and_takeaways(slides_of(2), FILE_INFO, None) == ("Only a summary, no takeaways.", "")

    def test_when_the_model_cannot_be_reached_the_result_is_empty(self, pipeline):
        pipeline.RETRY_WAITS = ()
        pipeline._client = FakeClient(fn=lambda **kw: (_ for _ in ()).throw(RuntimeError("503")))
        assert pipeline.generate_summary_and_takeaways(slides_of(3), FILE_INFO, None) == ("", "")

    def test_a_part_that_cannot_be_condensed_gives_an_empty_result(self, pipeline):
        pipeline.RETRY_WAITS = ()
        pipeline._client = FakeClient(fn=lambda **kw: (_ for _ in ()).throw(RuntimeError("503")))
        assert pipeline.generate_summary_and_takeaways(slides_of(60, 300), FILE_INFO, None) == ("", "")

    def test_the_prompt_forbids_adding_numbers_that_are_not_in_the_slides(self):
        assert "do not add numbers" in TalkPipeline(".", None, output_dir=".")._summary_prompt("x", FILE_INFO, None)


# ── the quality score ─────────────────────────────────────────────────────────────────────────────
class TestQualityScore:
    def test_slide_coverage_is_zero_when_no_slide_was_read(self, pipeline):
        bad = [{"text": "", "key_point": "", "visual": "", "complete": False, "error": "x"}] * 4
        score = pipeline.calculate_quality_score("## Slide 1\n## Slide 2\n## Slide 3\n## Slide 4\n", "", "", 4, 0, False, slides=bad)
        assert score["slide_coverage"] == 0.0

    def test_a_cut_off_slide_does_not_count_as_covered(self, pipeline):
        slides = slides_of(4)
        slides[0]["complete"] = False
        assert pipeline.calculate_quality_score("x", "", "", 4, 0, False, slides=slides)["slide_coverage"] == 7.5

    def test_without_ocr_a_good_talk_can_still_be_excellent(self, pipeline):
        good = [{"text": "x" * 400, "key_point": "k", "visual": "", "complete": True, "error": None}] * 4
        score = pipeline.calculate_quality_score("x" * 1600, "S" * 3000, "- a\n- b\n- c\n- d\n- e", 4, 0, True, slides=good)
        assert score["ocr_support"] is None and score["assessment"] == "Excellent"

    def test_with_ocr_the_ocr_component_counts(self, pipeline):
        good = [{"text": "x" * 400, "key_point": "k", "visual": "", "complete": True, "error": None}] * 4
        score = pipeline.calculate_quality_score("x" * 1600, "S" * 3000, "- a\n- b\n- c\n- d\n- e", 4, 800, True, slides=good)
        assert score["ocr_support"] is not None

    def test_the_overall_score_stays_between_zero_and_ten(self, pipeline):
        score = pipeline.calculate_quality_score("", "", "", 1, 0, False, slides=[{"text": "", "error": "x", "complete": False}])
        assert 0 <= score["overall"] <= 10

    @pytest.mark.parametrize("matched, expected", [(True, 10.0), (False, 5.0)])
    def test_a_matched_abstract_raises_the_abstract_component(self, pipeline, matched, expected):
        assert pipeline.calculate_quality_score("x", "", "", 1, 0, matched, slides=slides_of(1))["abstract_enrichment"] == expected


# ── the constructor and the abstracts workbook ────────────────────────────────────────────────────
class TestConstructor:
    def test_no_workbook_is_needed(self, tmp_path):
        with mock.patch.object(TalkPipeline, "_init_processing_log", lambda self: None):
            assert TalkPipeline(str(tmp_path), None, output_dir=str(tmp_path / "o")).metadata_df is None

    def test_the_old_positional_call_still_works(self, tmp_path):
        import openpyxl
        stub = tmp_path / "stub.xlsx"
        openpyxl.Workbook().save(str(stub))
        pipe = TalkPipeline(str(tmp_path), str(stub), str(tmp_path / "o"))
        assert pipe.metadata_df is None            # a workbook with no Sheet1 is tolerated, as the doc2md caller passes one

    def test_a_workbook_that_does_not_exist_is_tolerated(self, tmp_path):
        assert TalkPipeline(str(tmp_path), str(tmp_path / "missing.xlsx"), output_dir=str(tmp_path / "o")).metadata_df is None

    def test_an_abstract_is_matched_by_speaker_and_title_words(self, tmp_path):
        import pandas as pd
        book = tmp_path / "abstracts.xlsx"
        pd.DataFrame({
            "Abstract Authors": ["J. Doe; A. Other", "Someone Else"],
            "Abstract Title": ["Invented work on cultured cells and compounds", "Unrelated subject"],
            "Abstract Text": ["Invented abstract text.", "x"], "Abstract Number": [101, 102], "Abstract Companies": ["Lab A", "Lab B"],
            "Session Title": ["A Session", "B Session"], "Start": ["9:00", "10:00"], "AbstractUrl": ["u1", "u2"],
        }).to_excel(book, sheet_name="Sheet1", index=False)
        pipe = TalkPipeline(str(tmp_path), str(book), output_dir=str(tmp_path / "o"))
        got = pipe.match_abstract({"speaker_last_name": "Doe", "title": "Invented work on cultured cells and compounds"})
        assert got["abstract_number"] == "101" and got["session_title"] == "A Session"
        assert pipe.match_abstract({"speaker_last_name": "Doe", "title": "A completely different matter"}) is None
        assert pipe.match_abstract({"speaker_last_name": "Nobody", "title": "Invented work on cultured cells"}) is None


class TestFileNames:
    @pytest.mark.parametrize("name, number, session, speaker", [
        ("06_ED03_J.Doe_A title of the talk.pdf", "06", "ED03", "J.Doe"),
        ("52_MSMCB0701_R.Roe_Another title.pdf", "52", "MSMCB0701", "R.Roe"),
    ])
    def test_the_expected_shape(self, pipeline, name, number, session, speaker):
        info = pipeline.parse_filename(Path(name))
        assert (info["talk_number"], info["session_code"], info["speaker"]) == (number, session, speaker)

    def test_a_name_of_another_shape_does_not_crash(self, pipeline):
        info = pipeline.parse_filename(Path("18.04._A talk without the usual shape.pdf"))
        assert set(info) >= {"talk_number", "session_code", "speaker", "title"}

    def test_the_output_name_is_built_from_the_parts(self, pipeline):
        assert pipeline.generate_output_filename(pipeline.parse_filename(Path("06_ED03_J.Doe_A title of the talk here today.pdf"))) == \
            "talk_06_ED03_Doe_a_title_of_the_talk.md"


# ── a whole talk, end to end, with the model replaced ─────────────────────────────────────────────
class TestWholeTalk:
    def run(self, tmp_path, pages, fn):
        pdf = make_pdf(tmp_path, pages=pages, name="06_ED03_J.Doe_An invented talk.pdf")
        with mock.patch.object(TalkPipeline, "_init_processing_log", lambda self: None):
            pipe = TalkPipeline(str(tmp_path), None, output_dir=str(tmp_path / "out"))
        pipe._client = FakeClient(fn=fn)
        pipe.log_processing = lambda *a, **k: None
        return pipe, pipe.process_single_talk(pdf, skip_existing=False)

    @staticmethod
    def answer(**kw):
        content = kw["messages"][0]["content"]
        text = content if isinstance(content, str) else " ".join(b.get("text", "") for b in content if b.get("type") == "text")
        if "first slides of a scientific conference talk" in text:
            return reply('{"title": "An invented talk", "speakers": "Jane Doe", "authors": null, "affiliations": "Example Institute", "event": "A Meeting"}')
        if "Produce TWO sections" in text:
            return reply("An invented summary.\n\n---TAKEAWAYS---\n- first\n- second")
        return reply(SLIDE_WITH_FIGURE)

    def test_a_talk_is_written_with_every_part(self, tmp_path):
        pipe, ok = self.run(tmp_path, 4, self.answer)
        assert ok is True
        text = next((tmp_path / "out").glob("talk_*.md")).read_text(encoding="utf-8")
        assert "# An invented talk" in text and "An invented summary." in text and text.count("### Slide ") == 4
        assert text.count("**Text content**:") == 4 and text.count("> **[Vision description]**") == 4

    def test_a_talk_whose_slides_all_fail_is_not_written(self, tmp_path):
        def fn(**kw):
            if "first slides" in str(kw["messages"][0]["content"]):
                return reply('{"title": "T"}')
            raise RuntimeError("503")

        pdf = make_pdf(tmp_path, pages=2, name="06_ED03_J.Doe_An invented talk.pdf")
        with mock.patch.object(TalkPipeline, "_init_processing_log", lambda self: None):
            pipe = TalkPipeline(str(tmp_path), None, output_dir=str(tmp_path / "out"))
        pipe.RETRY_WAITS = ()
        pipe._client = FakeClient(fn=fn)
        pipe.log_processing = lambda *a, **k: None
        assert pipe.process_single_talk(pdf, skip_existing=False) is False
        assert list((tmp_path / "out").glob("talk_*.md")) == []

    def test_a_talk_already_written_is_skipped_on_the_next_run(self, tmp_path):
        self.run(tmp_path, 2, self.answer)
        assert len(list((tmp_path / "out").glob("talk_*.md"))) == 1
        # a second run builds a new pipeline on the same output folder, as a real second run does
        with mock.patch.object(TalkPipeline, "_init_processing_log", lambda self: None):
            again = TalkPipeline(str(tmp_path), None, output_dir=str(tmp_path / "out"))
        again._client = FakeClient(fn=self.answer)
        assert again.process_single_talk(tmp_path / "06_ED03_J.Doe_An invented talk.pdf", skip_existing=True) is True
        assert again._client.calls == 0

    def test_a_talk_already_written_is_redone_when_skipping_is_off(self, tmp_path):
        self.run(tmp_path, 2, self.answer)
        with mock.patch.object(TalkPipeline, "_init_processing_log", lambda self: None):
            again = TalkPipeline(str(tmp_path), None, output_dir=str(tmp_path / "out"))
        again._client = FakeClient(fn=self.answer)
        again.log_processing = lambda *a, **k: None
        assert again.process_single_talk(tmp_path / "06_ED03_J.Doe_An invented talk.pdf", skip_existing=False) is True
        assert again._client.calls > 0

    def test_one_slide_failing_marks_it_and_keeps_the_rest(self, tmp_path):
        state = {"n": 0}

        def fn(**kw):
            content = kw["messages"][0]["content"]
            text = content if isinstance(content, str) else " ".join(b.get("text", "") for b in content if b.get("type") == "text")
            if "This image is one slide" in text:
                state["n"] += 1
                if state["n"] == 2:
                    raise RuntimeError("503")
            return self.answer(**kw)

        pdf = make_pdf(tmp_path, pages=3, name="06_ED03_J.Doe_An invented talk.pdf")
        with mock.patch.object(TalkPipeline, "_init_processing_log", lambda self: None):
            pipe = TalkPipeline(str(tmp_path), None, output_dir=str(tmp_path / "out"))
        pipe.RETRY_WAITS = ()
        pipe.SLIDE_WORKERS = 1
        pipe._client = FakeClient(fn=fn)
        pipe.log_processing = lambda *a, **k: None
        assert pipe.process_single_talk(pdf, skip_existing=False) is True
        text = next((tmp_path / "out").glob("talk_*.md")).read_text(encoding="utf-8")
        assert text.count("### Slide ") == 3 and "slides_not_fully_read: [2]" in text and "could not be read" in text


# ── the command line ──────────────────────────────────────────────────────────────────────────────
class TestCommandLine:
    def test_a_missing_workbook_is_a_warning_not_a_refusal(self, tmp_path, monkeypatch):
        folder = tmp_path / "talks"
        folder.mkdir()
        seen = {}

        class Stub:
            def __init__(self, **kw):
                seen.update(kw)

            def process_all_talks(self, skip_existing=True):
                seen["ran"] = True

        monkeypatch.setattr(tp, "TalkPipeline", Stub)
        monkeypatch.setattr(sys, "argv", ["talk_pipeline.py", "--input", str(folder), "--output", str(tmp_path / "o"), "--metadata", str(tmp_path / "missing.xlsx")])
        tp.main()
        assert seen.get("ran") is True and seen["metadata_excel"] is None

    def test_no_workbook_flag_means_none(self, tmp_path, monkeypatch):
        folder = tmp_path / "talks"
        folder.mkdir()
        seen = {}

        class Stub:
            def __init__(self, **kw):
                seen.update(kw)

            def process_all_talks(self, skip_existing=True):
                seen["ran"] = True

        monkeypatch.setattr(tp, "TalkPipeline", Stub)
        monkeypatch.setattr(sys, "argv", ["talk_pipeline.py", "--input", str(folder), "--output", str(tmp_path / "o")])
        tp.main()
        assert seen["metadata_excel"] is None and seen["ran"] is True
