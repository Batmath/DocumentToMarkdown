"""Tests of the video helpers on synthetic recordings: a slide area beside a speaker inset, with laser dots, build steps, slide changes,
revisits and camera shots. No video file, ffmpeg or model is needed.

Run: python -m pytest tests/test_video_utils.py -v
"""
from __future__ import annotations

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

import video_utils as vu  # noqa: E402

W, H = vu.THUMB_W, vu.THUMB_H
SLIDE = (90, 30, 314, 156)          # x0, y0, x1, y1 of the slide area in the thumbnail
PIP = (8, 30, 80, 80)               # the speaker inset


def background(rng):
    img = np.full((H, W), 170, np.uint8)
    cv2.rectangle(img, (0, 0), (W - 1, 18), 250, -1)                          # banner
    cv2.putText(img, "CONF 2026", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.35, 30, 1)
    cv2.rectangle(img, (SLIDE[0] - 1, SLIDE[1] - 1), (SLIDE[2], SLIDE[3]), 40, 1)  # slide frame line
    cv2.rectangle(img, (PIP[0] - 1, PIP[1] - 1), (PIP[2], PIP[3]), 40, 1)          # inset frame line
    return img


def slide_content(kind: int, bullets: int = 3) -> np.ndarray:
    """A slide picture: a title line and `bullets` text lines, laid out differently for each kind."""
    w, h = SLIDE[2] - SLIDE[0], SLIDE[3] - SLIDE[1]
    img = np.full((h, w), 255, np.uint8)
    cv2.putText(img, f"Title of slide {kind}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 0, 1)
    for b in range(bullets):
        y = 34 + 18 * b
        cv2.putText(img, f"- point {kind}.{b} {'x' * (kind % 4 + 3)}", (10 + 7 * (kind % 3), y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, 0, 1)
    cv2.rectangle(img, (w - 70 + 5 * (kind % 4), 40), (w - 10, 40 + 12 * (kind % 5 + 2)), 60, 2)
    return img


def frame(rng, kind=None, bullets=3, laser=None, t=0):
    img = background(rng)
    if kind is not None:
        img[SLIDE[1]:SLIDE[3], SLIDE[0]:SLIDE[2]] = slide_content(kind, bullets)
    # a moving head in the inset
    cx = PIP[0] + 36 + int(6 * np.sin(t / 2.0))
    img[PIP[1]:PIP[3], PIP[0]:PIP[2]] = 90
    cv2.circle(img, (cx, PIP[1] + 22 + int(3 * np.cos(t / 3.0))), 12, 200, -1)
    if laser is not None:
        cv2.circle(img, laser, 2, 0, -1)
    noise = rng.integers(-2, 3, img.shape)
    return np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)


def camera_shot(rng, t):
    img = np.full((H, W), 60, np.uint8)
    cv2.rectangle(img, (120 + int(10 * np.sin(t)), 60), (170, 170), 140, -1)
    cv2.circle(img, (145 + int(10 * np.sin(t)), 50), 14, 190, -1)
    return np.clip(img.astype(int) + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)


def build(script):
    """script: list of (seconds, spec) where spec is a dict for frame() or 'camera'. Returns (thumbs, times) at 1 fps."""
    rng = np.random.default_rng(0)
    frames, t = [], 0
    for seconds, spec in script:
        for _ in range(seconds):
            if spec == 'camera':
                frames.append(camera_shot(rng, t))
            else:
                spec = dict(spec)
                laser = spec.pop('laser_path', None)
                if laser:
                    spec['laser'] = (SLIDE[0] + 20 + (t * 7) % 180, SLIDE[1] + 30 + (t * 3) % 80)
                frames.append(frame(rng, t=t, **spec))
            t += 1
    thumbs = np.stack(frames)
    return thumbs, (np.arange(len(thumbs)) + 0.5)


def run(script):
    thumbs, times = build(script)
    layout, is_layout = vu.detect_layout(thumbs)
    assert layout is not None
    crops, usable = vu.crop_slide(thumbs, layout)
    return layout, is_layout, vu.segment_slides(crops, usable, times, is_layout)


def test_layout_finds_slide_and_inset():
    layout, is_layout, _ = run([(40, {'kind': 1}), (40, {'kind': 2}), (40, {'kind': 3})])
    x0, y0, x1, y1 = layout.px(layout.slide, W, H)
    assert abs(x0 - SLIDE[0]) <= 4 and abs(x1 - SLIDE[2]) <= 4
    assert abs(y0 - SLIDE[1]) <= 6 and abs(y1 - SLIDE[3]) <= 6
    assert layout.pip is not None
    px0, py0, px1, py1 = layout.px(layout.pip, W, H)
    assert px0 < PIP[0] + 20 and px1 > PIP[2] - 20 and not layout.pip_overlaps_slide


def test_laser_pointer_does_not_make_new_slides():
    _, _, slides = run([(30, {'kind': 1}), (60, {'kind': 2, 'laser_path': True}), (30, {'kind': 3})])
    assert len(slides) == 3


def test_build_steps_collapse_to_final_state():
    _, _, slides = run([(30, {'kind': 1}), (20, {'kind': 2, 'bullets': 1}), (20, {'kind': 2, 'bullets': 2}),
                        (20, {'kind': 2, 'bullets': 3}), (30, {'kind': 3})])
    assert len(slides) == 3
    built = slides[1]
    assert built.builds >= 1
    assert built.final_times[-1] > 30 + 40          # the page image is taken from the last build step


def test_slide_change_starts_new_slide():
    _, _, slides = run([(25, {'kind': k}) for k in range(1, 6)])
    assert len(slides) == 5
    starts = [s.start for s in slides]
    assert starts == sorted(starts)


def test_revisit_is_merged_into_earlier_slide():
    _, _, slides = run([(30, {'kind': 1}), (30, {'kind': 2}), (20, {'kind': 1}), (30, {'kind': 3})])
    assert len(slides) == 3
    assert len(slides[0].visits) == 2


def test_camera_shots_give_no_slides():
    _, is_layout, slides = run([(30, 'camera'), (40, {'kind': 1}), (30, 'camera'), (40, {'kind': 2}), (20, 'camera')])
    assert len(slides) == 2
    assert not is_layout[:25].any()


def test_slide_image_paints_over_overlapping_inset():
    layout = vu.Layout(slide=(0.0, 0.0, 1.0, 1.0), pip=(0.8, 0.0, 1.0, 0.2), pip_overlaps_slide=True)
    img = np.full((100, 200, 3), 250, np.uint8)
    img[0:20, 160:200] = 10                           # the inset
    out = np.asarray(vu.slide_image(img, layout))
    assert out[5:15, 170:195].mean() > 200


def test_text_between_and_fmt_time():
    segs = [{'start': 0, 'end': 4, 'text': 'a'}, {'start': 4, 'end': 10, 'text': 'b'}, {'start': 10, 'end': 12, 'text': 'c'}]
    assert vu.text_between(segs, 3, 11.5) == 'b c'
    assert vu.fmt_time(65) == '1:05' and vu.fmt_time(3725) == '1:02:05'


def table_slide(rows_seed: int) -> np.ndarray:
    """A table slide: the same title bar and grid, with different numbers in the cells for each seed."""
    w, h = SLIDE[2] - SLIDE[0], SLIDE[3] - SLIDE[1]
    img = np.full((h, w), 255, np.uint8)
    cv2.putText(img, "Summary table", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, 0, 1)
    rng = np.random.default_rng(rows_seed)
    cv2.line(img, (4, 20), (w - 4, 20), 120, 1)
    for r in range(6):
        y = 34 + 16 * r
        for c in range(4):
            cv2.putText(img, str(int(rng.integers(100, 999))), (10 + 52 * c, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, 0, 1)
    return img


def test_same_layout_different_table_is_a_new_slide(monkeypatch):
    """Two tables in the same grid share most edges, but their numbers change in place: not a build step."""
    original = slide_content
    monkeypatch.setitem(globals(), 'slide_content', lambda kind, bullets=3: table_slide(kind) if kind >= 10 else original(kind, bullets))
    _, _, slides = run([(30, {'kind': 1}), (30, {'kind': 10}), (30, {'kind': 11}), (30, {'kind': 2})])
    assert len(slides) == 4


def test_ink_change_separates_build_from_replacement():
    a = table_slide(1)
    built = a.copy()
    cv2.putText(built, "extra footnote", (6, a.shape[0] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, 0, 1)
    other = table_slide(2)
    ea, eb, eo = vu.edge_map(a), vu.edge_map(built), vu.edge_map(other)
    assert vu.ink_change(a, built, ea, eb) < 0.05
    assert vu.ink_change(a, other, ea, eo) > vu.BUILD_INK


# ── voice-based talk boundaries (speaker_id) on synthetic voice prints ──────────────────────
def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def test_presenter_span_finds_start_and_end_by_voice():
    sid = pytest.importorskip("speaker_id")
    rng = np.random.default_rng(1)
    chair, presenter, asker = (_unit(rng.normal(size=256)) for _ in range(3))
    script = [(0, 20, chair), (20, 30, chair), (30, 600, presenter), (600, 615, chair), (615, 640, asker), (640, 660, presenter)]
    segs, prints = [], []
    for a, b, v in script:
        for t in np.arange(a, b, 5.0):
            segs.append({'start': float(t), 'end': float(min(t + 5, b)), 'text': 'x'})
            prints.append(_unit(v + 0.15 * rng.normal(size=256)))
    prints = np.array(prints, np.float32)
    start, end = sid.presenter_span(segs, prints, presenter, [chair, asker], (0, 90), (560, 660))
    assert start == 30.0          # the presenter's first line, not the chair's introduction before it
    assert end == 600.0           # their last line before the chair opens the questions


def test_voice_onset_inside_a_line():
    sid = pytest.importorskip("speaker_id")
    rng = np.random.default_rng(2)
    chair, presenter = _unit(rng.normal(size=256)), _unit(rng.normal(size=256))
    windows = [(t, _unit((chair if t < 12 else presenter) + 0.1 * rng.normal(size=256))) for t in np.arange(0, 20, 0.5)]
    assert sid.voice_onset(windows, presenter, [chair]) == 12.0


def test_parse_json_survives_model_slips():
    vp = pytest.importorskip("video_pipeline")
    # a corrupted number, then a second "corrected" answer after some prose: the last answer counts, the slip becomes null
    reply = ('{"parts": [{"type": "talk", "start": 10, "end": 4huge}]}\n\nCorrection: exact seconds below.\n\n'
             '{"parts": [{"type": "talk", "start": 12, "end": 40}, {"type": "qa", "start": 40, "end": 50,}]}')
    d = vp._parse_json(reply)
    assert [p['start'] for p in d['parts']] == [12, 40]
    assert vp._parse_json('{"parts": [{"start": 1, "end": 7x}]}')['parts'][0]['end'] is None
    assert vp._parse_json('```json\n{"a": [1, {"b": 2}]}\n```') == {'a': [1, {'b': 2}]}


def test_late_qa_becomes_panel():
    vp = pytest.importorskip("video_pipeline")
    data = {'parts': [{'type': 'talk', 'start': 0, 'end': 100, 'talk': 1}, {'type': 'talk', 'start': 100, 'end': 200, 'talk': 2},
                      {'type': 'qa', 'start': 200, 'end': 300, 'talk': 1}]}
    parts = vp.VideoPipeline._clean_parts(data, [], 300.0)['parts']
    assert [p['type'] for p in parts] == ['talk', 'talk', 'panel']


def test_closing_line_opens_with_presenter():
    sid = pytest.importorskip("speaker_id")
    rng = np.random.default_rng(3)
    chair, presenter = _unit(rng.normal(size=256)), _unit(rng.normal(size=256))
    noise = lambda: _unit(rng.normal(size=256))
    # the presenter's thanks, then applause (no clear voice): the line is theirs
    thanks = [(t, _unit(presenter + 0.1 * rng.normal(size=256))) for t in np.arange(0, 2, 0.5)] + [(t, noise()) for t in np.arange(2, 5, 0.5)]
    assert sid.opens_with(thanks, presenter, [chair])
    # the chair speaks first: not theirs
    chair_line = [(t, _unit(chair + 0.1 * rng.normal(size=256))) for t in np.arange(0, 3, 0.5)]
    assert not sid.opens_with(chair_line, presenter, [chair])


# ── content capture: sentences, slide terms, numbers, coverage, key frames ──────────────────
def test_sentences_cut_at_full_stops_and_pauses():
    segs = [{'start': 0, 'end': 6, 'text': 'x', 'words': [[0, 0.5, ' This'], [0.5, 1, ' is'], [1, 1.5, ' one.'], [1.6, 2, ' Here'],
                                                          [2, 2.5, ' is'], [2.5, 3, ' Dr.'], [3, 3.5, ' Smith'], [5.5, 6, ' again']]}]
    out = vu.sentences(segs)
    assert [s['text'] for s in out] == ['This is one.', 'Here is Dr. Smith', 'again']
    assert out[1]['start'] == 1.6 and out[2]['start'] == 5.5


def test_slide_terms_finds_codes_and_genes():
    terms = vu.slide_terms("ARV-806 a PROTAC KRAS G12D degrader. Phase 1 TABLE Results 2025, n=34. Morello A et al, sotorasib")
    low = [t.lower() for t in terms]
    for want in ('arv-806', 'protac', 'kras', 'g12d', 'sotorasib', 'morello'):
        assert want in low
    assert 'table' not in low and '2025' not in low


def test_numbers_in():
    vp = pytest.importorskip("video_pipeline")
    assert vp.VideoPipeline.numbers_in("ORR 34.5% in 1,204 patients, arm 2, p=.03") == ['34.5', '1204', '0.03']


def test_transcript_confidence():
    segs = [{'start': 0, 'end': 4, 'text': 'a b', 'words': [[0.0, 1.0, 'a', 0.9], [1.0, 2.0, 'b', 0.5]]},
            {'start': 10, 'end': 12, 'text': 'c', 'words': [[10.0, 11.0, 'c', 0.1]]}]
    assert vu.confidence(segs, 0, 5) == 0.7
    assert vu.confidence([{'start': 0, 'end': 1, 'text': 'x', 'words': [[0.0, 1.0, 'x']]}], 0, 5) is None


def test_key_frames_for_a_video_on_a_slide():
    rng = np.random.default_rng(4)
    crops = np.full((60, 40, 60), 200, np.uint8)
    for t in range(10, 50):                 # a moving picture in one corner for 40 s
        crops[t, 5:20, 5:25] = rng.integers(0, 255, (15, 20))
        crops[t, 5:20, 5:25] = (crops[t, 5:20, 5:25] // 64) * 64 + (t * 5) % 64
    times = np.arange(60) + 0.5
    s = vu.SlideSegment(index=0, visits=[(0.0, 60.0)], final_times=[55.5])
    still = vu.SlideSegment(index=1, visits=[(0.0, 9.0)], final_times=[5.5])
    vu.key_frames([s, still], crops, np.ones((40, 60), bool), times)
    assert 2 <= len(s.key_times) <= vu.KEY_FRAMES and all(10 <= t <= 50 for t in s.key_times)
    assert still.key_times == []


def test_degraded_speech_is_detected():
    assert vu.degraded([{'text': 'WE TREASURED THE OVARING CANCER PATIENTS'}])
    assert vu.degraded([{'text': 'at the university of chicago medicine medicine medicine'}])
    assert not vu.degraded([{'text': 'We gave IACS-6274 with bevacizumab and paclitaxel in ovarian cancer.'}])


def test_slides_between_talks_go_to_the_right_talk():
    from video_pipeline import VideoPipeline
    parts = [{'type': 'talk', 'talk': 1, 'start': 0, 'end': 100, 'speaker': 'Victor Moreno', 'title': 'Multispecific engagers'},
             {'type': 'moderation', 'start': 100, 'end': 140},
             {'type': 'talk', 'talk': 2, 'start': 140, 'end': 300, 'speaker': 'H. Charles Manning', 'title': 'Translating radiopharmaceutical innovation'}]
    S = lambda i, a, b: vu.SlideSegment(index=i, visits=[(a, b)])
    slides = [S(0, 10, 100), S(1, 102, 108), S(2, 108, 115), S(3, 115, 125), S(4, 125, 135), S(5, 135, 300)]
    ocr = ['', 'Thank you START Madrid', 'Room 111 Chair Sanchez session agenda', 'Translating Radiopharmaceutical Innovation',
           'Disclosure information Henry Charles Manning', 'Results']
    _, talk_of = VideoPipeline.assign_slides(slides, parts, ocr)
    got = {i: talk_of.get(i, {}).get('_n') for i in range(6)}
    assert got == {0: 1, 1: 1, 2: None, 3: 2, 4: 2, 5: 2}


def test_gist_takes_the_first_sentences():
    from video_pipeline import VideoPipeline
    s = "The talk presents AT-1965. It is a CMTR2 inhibitor. Responses were seen in 3 patients. More data follow."
    assert VideoPipeline.gist(s) == "The talk presents AT-1965. It is a CMTR2 inhibitor. Responses were seen in 3 patients."


POINTS = '{"key_points": ["ORR was 39%", "CTLA-4 was combined", "a phase 2 starts in 2027", "no new safety signal"]}'


def _checking_pipeline(check_replies):
    """A pipeline whose model answers the key point request with POINTS and the check requests from `check_replies`."""
    from video_pipeline import VideoPipeline
    vp = VideoPipeline.__new__(VideoPipeline)
    vp.CHECK_MODEL = 'haiku'
    vp.calls = {'points': 0, 'check': 0}
    replies = iter(check_replies)

    def call(content, steps, model=None, system=None):
        kind = 'points' if content[0]['text'].startswith('You list what') else 'check'
        vp.calls[kind] += 1
        return (POINTS if kind == 'points' else next(replies)), True
    vp._call = call
    return vp


def _check_reply(given, claims=()):
    import json
    return json.dumps({'key_points': [{'n': n, 'in_note': n in given} for n in (1, 2, 3, 4)],
                       'unsupported': [{'claim': c, 'problem': pr, 'transcript': '', 'sources': ''} for c, pr in claims]})


TALK = ' '.join(['word'] * 80)


def test_note_check_scores_key_points_listed_from_the_transcript(tmp_path):
    claim = ('the drug is approved', 'not said')
    vp = _checking_pipeline([_check_reply({1, 2, 4}, [claim, ('ORR was 39%', 'none')]), _check_reply({1, 2, 4}, [claim]),
                             _check_reply({1, 2, 4})] + [_check_reply({1, 2, 3, 4})] * 3)
    q = vp.check_note(tmp_path, 'talk1', TALK, 'note text')
    assert q['completeness'] == 0.75 and q['key_points'] == 4 and q['missing'] == ['a phase 2 starts in 2027']
    assert q['unsupported_list'] == ['the drug is approved (not said)']      # two of three checks make it; "none" never counts
    assert vp.check_note(tmp_path, 'talk1', TALK, 'note text') == q and vp.calls == {'points': 1, 'check': 3}    # cached
    vp.check_note(tmp_path, 'talk1#check1', TALK, 'another note')            # a changed note: checked again, same key points
    assert vp.calls['points'] == 1


def test_the_key_points_do_not_depend_on_the_note(tmp_path):
    vp = _checking_pipeline([_check_reply({1}), _check_reply({1}), _check_reply({1})] * 2)
    a = vp.check_note(None, 'talk1', TALK, 'a note that covers one point')
    b = vp.check_note(None, 'talk1', TALK, 'a quite different note')
    assert a['key_points'] == b['key_points'] == 4 and vp.calls['points'] == 1    # listed once per talk, whatever the note says


def test_a_finding_one_check_in_three_makes_is_noise():
    from video_pipeline import VideoPipeline as V
    vp = V.__new__(V)
    f = lambda c, p='not said': {'claim': c, 'problem': p, 'transcript': '', 'sources': ''}
    runs = [{'given': {1, 2}, 'findings': [f('Lesson 9 states that ADCs appear more active intracranially'), f('a lone claim about weather')]},
            {'given': {1}, 'findings': [f('ADCs appear to be more intracranially active than chemotherapy (lesson 9)', 'stronger')]},
            {'given': {1, 2}, 'findings': []}]
    in_note, findings = vp.vote(runs, 3)
    assert in_note == [True, True, False]                      # key point 2: two of three checks; key point 3: none
    assert len(findings) == 1 and 'intracranial' in findings[0]['claim']        # quoted differently, still the same statement


def test_note_check_asks_again_after_an_unusable_reply(tmp_path):
    vp = _checking_pipeline(['Sorry, here is my view of the note.'] + [_check_reply({1, 2, 3, 4})] * 3)
    q = vp.check_note(tmp_path, 'talk1', TALK, 'note')
    assert q['completeness'] == 1.0 and q['unsupported'] == 0 and q['runs'] == 3


def test_speaker_names_lose_titles_and_degrees():
    from video_pipeline import VideoPipeline as V
    assert V.clean_name('Professor Tony Mok') == 'Tony Mok'
    assert V.clean_name('Prof.dr. Erik Danen') == 'Erik Danen'
    assert V.clean_name('Ugur Sahin M.D') == 'Ugur Sahin'
    assert V.clean_name('Chiara AMBROGIO, PhD') == 'Chiara Ambrogio'
    assert V.clean_name('Aditya Bardia, MD, MPH, FASCO') == 'Aditya Bardia'
    assert V.clean_name('Paul W.H.I. Parren') == 'Paul W.H.I. Parren'


def test_slide_speech_stays_within_its_talk():
    from video_pipeline import VideoPipeline
    vp = VideoPipeline.__new__(VideoPipeline)
    sents = [{'start': 5.0, 'text': 'Chair introduces the speaker.'}, {'start': 20.0, 'text': 'Our results show a response.'},
             {'start': 95.0, 'text': 'Thank you.'}, {'start': 105.0, 'text': 'Chair: next we hear from Dr. B.'}]
    last = vu.SlideSegment(index=3, visits=[(0.0, 110.0)])
    said = vp.slide_speech(last, sents, None, (12.0, 100.0))
    assert said == 'Our results show a response. Thank you.'
    assert 'Chair' in vp.slide_speech(last, sents, None)


def test_long_discussions_are_split_between_turns():
    from video_pipeline import VideoPipeline
    turns = '\n'.join(f"[Speaker {i % 3}] " + 'word ' * 50 for i in range(40))
    parts = VideoPipeline._split_text(turns, 2000)
    assert len(parts) > 1 and all(len(p) <= 2000 for p in parts)
    assert '\n'.join(parts) == turns                      # nothing lost, every cut between two turns
    assert VideoPipeline._split_text('short', 2000) == ['short']


def test_a_cut_off_qa_reply_is_redone_in_halves():
    from video_pipeline import VideoPipeline
    vp = VideoPipeline.__new__(VideoPipeline)
    vp.names, vp.SUMMARY_MODEL = [], 'haiku'
    seen = []

    def call(content, steps, model=None, system=None):
        text = content[0]['text']
        seen.append(len(text))
        return f"- **Q** part {len(seen)}", len(text) < 9000    # a long part comes back cut off
    vp._call = call
    turns = '\n'.join(f"[Speaker {i % 2}] " + 'word ' * 60 for i in range(40))
    out = vp._qa_section('a panel discussion', turns, 'Session')
    assert len(seen) == 3 and out.count('**Q**') == 2   # the whole text cut off, then done again as two halves


def test_json_given_in_pieces_is_merged():
    from video_pipeline import _parse_json
    assert _parse_json('{"key_points": [1]}\n\n{"unsupported": []}') == {"key_points": [1], "unsupported": []}
    assert _parse_json('{"a": 1}\nCorrection:\n{"a": 2}') == {"a": 2}          # a corrected answer still wins


def test_double_hyphen_dashes_go_but_rules_tables_and_arrows_stay():
    from video_pipeline import no_dashes
    assert no_dashes('But -- Ozdemir et al.') == 'But, Ozdemir et al.'
    assert no_dashes('patients—patients') == 'patients, patients'
    for keep in ('---', '|---|---|', 'A --> B', 'B <-- A', '<!-- note -->'):
        assert no_dashes(keep) == keep


def test_edits_apply_only_where_they_match_exactly_once():
    from video_pipeline import VideoPipeline as V
    texts = {'summary': 'The drug cured all patients. It is safe.', 'spoken:2': 'It is safe. Responses were seen.'}
    new, n = V.apply_edits(texts, [{'find': 'The drug cured all patients.', 'replace': 'The drug gave responses in 3 of 20 patients.'},
                                   {'find': 'It is safe.', 'replace': 'It may be safe.'},           # in two parts: not applied
                                   {'find': 'a sentence that is not there', 'replace': 'x'}])
    assert len(n) == 1 and new['summary'] == 'The drug gave responses in 3 of 20 patients. It is safe.'
    assert new['spoken:2'] == texts['spoken:2'] and texts['summary'].startswith('The drug cured')    # input left unchanged


def _correcting_pipeline(recheck_claims):
    """A note of two statements, the first unsupported; the recheck flags the given claims."""
    from video_pipeline import VideoPipeline
    vp = VideoPipeline.__new__(VideoPipeline)
    vp.CORRECTION_ROUNDS = 1
    finding = lambda c: {'claim': c, 'problem': 'stronger', 'transcript': '', 'sources': ''}
    def check(work, name, transcript, note, sources=''):
        claims = ['The drug cured all patients'] if name.endswith('#draft') else recheck_claims
        return {'completeness': 1.0, 'unsupported': len(claims), 'key_points': 10, 'findings': [finding(c) for c in claims]}
    vp.check_note = check
    vp.correction_edits = lambda *a: [{'find': 'The drug cured all patients.', 'replace': 'Three of 20 patients responded to the drug.'}]
    return vp


NOTE = {'summary': 'The drug cured all patients. Side effects were mild and short.'}


def test_a_correction_is_kept_when_the_recheck_confirms_it():
    q, texts = _correcting_pipeline([]).check_and_correct(None, 'talk', 'transcript', dict(NOTE), '')
    assert texts['summary'].startswith('Three of 20 patients responded') and q['corrected'] == 1 and q['unsupported'] == 0


def test_an_edit_the_recheck_still_flags_is_dropped():
    q, texts = _correcting_pipeline(['Three of 20 patients responded to the drug']).check_and_correct(None, 'talk', 't', dict(NOTE), '')
    assert texts == NOTE and not q.get('corrected')


def test_findings_elsewhere_do_not_count_against_an_edit():
    q, texts = _correcting_pipeline(['Side effects were mild and short']).check_and_correct(None, 'talk', 't', dict(NOTE), '')
    assert texts['summary'].startswith('Three of 20 patients responded') and q['corrected'] == 1


def test_notes_and_slide_pdfs_go_to_two_trees_and_old_sessions_move_over(tmp_path):
    from video_pipeline import VideoPipeline
    vp = VideoPipeline.__new__(VideoPipeline)
    vp.input_path, vp.output_dir = tmp_path / 'in', tmp_path / 'out'
    vp.work_root, vp.notes_root, vp.slides_root = vp.output_dir / '_work', vp.output_dir / 'notes', vp.output_dir / 'slides'
    (vp.input_path / 'Day1').mkdir(parents=True)
    old = vp.output_dir / 'Day1' / 'Session A'
    old.mkdir(parents=True)
    for f in ('00_Session_Overview.md', '01_X_Talk.md', '01_X_Talk.pdf', 'transcript.md'):
        (old / f).write_text('x')
    out, work = vp.session_dirs(vp.input_path / 'Day1' / 'Session A.mp4')
    assert out == vp.output_dir / 'notes' / 'Day1' / 'Session A'
    assert sorted(p.name for p in out.iterdir()) == ['00_Session_Overview.md', '01_X_Talk.md', 'Session_A_transcript.md']
    assert [p.name for p in vp.pdf_dir(out).iterdir()] == ['01_X_Talk.pdf']
    assert vp.pdf_dir(out) == vp.output_dir / 'slides' / 'Day1' / 'Session A'
    assert not (vp.output_dir / 'Day1').exists() and vp.slides_folder(out) == 'Day1/Session A'


def test_a_loosely_quoted_claim_is_located_in_the_note():
    from video_pipeline import VideoPipeline as V
    texts = {'summary': 'BNT142 matched a protein bispecific in mice. Repeated dosing was feasible in mice and non-human primates.',
             'spoken:3': 'The speaker thanked the team for the work.'}
    assert V.locate('Repeated weekly dosing of BNT142 was feasible in both mice and non-human primates', texts) == \
        'Repeated dosing was feasible in mice and non-human primates.'
    assert V.locate('an unrelated statement about weather forecasts', texts) == ''


def test_transcript_is_named_after_the_session_and_old_names_are_renamed(tmp_path):
    from video_pipeline import VideoPipeline
    assert VideoPipeline.transcript_filename('PPT-008 The rise of biotech in APAC - Tony Mok') == \
        'PPT-008_The_rise_of_biotech_in_APAC_Tony_Mok_transcript.md'
    assert VideoPipeline.transcript_filename('Plenary Session 4 ADCs') == 'Plenary_Session_4_ADCs_transcript.md'
    vp = VideoPipeline.__new__(VideoPipeline)
    (tmp_path / 'transcript.md').write_text('t')
    (tmp_path / '01_X.md').write_text('Notes (transcript.md in this folder), not exact.')
    vp._rename_transcript(tmp_path, 'Plenary Session 4 ADCs')
    assert not (tmp_path / 'transcript.md').exists() and (tmp_path / 'Plenary_Session_4_ADCs_transcript.md').read_text() == 't'
    assert (tmp_path / '01_X.md').read_text() == 'Notes (Plenary_Session_4_ADCs_transcript.md in this folder), not exact.'


def _split(parts, slides, abstracts=None, words_per_minute=130):
    """split_warnings on parts [(type, start, end, talk, speaker, abstract)], slides [(start, end)] and speech all the way through."""
    from video_pipeline import VideoPipeline as V
    ps = [{'type': t, 'start': a, 'end': b, 'talk': n, 'speaker': w, 'abstract_number': ab} for t, a, b, n, w, ab in parts]
    sl = [vu.SlideSegment(index=i, visits=[v]) for i, v in enumerate(slides)]
    talk_of = {}
    for s in sl:
        for p in ps:
            if p['talk'] and p['start'] <= s.start < p['end']:
                talk_of[s.index] = {'_n': p['talk']}
    end = max(p['end'] for p in ps)
    segs = [{'start': t, 'end': t + 60, 'text': ' '.join(['word'] * words_per_minute)} for t in range(0, int(end), 60)]
    return V.split_warnings(ps, sl, talk_of, segs, abstracts)


GOOD = [('moderation', 0, 60, None, None, None), ('talk', 60, 900, 1, 'Anna Berg', '1'), ('qa', 900, 1000, 1, 'Anna Berg', '1'),
        ('talk', 1000, 1900, 2, 'Carl Dahl', '2')]
GOOD_SLIDES = [(70, 300), (300, 600), (600, 880), (1010, 1300), (1300, 1500), (1500, 1880)]


def test_a_well_split_session_gives_no_warnings():
    assert _split(GOOD, GOOD_SLIDES, [{'number': '1'}, {'number': '2'}]) == []


def test_a_short_talk_without_slides_or_speaker_is_reported():
    parts = GOOD + [('talk', 1900, 2050, 3, None, None)]
    out = _split(parts, GOOD_SLIDES)
    assert any('talk 3' in w and 'only 2.5 minutes' in w for w in out) and any('speaker was not identified' in w for w in out)
    long_without = _split([('talk', 0, 900, 1, 'Anna Berg', None)], [])
    assert any('has no slides in 15 minutes' in w for w in long_without)
    assert any('only 2 slides in 15 minutes' in w for w in _split([('talk', 0, 900, 1, 'Anna Berg', None)], [(10, 400), (400, 800)]))


def test_a_talk_without_speech_the_same_speaker_and_abstract_mismatch_are_reported():
    assert any('almost no speech' in w for w in _split(GOOD, GOOD_SLIDES, words_per_minute=5))
    cut = [('talk', 0, 900, 1, 'Anna Berg', None), ('talk', 900, 1800, 2, 'Prof. Anna Berg', None)]       # no titles: one talk cut in two
    assert any('talks 1 and 2 follow each other with the same speaker' in w for w in _split(cut, [(10, 800), (900, 1700)]))
    out = _split(GOOD, GOOD_SLIDES, [{'number': '1'}, {'number': '2'}, {'number': '3'}])
    assert len(out) == 1 and 'lists 3 oral abstracts' in out[0] and 'abstract 3' in out[0]


def test_a_slide_across_the_boundary_of_two_talks_is_reported():
    out = _split(GOOD, GOOD_SLIDES[:2] + [(600, 1400)] + GOOD_SLIDES[3:])
    assert any('across the boundary between talk 1 and talk 2' in w for w in out)
    none = _split([('moderation', 0, 100, None, None, None)], [])
    assert none == ['no talk was found in this session: the whole recording is taken as moderation or discussion']


def test_the_spoken_language_is_detected_over_windows_and_falls_back_when_unsure(monkeypatch, tmp_path):
    import types
    # what the recogniser answers for one stretch: (best language, its probability, probability of each language)
    said = lambda lang, p: (lang, p, [(lang, p)])
    answers = iter([said('de', 0.9), said('de', 0.8), said('en', 0.4), said('de', 0.95), said('de', 0.9)])

    class Model:
        def __init__(self, *a, **k):
            pass

        def detect_language(self, audio=None, vad_filter=True):
            return next(answers)
    monkeypatch.setitem(__import__('sys').modules, 'faster_whisper', types.SimpleNamespace(WhisperModel=Model))
    monkeypatch.setattr(vu, '_read_wav', lambda path: (np.zeros(16000 * 400, dtype=np.float32), 16000))
    language, confidence = vu.detect_language(tmp_path / 'a.wav')
    assert language == 'de' and 0.6 < confidence < 0.9
    unsure = iter([said('de', 0.3), said('en', 0.3), said('fr', 0.3), said('de', 0.3), said('en', 0.3)])
    Model.detect_language = lambda self, audio=None, vad_filter=True: next(unsure)
    assert vu.detect_language(tmp_path / 'a.wav')[0] == 'en'      # no language clear enough: the default


def test_a_speaker_who_chairs_or_gives_two_separate_talks_is_not_reported():
    from video_pipeline import VideoPipeline as V
    slides = [vu.SlideSegment(index=i, visits=[v]) for i, v in enumerate([(70, 300), (300, 600), (600, 880), (1010, 1300), (1300, 1500), (1500, 1880)])]
    talk_of = {i: {'_n': 1 if i < 3 else 2} for i in range(6)}
    segs = [{'start': t, 'end': t + 60, 'text': ' '.join(['word'] * 130)} for t in range(0, 1900, 60)]

    def warnings(between, title1='Keynote on ADC payloads', title2='Workshop on trial design'):
        mk = lambda t, a, b, n, ti=None: {'type': t, 'start': a, 'end': b, 'talk': n, 'speaker': 'Anna Berg', 'title': ti, 'abstract_number': None}
        ps = [mk('moderation', 0, 60, None), mk('talk', 60, 900, 1, title1)]
        if between:
            ps.append(mk(between, 900, 1000, 1 if between == 'qa' else None))
        ps.append(mk('talk', 1000 if between else 900, 1900, 2, title2))
        return V.split_warnings(ps, slides, talk_of, segs)
    assert warnings('moderation') == [] and warnings('qa') == []      # the chair's remarks, or the Q&A, lie between the two talks
    assert warnings(None) == []                                       # directly after each other, but different titles
    assert any('follow each other' in w for w in warnings(None, title2='Keynote on ADC payloads, part 2'))
    assert any('follow each other' in w for w in warnings(None, title1=None))      # a missing title is no reason to trust the split
