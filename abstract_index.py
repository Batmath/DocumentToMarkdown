"""Index of a conference abstract book (PDF), used to name the talks in a session video and to add their published abstract.

The ENA abstract book (European Journal of Cancer supplement) prints each abstract as a header line with its number and a kind line
("Oral", "Poster", "Poster in the Spotlight"), then the title, the authors, the numbered affiliations and the body (Background, Methods,
Results, Conclusions, then Conflict of interest). Session headings ("Plenary Session 3: Proffered Papers: Clinical Trials") stand on their
own lines before the first abstract of the session, and section banners ("ORAL ABSTRACT SESSION", "ORAL LATE-BREAKING ABSTRACTS") before
the sessions. The index keeps, per abstract: number, kind, section, session, title, authors, affiliations and text.

Run on its own to build and check the index:
    python abstract_index.py "<abstract book.pdf>" [--session "Plenary Session 3 Proffered Papers"]
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional

HEADER_RE = re.compile(r'^(?P<num>\d{1,4}(?:LBA)?(?:\s*-\s*[A-Z]{1,3}-\d{1,4})?)\s*$')
KIND_RE = re.compile(r'^(Oral|Poster in the Spotlight|Poster|Mini Oral|Late[- ]Breaking Poster)\s*$', re.I)
SESSION_RE = re.compile(r'^(Plenary Session \d+|Posters? in the Spotlight\s*-\s*Session \d+|Poster Session \d+|Workshop \d+|'
                        r'Mini[- ]Oral Session \d+|Proffered Papers? Session \d+)\b.*$', re.I)
BANNER_RE = re.compile(r'^[A-Z][A-Z \-&]{8,}$')
AFFIL_RE = re.compile(r'^\d{1,2}(?:,\d{1,2})*\s+\S')
BODY_RE = re.compile(r'^(Background|Introduction|Purpose|Methods?|Materials and Methods|Results?|Conclusions?|Objectives?|Aims?)\s*:', re.I)
PAGE_NOISE_RE = re.compile(r'^(Contents lists available at ScienceDirect|European Journal of Cancer|journal homepage:.*|'
                           r'\d+(th|st|nd|rd) EORTC-NCI-AACR Symposium.*|Therapeutics, \d+.*|S\d{1,4}|\d{1,4})\s*$')


def _clean(text: str) -> str:
    text = unicodedata.normalize('NFKC', text)
    return text.replace('­', '').replace('�', '-')


def _join(lines: List[str]) -> str:
    """Join wrapped lines into prose, undoing hyphenation at line ends."""
    out = ''
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        if out.endswith('-') and ln[:1].islower():
            out = out[:-1] + ln
        else:
            out = (out + ' ' + ln) if out else ln
    return re.sub(r'\s+', ' ', out).strip()


def _styled_lines(pdf: Path) -> List[Dict[str, Any]]:
    """Every text line of the book with its page and style: 'bold', 'italic' or 'plain' (from the line's main font), and its size.
    Running heads (the journal name and symposium line at the foot of each page, page numbers) are left out."""
    import fitz
    out = []
    with fitz.open(str(pdf)) as doc:
        for pno, page in enumerate(doc, 1):
            for block in page.get_text('dict')['blocks']:
                for line in block.get('lines', []):
                    spans = [sp for sp in line['spans'] if sp['text'].strip()]
                    if not spans:
                        continue
                    text = _clean(''.join(sp['text'] for sp in line['spans'])).strip()
                    main = max(spans, key=lambda sp: len(sp['text']))
                    font = main['font']
                    style = 'bold' if 'Bold' in font else 'italic' if 'Italic' in font else 'plain'
                    size = round(main['size'], 1)
                    if (size < 7.0 and style != 'plain') or size >= 12 or (style != 'bold' and PAGE_NOISE_RE.match(text)):
                        continue
                    out.append({'page': pno, 'text': text, 'style': style, 'size': size,
                                'lead_small': spans[0]['size'] < 6.5 and spans[0]['text'].strip().isdigit()})
    return out


def parse_book(pdf: Path) -> List[Dict[str, Any]]:
    """Read the abstract book into a list of abstracts, in book order.

    An abstract starts with two bold lines, its number and its kind ("1" / "Oral", "20 - PB-001" / "Poster in the Spotlight"). Then come
    the title (bold), the authors (plain, with affiliation numbers), the affiliations (italic, each after a small superscript number), the
    body (plain, with bold run-in headings) and the conflict of interest statement."""
    lines = _styled_lines(pdf)
    abstracts: List[Dict[str, Any]] = []
    section, session = '', ''
    pending_session: List[str] = []
    cur: Optional[Dict[str, Any]] = None
    phase = ''
    i, n = 0, len(lines)
    while i < n:
        ln = lines[i]
        s = ln['text']
        nxt = lines[i + 1] if i + 1 < n else None
        if ln['style'] == 'bold' and HEADER_RE.match(s) and nxt and nxt['style'] == 'bold' and KIND_RE.match(nxt['text']):
            if cur:
                abstracts.append(_finish(cur))
            if pending_session:
                session, pending_session = _join(pending_session), []
            num = s.split(' - ')[0].replace(' ', '')
            cur = {'number': num, 'label': s, 'kind': nxt['text'], 'section': section, 'session': session, 'page': ln['page'],
                   'title': [], 'authors': [], 'affiliations': [], 'body': []}
            phase = 'title'
            i += 2
            continue
        if ln['style'] == 'bold' and ln['size'] >= 9.5:
            # a section banner or a session heading (larger bold type than the abstracts)
            if BANNER_RE.match(s):
                section = s.title()
                pending_session = []
            else:
                pending_session.append(s)
            i += 1
            continue
        if cur is None:
            i += 1
            continue
        if phase == 'title':
            if ln['style'] == 'bold':
                cur['title'].append(s)
            else:
                phase = 'authors'
        if phase == 'authors':
            if ln['style'] == 'italic' or ln['lead_small']:
                phase = 'affiliations'
            elif ln['style'] == 'bold' and BODY_RE.match(s):
                phase = 'body'
            else:
                cur['authors'].append(s)
        if phase == 'affiliations':
            if ln['style'] == 'italic' or ln['lead_small']:
                if ln['lead_small'] or not cur['affiliations']:
                    cur['affiliations'].append([s])
                else:
                    cur['affiliations'][-1].append(s)
            else:
                phase = 'body'
        if phase == 'body':
            cur['body'].append(s)
        i += 1
    if cur:
        abstracts.append(_finish(cur))
    return abstracts


def _finish(cur: Dict[str, Any]) -> Dict[str, Any]:
    text = _join(cur.pop('body'))
    text = re.split(r'\s*https?://doi\.org/\S+', text)[0]
    parts = re.split(r'\b(Conflict of interest|Clinical trial identification|Legal entity responsible for the study|Funding)\s*:', text, maxsplit=1)
    authors = _join(cur['authors'])
    cur.update({
        'title': _join(cur['title']),
        'authors': authors,
        'affiliations': [_join(a) for a in cur['affiliations']],
        'abstract_text': parts[0].strip(),
        'presenting_author': _first_author(authors),
    })
    return cur


def _first_author(authors: str) -> str:
    first = authors.split(',')[0]
    return re.sub(r'[\d\s]+$', '', first).strip()


# ── lookup ───────────────────────────────────────────────────────────────────────────────────
def _norm(text: str) -> str:
    text = unicodedata.normalize('NFKD', text.lower())
    text = ''.join(c for c in text if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9]+', ' ', text).strip()


def session_score(video_name: str, book_session: str) -> float:
    """How well a session heading from the book matches the session named in a video file name (0 to 1).
    A matching session number (Plenary Session 3 = Plenary 3) counts most."""
    v, b = _norm(video_name), _norm(book_session)
    if not b:
        return 0.0
    num_v = re.search(r'(plenary|workshop|session)\s*(?:session\s*)?(\d+)', v)
    num_b = re.search(r'(plenary|workshop|session)\s*(?:session\s*)?(\d+)', b)
    score = SequenceMatcher(None, v, b).ratio() * 0.5
    if num_v and num_b:
        same_kind = num_v.group(1) == num_b.group(1) or {'plenary', 'session'} >= {num_v.group(1), num_b.group(1)}
        if num_v.group(2) == num_b.group(2) and same_kind:
            score += 0.5
        else:
            score -= 0.3
    return max(0.0, min(1.0, score))


class AbstractIndex:
    """The parsed book, cached as JSON next to the output so that it is parsed once."""

    def __init__(self, abstracts: List[Dict[str, Any]], source: str = ''):
        self.abstracts = abstracts
        self.source = source

    @classmethod
    def load(cls, pdf: Path, cache: Optional[Path] = None) -> 'AbstractIndex':
        if cache and cache.exists():
            data = json.loads(cache.read_text(encoding='utf-8'))
            if data.get('source') == str(pdf) and data.get('mtime') == pdf.stat().st_mtime:
                return cls(data['abstracts'], str(pdf))
        abstracts = parse_book(pdf)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({'source': str(pdf), 'mtime': pdf.stat().st_mtime, 'abstracts': abstracts},
                                        ensure_ascii=False, indent=1), encoding='utf-8')
        return cls(abstracts, str(pdf))

    def sessions(self) -> List[str]:
        seen = []
        for a in self.abstracts:
            if a['session'] and a['session'] not in seen:
                seen.append(a['session'])
        return seen

    def for_session(self, video_name: str, min_score: float = 0.6, oral_only: bool = True) -> List[Dict[str, Any]]:
        """Abstracts of the book sessions that match the session in a video's file name. Empty for sessions the book does not cover
        (workshops, lectures and invited talks have no abstract)."""
        scored = [(session_score(video_name, s), s) for s in self.sessions()]
        keep = {s for sc, s in scored if sc >= min_score}
        return [a for a in self.abstracts if a['session'] in keep and (not oral_only or a['kind'].lower().startswith('oral'))]

    def get(self, number: str) -> Optional[Dict[str, Any]]:
        number = (number or '').replace(' ', '').upper()
        for a in self.abstracts:
            if a['number'].upper() == number:
                return a
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pdf')
    ap.add_argument('--session', help='show the abstracts matched to this video session name')
    args = ap.parse_args()
    idx = AbstractIndex(parse_book(Path(args.pdf)), args.pdf)
    kinds: Dict[str, int] = {}
    for a in idx.abstracts:
        kinds[a['kind']] = kinds.get(a['kind'], 0) + 1
    print(f"{len(idx.abstracts)} abstracts: {kinds}")
    for s in idx.sessions():
        print(f"  {sum(1 for a in idx.abstracts if a['session'] == s):4d}  {s}")
    if args.session:
        for a in idx.for_session(args.session):
            print(f"[{a['number']}] {a['title'][:90]} | {a['presenting_author']}")


if __name__ == '__main__':
    main()
