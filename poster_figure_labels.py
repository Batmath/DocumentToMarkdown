"""Parse and format poster figure and panel labels."""

from __future__ import annotations

import re

__all__ = ["parse_analysis_label", "parse_analysis_labels", "unit_label"]

_PREFIX = re.compile(
    r"(?:figures?|figs?\.?|graphs?|panels?|images?|charts?|plates?|subfigures?|"
    r"figura|abbildung|no\.?)\s*(?:no\.?\s*)?(?:[#_]\s*)?", re.I)
_EXCLUDED = re.compile(
    r"^(?:tables?\b|logos?\b|supplement(?:ary|al)?\b|suppl\.?\b|"
    r"extended\s+data\b|online\b|appendix\b|unnumbered\b)", re.I)
_ROMAN = re.compile(r"[ivxlcdm]+", re.I)
_CONNECTOR = re.compile(r"\s*(?:([/,&+;\-–—])|\b(and|or|to)\b)\s*", re.I)


def _clean_label(value):
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, float):
        if not value.is_integer():
            return ""
        value = int(value)
    if not isinstance(value, (str, int)):
        return ""
    text = str(value).strip().strip("*` ")
    text = re.sub(r"^#{1,6}\s+", "", text)
    # Only remove balanced outer wrappers, not panel parentheses in 2(ii).
    while len(text) > 1 and (text[0], text[-1]) in {("(", ")"), ("[", "]")}:
        text = text[1:-1].strip()
    return text


def _panel(value):
    text = str(value).strip()
    if text[:1] in "([" and text[-1:] in ")]" and len(text) > 1:
        text = text[1:-1].strip()
    if text.isdigit() and int(text) > 0:
        return str(int(text))
    if len(text) == 1 and text.isascii() and text.isalpha():
        if text in "ivx":
            return text.lower()
        return text.upper()
    if len(text) > 1 and _ROMAN.fullmatch(text):
        return text.lower()
    return None


def unit_label(number, panel=None) -> str:
    """Format a numbered unit: 2, 2A, 2(1), 2(ii).

    Single uppercase letters are alphabetic; lowercase i/v/x denote Roman
    tokens. Multi-letter Roman tokens are lowercase regardless of input case.
    Invalid numbers or panel tokens raise ValueError instead of inventing labels.
    """
    if isinstance(number, bool):
        raise ValueError("A figure number must be a positive integer")
    try:
        n = int(number)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("A figure number must be a positive integer") from exc
    if n <= 0 or (isinstance(number, float) and number != n):
        raise ValueError("A figure number must be a positive integer")
    if panel is None or panel == "":
        return str(n)
    token = _panel(panel)
    if token is None:
        raise ValueError("A panel must be an A-Z letter, positive number, or Roman token")
    return f"{n}{token}" if len(token) == 1 and token.isupper() else f"{n}({token})"


def _roman_number(token):
    values = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
    result, last = 0, 0
    for ch in reversed(token):
        value = values[ch]
        result += -value if value < last else value
        last = max(last, value)
    return result


def _roman_token(number):
    result = ""
    for value, token in ((1000, "m"), (900, "cm"), (500, "d"), (400, "cd"),
                         (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
                         (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        count, number = divmod(number, value)
        result += token * count
    return result


def _range(start, end):
    if start is None or end is None:
        return []
    if start.isdigit() and end.isdigit():
        a, b, convert = int(start), int(end), str
    elif len(start) == len(end) == 1 and start.isupper() and end.isupper():
        a, b, convert = ord(start), ord(end), chr
    elif _ROMAN.fullmatch(start) and _ROMAN.fullmatch(end) and start.islower() and end.islower():
        a, b, convert = _roman_number(start), _roman_number(end), _roman_token
    else:
        return []
    # Bounded expansion also protects callers against accidental enormous ranges.
    return [convert(i) for i in range(a, b + 1)] if 0 <= b - a <= 100 else []


def _panel_expression(text):
    """Read the contents of a panel bracket, including A/B and i-iii."""
    parts = re.split(r"\s*([/,&+;\-–—]|\band\b|\bor\b|\bto\b)\s*", text, flags=re.I)
    first = _panel(parts[0])
    if first is None:
        return None
    panels, previous = {first}, first
    for i in range(1, len(parts), 2):
        token = _panel(parts[i + 1])
        if token is None:
            return None
        panels.add(token)
        if parts[i].lower() in {"-", "–", "—", "to"}:
            panels.update(_range(previous, token))
        previous = token
    return panels


def _atom(text, position=0, inherited=None, *, first=False):
    """Read exactly one anchored label, never search prose for a digit."""
    position += len(text[position:]) - len(text[position:].lstrip())
    prefix = _PREFIX.match(text, position)
    panel_prefix = bool(prefix and re.match(r"(?:sub)?panels?\b", prefix.group(), re.I))
    if prefix:
        position = prefix.end()
    if text[position:position + 1] == "#":
        position += 1
    position += len(text[position:]) - len(text[position:].lstrip())
    # Wrapped bare panels are distinct from an explicitly numbered figure.
    bracket = re.match(r"[([]\s*([^\])]+)\s*[)\]]", text[position:])
    if bracket:
        inside = bracket.group(1).strip()
        if not inside.isdigit() or panel_prefix or (not first and not prefix):
            panels = _panel_expression(inside)
            if panels is not None:
                return inherited, panels, position + bracket.end()
        nested = _atom(inside, inherited=inherited, first=first)
        if nested and nested[2] == len(inside):
            return nested[0], nested[1], position + bracket.end()
        return None
    number = re.match(r"[1-9]\d*", text[position:])
    if number:
        n, end = int(number.group()), position + number.end()
        if re.match(r"\.\d", text[end:]):
            return None
        panels = set()
        suffix = re.match(r"[A-Za-z](?![A-Za-z0-9])", text[end:])
        if suffix:
            panels.add(_panel(suffix.group().upper()))
            end += suffix.end()
        elif end < len(text) and text[end].isalpha():
            return None  # 2nd, 2ABC and similar prose are not labels.
        else:
            dotted = re.match(r"[._]\s*([A-Za-z])(?=\s*(?:$|[:;,.]))", text[end:])
            if dotted:
                return n, {_panel(dotted.group(1).upper())}, end + dotted.end()
            group = re.match(r"\s*[([]\s*([^\])]+)\s*[)\]]", text[end:])
            if group:
                found = _panel_expression(group.group(1))
                if found:
                    panels, end = found, end + group.end()
            else:
                spaced = re.match(r"\s+([A-Za-z])(?=\s*(?:$|[/,&+;\-–—]))", text[end:])
                if spaced:
                    panels.add(_panel(spaced.group(1).upper()))
                    end += spaced.end()
        return n, panels, end
    bare = re.match(r"(?:[ivxlcdm]{2,}|[A-Za-z])(?=\s*(?:$|[/,&+;\-–—:.)]))", text[position:], re.I)
    if bare:
        token = _panel(bare.group())
        if token:
            return inherited, {token}, position + bare.end()
    return None


def _labels(label):
    text = _clean_label(label)
    if not text or _EXCLUDED.match(text):
        return []
    owned = re.fullmatch(
        r"(?:sub[- ]?)?panels?\s+([A-Za-z](?:\s*[-–—/,;&+]\s*[A-Za-z])*)"
        r"\s+(?:of|in)\s+fig(?:ure)?\.?\s*([1-9]\d*)", text, re.I
    )
    if owned:
        text = f"Figure {owned.group(2)} ({owned.group(1)})"
    first = _atom(text, first=True)
    if first is None:
        return []
    result = [(first[0], first[1])]
    previous, end = first, first[2]
    while (connector := _CONNECTOR.match(text, end)) is not None:
        following = _atom(text, connector.end(), inherited=previous[0])
        if following is None:
            break
        n, panels, end = following
        if connector.group().strip().lower() in {"-", "–", "—", "to"} and n == previous[0]:
            if len(previous[1]) == len(panels) == 1:
                panels = panels | set(_range(next(iter(previous[1])), next(iter(panels))))
        result.append((n, panels))
        previous = following
    return result


def parse_analysis_labels(label) -> list[tuple[int | None, set[str]]]:
    """Read every explicitly named figure/panel group in a compound label."""
    return [(number, set(panels)) for number, panels in _labels(label)]


def parse_analysis_label(label) -> tuple[int | None, set[str]] | None:
    """Return the first figure and its explicitly named panels, or None.

    Bare panels return (None, panels). In a multifigure compound, only panels
    belonging to the first figure are returned. Ranges expand only within one
    figure and one token family. Non-label prose, supplementary items and tables
    are rejected.
    """
    labels = _labels(label)
    if not labels:
        return None
    number = labels[0][0]
    return number, set().union(*(panels for n, panels in labels if n == number))
