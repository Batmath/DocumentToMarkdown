"""Unit tests for poster_figure_labels: reading and formatting figure and panel labels.

All labels are invented. Nothing here reads a document.

Run: python -m pytest tests/test_poster_figure_labels.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from poster_figure_labels import parse_analysis_label, parse_analysis_labels, unit_label  # noqa: E402


class TestUnitLabel:
    def test_number_alone(self):
        assert unit_label(2) == "2"

    def test_letter_panel_is_attached(self):
        assert unit_label(2, "a") == "2A"
        assert unit_label(2, "B") == "2B"

    def test_roman_panel_is_in_brackets(self):
        assert unit_label(2, "ii") == "2(ii)"
        assert unit_label(2, "IV") == "2(iv)"

    def test_numeric_panel_is_in_brackets(self):
        assert unit_label(3, "1") == "3(1)"

    def test_wrapped_panel_is_unwrapped(self):
        assert unit_label(2, "(c)") == "2C"

    def test_empty_panel_means_whole_figure(self):
        assert unit_label(4, None) == "4"
        assert unit_label(4, "") == "4"

    def test_number_given_as_string_or_whole_float(self):
        assert unit_label("5", "a") == "5A"
        assert unit_label(5.0) == "5"

    @pytest.mark.parametrize("bad", [0, -1, True, "x", None, 2.5])
    def test_invalid_number_raises(self, bad):
        with pytest.raises(ValueError):
            unit_label(bad)

    @pytest.mark.parametrize("bad_panel", ["!!", "ab1", "?"])
    def test_invalid_panel_raises(self, bad_panel):
        with pytest.raises(ValueError):
            unit_label(2, bad_panel)


class TestParseAnalysisLabel:
    def test_plain_number(self):
        assert parse_analysis_label("Figure 3") == (3, set())

    def test_number_with_letter(self):
        assert parse_analysis_label("Figure 2A") == (2, {"A"})

    def test_abbreviations_and_case(self):
        assert parse_analysis_label("fig. 4b") == (4, {"B"})

    def test_panel_list_in_brackets(self):
        assert parse_analysis_label("Figure 2 (A, B)") == (2, {"A", "B"})

    def test_letter_range_expands(self):
        assert parse_analysis_label("Figure 2 (A-C)") == (2, {"A", "B", "C"})
        assert parse_analysis_label("Figure 2A-C") == (2, {"A", "B", "C"})

    def test_roman_range_expands(self):
        assert parse_analysis_label("Figure 2 (i-iii)") == (2, {"i", "ii", "iii"})

    def test_bare_panel_has_no_figure_number(self):
        assert parse_analysis_label("(B)") == (None, {"B"})

    def test_panel_of_a_figure(self):
        assert parse_analysis_label("Panel b of Figure 5") == (5, {"B"})

    def test_first_figure_of_a_compound_label(self):
        assert parse_analysis_label("Figure 1A and 2B") == (1, {"A"})

    def test_same_figure_panels_are_joined(self):
        assert parse_analysis_label("Figure 1A, 1C") == (1, {"A", "C"})

    @pytest.mark.parametrize("not_a_label", [
        "Table 2", "Supplementary Figure 1", "Extended Data Figure 3", "Logo", "Unnumbered", "Appendix 1",
        "", None, "  ", "2nd", "the results", "Figure 2.5",
    ])
    def test_things_that_are_not_figure_labels(self, not_a_label):
        assert parse_analysis_label(not_a_label) is None

    def test_prose_is_never_searched_for_a_digit(self):
        assert parse_analysis_label("shown in Figure 2") is None

    def test_float_label_that_is_whole(self):
        assert parse_analysis_label(3.0) == (3, set())

    def test_float_label_that_is_not_whole(self):
        assert parse_analysis_label(3.5) is None

    def test_a_letter_range_to_z(self):
        assert parse_analysis_label("Figure 1 (A-Z)") == (1, {chr(c) for c in range(ord("A"), ord("Z") + 1)})

    def test_a_runaway_numeric_range_is_not_expanded(self):
        # 1-500 would be 500 panels; the expansion is bounded, so only the two ends are kept
        number, panels = parse_analysis_label("Figure 1 (1-500)")
        assert number == 1
        assert panels == {"1", "500"}

    def test_a_numeric_range_within_the_bound_is_expanded(self):
        number, panels = parse_analysis_label("Figure 1 (1-4)")
        assert panels == {"1", "2", "3", "4"}


class TestParseAnalysisLabels:
    def test_each_figure_of_a_compound_is_kept_apart(self):
        assert parse_analysis_labels("Figure 1A and 2B") == [(1, {"A"}), (2, {"B"})]

    def test_single_label_gives_one_group(self):
        assert parse_analysis_labels("Figure 7") == [(7, set())]

    def test_nothing_parsed_gives_empty_list(self):
        assert parse_analysis_labels("Table 1") == []

    def test_returned_sets_are_copies(self):
        first = parse_analysis_labels("Figure 1A")
        first[0][1].add("Z")
        assert parse_analysis_labels("Figure 1A") == [(1, {"A"})]
