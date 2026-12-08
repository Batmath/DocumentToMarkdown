"""Tests of the repository itself: generated markdown and ingested documents are ignored, documentation is not, and nothing tracked is hidden.

These use `git check-ignore` on made-up paths (no file is created) and `git ls-files`, so they run in any clone.

Run: python -m pytest tests/test_repository_hygiene.py -v
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(shutil.which("git") is None or not (REPO_ROOT / ".git").exists(), reason="not a git checkout")


def git(*args):
    return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True)


def is_ignored(path: str) -> bool:
    return git("check-ignore", "-q", "--no-index", path).returncode == 0


GENERATED = [
    # talk pipeline output
    "talk_06_ED03_Doe_title_of_the_talk.md", "out/talk_52_MSMCB0701_Roe_another_title.md", "output_talks/anything.md", "processing_log.txt", "any/folder/processing_log.txt",
    "talks/INDEX.md", "talks/01_ED54_A.Poe_Some_title.md",
    # poster pipeline output, whatever the poster is called
    "poster_1494.md", "poster_00_004ee8353e.md", "poster_CT057_f76fd301.md", "poster_4312_07ec3923.md", "poster_LB027.md", "poster_XmAb808.md",
    "knowledge_base/poster_1.md", "knowledge_base/INDEX.md", "somewhere/INDEX.md",
    # the run's bookkeeping
    "ledger/plan.json", "superseded/x.md", "temp/anything_issues.md", "poster_knowledge_base_issues.md",
    # the collections and their source documents
    "conferences_mygpt/Talks/x.pdf", "All_Selected_Posters/p.pdf", "a/b/talk.pdf", "slides.pptx", "abstracts.xlsx", "notes.docx", "mail.msg", "mail.eml", "data.csv", "data.tsv",
    "examples/poster_1.md", "POSTER_PIPELINE_FINDINGS.md",
]

DOCUMENTATION_AND_CODE = [
    "README.md", "README_Talks.md", "README_Posters.md", "README_Patents.md", "README_Outlook.md", "README_Presentations.md", "setup.md",
    "talk_pipeline.py", "poster_pipeline.py", "poster_gateway.py", "poster_figure_labels.py", "requirements.txt", "doc2md.py", "paper_pipeline.py",
    "tests/test_talk_pipeline.py", "tests/test_poster_pipeline_markdown.py", "tests/test_poster_figure_labels.py", "tests/test_poster_gateway.py", "tests/test_repository_hygiene.py",
    "scripts/setup.ps1", "logo.svg", "docs/INDEX_NOTES.txt",
]


@pytest.mark.parametrize("path", GENERATED)
def test_generated_output_and_ingested_documents_are_ignored(path):
    assert is_ignored(path), f"{path} would be committed"


# The folders that hold the collections and the generated knowledge base are ignored as a whole, so a file in them is hidden
# even when its name is one no other rule matches (a note, a text export, a JSON file).
@pytest.mark.parametrize("path", [
    "conferences_mygpt/Talks/notes.md", "conferences_mygpt/x.txt", "knowledge_base/anything.md", "knowledge_base/talks/anything.txt",
    "All_Selected_Posters/readme.md", "All_Selected_Posters_split/manifest.json", "posters/a.md", "poster_out/a.md", "poster_x_debug/a.json",
])
def test_the_collection_and_knowledge_base_folders_are_ignored_whatever_the_file_is_called(path):
    assert is_ignored(path), f"{path} would be committed"


@pytest.mark.parametrize("path", DOCUMENTATION_AND_CODE)
def test_documentation_code_and_tests_are_not_ignored(path):
    assert not is_ignored(path), f"{path} is hidden by .gitignore"


def test_no_tracked_file_is_matched_by_the_ignore_rules():
    hidden = git("ls-files", "-ci", "--exclude-standard").stdout.split()
    assert hidden == [], f"tracked files that the ignore rules also match: {hidden}"


def test_no_generated_markdown_is_tracked():
    tracked = git("ls-files").stdout.split("\n")
    generated = [f for f in tracked if Path(f).name.startswith(("talk_", "poster_")) and f.endswith(".md")]
    generated += [f for f in tracked if Path(f).name in {"processing_log.txt", "INDEX.md"}]
    assert generated == []


def test_no_pdf_or_workbook_is_tracked():
    tracked = git("ls-files").stdout.split("\n")
    assert [f for f in tracked if f.lower().endswith((".pdf", ".xlsx", ".pptx", ".docx", ".msg", ".eml"))] == []
