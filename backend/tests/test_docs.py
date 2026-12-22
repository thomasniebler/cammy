"""The user documentation names things that exist: links, tasks, settings, gestures."""

import re
from pathlib import Path

import pytest

from cammy.common.config import CammyConfig
from cammy.common.types import GestureType

REPO = Path(__file__).resolve().parents[2]
DOCS = [REPO / "README.md", *sorted((REPO / "docs").glob("*.md"))]


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _anchors(path: Path) -> set:
    """The anchors GitHub gives the headings of a file."""
    without_code = re.sub(r"^```.*?^```", "", _text(path), flags=re.M | re.S)
    headings = re.findall(r"^#+ +(.+?) *$", without_code, flags=re.M)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_links_between_documents_resolve(doc):
    broken = []
    for target in re.findall(r"\]\((?!https?:)([^)\s]+)\)", _text(doc)):
        file, _, anchor = target.partition("#")
        path = (doc.parent / file) if file else doc
        if not path.exists() or (anchor and anchor not in _anchors(path)):
            broken.append(target)
    assert not broken


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_named_tasks_exist(doc):
    tasks = set(re.findall(r"^  ([\w-]+):$", _text(REPO / "Taskfile.yml"), flags=re.M))
    named = set(re.findall(r"(?:^|`)task ([a-z][\w-]*)", _text(doc), flags=re.M))
    assert named <= tasks


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_named_settings_exist(doc):
    config = CammyConfig().to_dict()
    named = re.findall(rf"`({'|'.join(config)})\.(\w+)", _text(doc))
    assert not [f"{section}.{key}" for section, key in named if key not in config[section]]


def test_gestures_to_choose_in_the_manual_exist():
    named = re.findall(r"`(\w+)`", " ".join(
        line for line in _text(REPO / "docs" / "MANUAL.md").splitlines()
        if "**Gesture Mappings** card" in line
    ))
    assert named
    assert set(named) <= {g.value for g in GestureType}
