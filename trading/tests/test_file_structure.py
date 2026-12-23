"""file_structure.md on the main page of the repository names every file of this project, with one sentence each. This fails when a file was added, moved or deleted without saying so there."""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]; PAGE = ROOT / "file_structure.md"


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="needs the whole repository")
def test_every_file_has_its_sentence():
    rows = re.findall(r"^\| \[[^\]]+\]\(([^)]+)\) \| (.+) \|$", PAGE.read_text(), re.M); names = [p for p, _ in rows]; listed = {p for p in names if p.startswith("trading/")}
    files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "trading"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines(); real = {p for p in files if (ROOT / p).exists() and not p.endswith(".DS_Store")}
    assert not real - listed, "file_structure.md does not say what these files do"
    assert not listed - real, "file_structure.md names files that no longer exist"
    assert len(names) == len(set(names)) and all(len(text) > 12 and text.endswith(".") for _, text in rows)


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="needs the whole repository")
def test_the_overview_shows_every_folder():
    tree = PAGE.read_text().split("```")[1]; folders = {p.parent for p in map(Path, re.findall(r"\]\((trading/[^)]+)\)", PAGE.read_text()))}
    assert not [f for f in folders if f"── {f.name}/" not in tree]
