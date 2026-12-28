"""The documents must come from saved results, and their links must work."""
import json
import re

import pytest

from src import report
from src.utils.runs import ROOT

DOCUMENTS = [ROOT / "README.md", ROOT / "AUDIT.md", *sorted((ROOT / "docs").glob("*.md"))]


def test_documents_match_the_saved_results():
    report.main(check=True)


def test_templates_contain_no_typed_results():
    """Percentages, decimals and thousands must arrive through [[placeholders]]."""
    allowed = {
        "from 100% to",           # the full model, asserted below
        "more than 1% of the",    # definition of a live neuron
        "step 1,000", "step 50,000", "3.10 to 3.12"}
    for path in sorted((ROOT / "templates").glob("*.md")):
        text = re.sub(r"```.*?```|`[^`]*`|\]\([^)]*\)|https?://\S+", " ",
                      path.read_text(encoding="utf-8"), flags=re.S)
        for phrase in allowed:
            text = text.replace(phrase, " ").replace(phrase.replace(" ", "\n"), " ")
        assert not re.findall(r"\d+(?:\.\d+)?\s*%|\d+\.\d+|\d,\d{3}", text), path.name
    assert report.values()["main_final_val"] == "100%"


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda p: p.name)
def test_local_links_exist(path):
    text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
    text = text.replace(f"{report.REPO}/blob/main/", "../" if path.parent.name == "docs" else "")
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if not target.startswith(("http", "#")):
            assert (path.parent / target.split("#")[0]).exists(), target


def test_notebook_refers_to_real_files():
    cells = json.loads((ROOT / "notebooks/colab_demo.ipynb").read_text(encoding="utf-8"))["cells"]
    source = "".join("".join(c["source"]) for c in cells)
    scripts = set(re.findall(r"src/[\w/]+\.py", source))
    assert len(scripts) == 2 and all((ROOT / s).is_file() for s in scripts)
    assert "colab_demo.ipynb" in (ROOT / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("value,text", [
    (1.0, "100%"), (0.99985, ">99.9%"), (0.9, "90.0%"), (0.0002, "<0.1%"), (0.0, "0.0%")])
def test_percentages_never_round_up_to_perfect(value, text):
    assert report.pct(value) == text
