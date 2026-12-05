from pathlib import Path


def test_manuscript_has_no_en_or_em_dash():
    root = Path("paper")
    for path in list(root.rglob("*.tex")) + list(root.rglob("*.md")) + list(root.rglob("*.bib")):
        text = path.read_text(encoding="utf-8")
        assert "\u2013" not in text, f"en dash found in {path}"
        assert "\u2014" not in text, f"em dash found in {path}"
