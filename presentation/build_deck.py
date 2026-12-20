"""Build the self-contained slide deck.

Reads deck_source.html (figures linked as ../results/figures/*.png) and writes
progress_review.html with every figure embedded as a base64 data URI, so the
deck is a single file that opens in any browser, offline.

Run from the repository root:  uv run python presentation/build_deck.py
"""
import base64
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "deck_source.html"
OUT = HERE / "progress_review.html"


def embed(match: re.Match) -> str:
    path = (HERE / match.group(1)).resolve()
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'src="data:image/png;base64,{data}"'


html = re.sub(r'src="([^"]+\.png)"', embed, SRC.read_text(encoding="utf-8"))
OUT.write_text(html, encoding="utf-8")
print(f"wrote {OUT.name}: {OUT.stat().st_size / 1e6:.1f} MB")
