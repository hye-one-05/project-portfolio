"""Run the original surface-normalization step on invented comment examples."""
import html
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from typing import Any

ZERO_WIDTH = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
URL = re.compile(r"(?:https?://|www\.)[^\s<>]+", re.IGNORECASE)


class _PlainHTML(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in {"br", "p", "div", "li", "tr", "hr"}:
            self.parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"p", "div", "li", "tr"}:
            self.parts.append(" ")


def normalize_text(text: str) -> str:
    """Remove markup/URLs/invisible controls; retain punctuation and lexical text."""
    parser = _PlainHTML()
    parser.feed(html.unescape(text))
    parser.close()
    plain = ZERO_WIDTH.sub("", "".join(parser.parts))
    # Keep sentence punctuation immediately after a URL instead of swallowing it.
    plain = URL.sub(lambda m: re.search(r"[.,!?;:。！？)\]}]+$", m.group()).group()
                    if re.search(r"[.,!?;:。！？)\]}]+$", m.group()) else " ", plain)
    return re.sub(r"\s+", " ", plain).strip()


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "examples" / "comments.json"
    for text in json.loads(path.read_text(encoding="utf-8")):
        print(normalize_text(text))
