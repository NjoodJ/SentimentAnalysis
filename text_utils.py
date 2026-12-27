import re


HTML_TAG_RE = re.compile(r"<[^>]+>")


def clean_review(text: str) -> str:
    text = HTML_TAG_RE.sub(" ", text or "")
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()
