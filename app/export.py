"""Build a ZIP bundle of all generated pieces."""
from __future__ import annotations

import io
import zipfile
from typing import Mapping

from .agents.content_agents import PieceResult

# Filenames + extensions per piece key.
FILENAMES: dict[str, str] = {
    "linkedin": "linkedin_post.txt",
    "twitter": "twitter_thread.txt",
    "blog": "blog_post.md",
    "youtube": "youtube_script.txt",
    "_brief": "research_brief.md",
}


def build_zip(results: Mapping[str, PieceResult]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for key, piece in results.items():
            fname = FILENAMES.get(key, f"{key}.txt")
            zf.writestr(fname, piece.content or "")
    buf.seek(0)
    return buf.read()
