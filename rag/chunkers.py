"""Chunking: splitting documents into passages that search can return.

Why chunk? Search returns passages, not whole documents.
- Too BIG: the passage contains the answer plus lots of noise. That wastes tokens,
  and the embedding (one vector per chunk) becomes a blurry "average" of many topics.
- Too SMALL: a passage loses its context ("Day 30 itself still counts", but day 30 of what?).

Three strategies, compared in evals/run_retrieval_eval.py:

1. fixed     - every N characters, with overlap. Simple, ignores structure, cuts
               mid-sentence. The usual baseline.
2. paragraph - split on blank lines, then merge small paragraphs up to a size limit.
               Respects natural boundaries, but loses the heading above it.
3. heading   - one chunk per markdown section, prefixed with its heading path
               ("Size Guide > Trail Runner"). Keeps context. Long sections are
               split by paragraph.

Sizes are in characters (about 4 characters per token in English) to keep it simple.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"


@dataclass(frozen=True)
class Chunk:
    id: str          # e.g. "size-guide#3"
    doc: str         # source file stem, e.g. "size-guide"
    section: str     # heading path, e.g. "Size Guide > Trail Runner" ("" if unknown)
    text: str        # what gets embedded and shown to the model

    @property
    def citation(self) -> str:
        return f"{self.doc}: {self.section}" if self.section else self.doc


def load_docs(folder: Path = KNOWLEDGE_DIR) -> dict[str, str]:
    """{doc name: markdown text} for every .md file, sorted for reproducibility."""
    return {p.stem: p.read_text() for p in sorted(folder.glob("*.md"))}


# ---------------------------------------------------------------- 1. fixed size

def chunk_fixed(doc: str, text: str, size: int = 500, overlap: int = 100) -> list[Chunk]:
    """Slide a window of `size` characters, stepping size - overlap. The overlap
    means a sentence cut at one boundary appears whole in the next chunk."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks, start, n = [], 0, 0
    while start < len(text):
        piece = text[start:start + size].strip()
        if piece:
            chunks.append(Chunk(f"{doc}#{n}", doc, "", piece))
            n += 1
        start += size - overlap
    return chunks


# ---------------------------------------------------------------- 2. paragraph

def _merge(parts: list[str], max_chars: int) -> list[str]:
    """Greedily join consecutive parts while the result stays under max_chars."""
    merged: list[str] = []
    for p in parts:
        if merged and len(merged[-1]) + len(p) + 2 <= max_chars:
            merged[-1] += "\n\n" + p
        else:
            merged.append(p)
    return merged


def chunk_paragraph(doc: str, text: str, max_chars: int = 600) -> list[Chunk]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return [Chunk(f"{doc}#{i}", doc, "", t)
            for i, t in enumerate(_merge(paragraphs, max_chars))]


# ---------------------------------------------------------------- 3. heading-aware

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


def chunk_heading(doc: str, text: str, max_chars: int = 900) -> list[Chunk]:
    """One chunk per section. The heading path is put INTO the chunk text, so the
    embedding knows that "runs half a size small" is about the Trail Runner."""
    sections: list[tuple[str, str]] = []      # (heading path, body)
    path: list[tuple[int, str]] = []          # stack of (level, title)
    last_end, last_path = 0, ""
    for m in HEADING.finditer(text):
        body = text[last_end:m.start()].strip()
        if body:
            sections.append((last_path, body))
        level, title = len(m.group(1)), m.group(2)
        path = [(lv, t) for lv, t in path if lv < level] + [(level, title)]
        last_path = " > ".join(t for _, t in path)
        last_end = m.end()
    tail = text[last_end:].strip()
    if tail:
        sections.append((last_path, tail))

    chunks: list[Chunk] = []
    for section, body in sections:
        parts = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        for piece in _merge(parts, max_chars):
            chunks.append(Chunk(f"{doc}#{len(chunks)}", doc, section, f"{section}\n\n{piece}"))
    return chunks


# ---------------------------------------------------------------- registry

CHUNKERS = {"fixed": chunk_fixed, "paragraph": chunk_paragraph, "heading": chunk_heading}


def chunk_corpus(strategy: str = "heading", folder: Path = KNOWLEDGE_DIR) -> list[Chunk]:
    fn = CHUNKERS[strategy]
    return [c for doc, text in load_docs(folder).items() for c in fn(doc, text)]


if __name__ == "__main__":
    # Show how each strategy cuts the same document.
    import sys

    doc = sys.argv[1] if len(sys.argv) > 1 else "size-guide"
    text = load_docs()[doc]
    for name, fn in CHUNKERS.items():
        chunks = fn(doc, text)
        sizes = [len(c.text) for c in chunks]
        print(f"\n{'=' * 70}\n{name}: {len(chunks)} chunks, "
              f"{min(sizes)}-{max(sizes)} chars (avg {sum(sizes) // len(sizes)})\n{'=' * 70}")
        for c in chunks[:4]:
            print(f"--- {c.id}  [{c.section or 'no section'}]\n{c.text[:260]}"
                  f"{' ...' if len(c.text) > 260 else ''}\n")
