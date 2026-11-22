import pytest

from rag.chunkers import CHUNKERS, chunk_corpus, chunk_fixed, chunk_heading, chunk_paragraph

DOC = """# Store Policy

Intro line.

## Exchanges

You can exchange within 30 days.

Day 30 still counts.

## Shipping

### Express

Arrives in 1-2 days.
"""


def test_fixed_windows_overlap():
    chunks = chunk_fixed("d", "abcdefghij" * 10, size=40, overlap=10)
    assert [len(c.text) for c in chunks[:2]] == [40, 40]
    assert chunks[0].text[-10:] == chunks[1].text[:10]      # the overlap


def test_fixed_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_fixed("d", "text", size=10, overlap=10)


def test_paragraph_merges_small_paragraphs_up_to_limit():
    chunks = chunk_paragraph("d", DOC, max_chars=60)
    assert all(len(c.text) <= 60 for c in chunks)
    assert len(chunks) < len([p for p in DOC.split("\n\n") if p.strip()])


def test_heading_keeps_heading_path_in_text():
    chunks = chunk_heading("d", DOC)
    by_section = {c.section: c for c in chunks}
    assert set(by_section) == {"Store Policy", "Store Policy > Exchanges",
                               "Store Policy > Shipping > Express"}
    express = by_section["Store Policy > Shipping > Express"]
    assert express.text.startswith("Store Policy > Shipping > Express")   # context in the text
    assert "1-2 days" in express.text
    assert express.citation == "d: Store Policy > Shipping > Express"


def test_heading_section_stays_together():
    exchanges = [c for c in chunk_heading("d", DOC) if c.section.endswith("Exchanges")]
    assert len(exchanges) == 1 and "Day 30 still counts" in exchanges[0].text


def test_heading_splits_long_sections():
    long = "# T\n\n" + "\n\n".join(f"Paragraph {i} " + "x" * 200 for i in range(10))
    chunks = chunk_heading("d", long, max_chars=500)
    assert len(chunks) > 1 and all(c.section == "T" for c in chunks)


@pytest.mark.parametrize("strategy", list(CHUNKERS))
def test_real_corpus_chunks_have_unique_ids_and_text(strategy):
    chunks = chunk_corpus(strategy)
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(c.text.strip() for c in chunks)
    assert {c.doc for c in chunks} == {"exchange-policy", "returns-refunds", "shipping",
                                      "size-guide", "product-care", "faq"}
