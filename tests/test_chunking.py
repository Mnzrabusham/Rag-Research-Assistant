import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.chunking import chunk_text


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n\n  ") == []


def test_short_paragraphs_become_individual_chunks():
    text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
    chunks = chunk_text(text, max_chars=800)
    assert len(chunks) == 3
    assert chunks[0].text == "First paragraph."
    assert chunks[0].id == 1


def test_long_paragraph_is_split_with_overlap():
    long_paragraph = "word " * 400  # ~2000 chars, well over max_chars
    chunks = chunk_text(long_paragraph, max_chars=800, overlap=100)
    assert len(chunks) > 1
    # verify overlap: end of chunk 1 should reappear near start of chunk 2
    tail_of_first = chunks[0].text[-50:]
    assert tail_of_first[:20] in chunks[1].text


def test_chunk_ids_are_sequential():
    text = "\n\n".join(f"Paragraph {i}." for i in range(5))
    chunks = chunk_text(text)
    assert [c.id for c in chunks] == [1, 2, 3, 4, 5]


if __name__ == "__main__":
    test_empty_text_returns_no_chunks()
    test_short_paragraphs_become_individual_chunks()
    test_long_paragraph_is_split_with_overlap()
    test_chunk_ids_are_sequential()
    print("All chunking tests passed.")
