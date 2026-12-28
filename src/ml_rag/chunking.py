"""Page-aware E5 passages. All locators use half-open Unicode offsets."""

from dataclasses import dataclass

from .embeddings import PASSAGE_PREFIX, embed_passages, get_model


@dataclass(frozen=True)
class Page:
    page: int
    start: int
    end: int


def _spans(text: str, pages: list[Page]):
    if not pages:
        yield None, 0, len(text)
        return
    cursor = previous = 0
    for page in pages:
        if not (previous < page.page and cursor <= page.start <= page.end <= len(text)):
            raise ValueError("Invalid page offsets")
        if text[cursor : page.start].strip():
            raise ValueError("Unmapped text between pages")
        yield page.page, page.start, page.end
        previous, cursor = page.page, page.end
    if text[cursor:].strip():
        raise ValueError("Unmapped text after last page")


def split_text(text: str, pages: list[Page], *, size: int = 384, overlap: int = 48) -> list[dict]:
    model = get_model()
    tokenizer = model.tokenizer
    prefix_tokens = len(tokenizer.encode(PASSAGE_PREFIX))
    if not 0 <= overlap < size <= model.max_seq_length - prefix_tokens:
        raise ValueError("Invalid chunk size or overlap")

    chunks = []
    for page, start, end in _spans(text, pages):
        part = text[start:end]
        if not part.strip():
            continue
        offsets = tokenizer(
            part, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )["offset_mapping"]
        if not offsets:
            raise ValueError("Text cannot be tokenized")
        i = 0
        while i < len(offsets):
            j = min(i + size, len(offsets))
            left = start + offsets[i][0] if i else start
            right = start + offsets[j][0] if j < len(offsets) else end
            passage = text[left:right]
            # Re-tokenizing at a word boundary can change the number of subwords.
            if len(tokenizer.encode(PASSAGE_PREFIX + passage)) > model.max_seq_length:
                raise ValueError("Passage would be truncated by the model")
            locator = {"start_char": left, "end_char": right}
            if page is not None:
                locator["page"] = page
            if passage.strip():
                chunks.append(
                    {
                        "ordinal": len(chunks),
                        "locator": locator,
                        "text": passage,
                        "token_count": len(tokenizer.encode(passage, add_special_tokens=False)),
                    }
                )
            if j == len(offsets):
                break
            i = j - overlap
    return chunks


def build_chunks(text: str, pages: list[Page]) -> list[dict]:
    chunks = split_text(text, pages)
    if chunks:
        vectors = embed_passages([c["text"] for c in chunks])
        for chunk, vector in zip(chunks, vectors, strict=True):
            chunk["embedding"] = vector
    return chunks
