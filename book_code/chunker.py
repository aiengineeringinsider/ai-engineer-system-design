def chunk(words: list[str], size: int, overlap: int) -> list[list[str]]:
    if not 0 <= overlap < size:
        raise ValueError("overlap must be smaller than size")
    step = size - overlap
    last = max(len(words) - overlap, 1)       # no last chunk that is only overlap
    return [words[i:i + size] for i in range(0, last, step)] if words else []
