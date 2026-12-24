
import re


def split_sentences(text: str) -> list[str]:
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def create_chunks(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100
) -> list[str]:

    if not text or not text.strip():
        raise ValueError("Input text cannot be empty.")

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be non-negative and smaller than chunk size.")

    sentences = split_sentences(text)

    chunks = []
    current_chunk = []

    for sentence in sentences:
        candidate = " ".join(current_chunk + [sentence])

        if len(candidate) <= chunk_size:
            current_chunk.append(sentence)

        else:
            if current_chunk:
                chunks.append(" ".join(current_chunk))

                overlap_sentences = []
                overlap_length = 0

                for previous_sentence in reversed(current_chunk):
                    extra_length = len(previous_sentence) + (1 if overlap_sentences else 0)

                    if overlap_length + extra_length <= overlap:
                        overlap_sentences.insert(0, previous_sentence)
                        overlap_length += extra_length
                    else:
                        break

                current_chunk = overlap_sentences

                if len(" ".join(current_chunk + [sentence])) <= chunk_size:
                    current_chunk.append(sentence)
                else:
                    current_chunk = [sentence]

            else:
                current_chunk = [sentence]

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks
