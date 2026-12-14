
from pathlib import Path
from pypdf import PdfReader


def extract_text(file_path: str) -> str:
    """
    Extract text from PDF and TXT documents.

    Args:
        file_path: Path of the uploaded document.

    Returns:
        Extracted document text.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    file_extension = path.suffix.lower()

    if file_extension == ".pdf":
        reader = PdfReader(str(path))

        text = "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    elif file_extension == ".txt":
        text = path.read_text(encoding="utf-8")

    else:
        raise ValueError("Unsupported file type. Only PDF and TXT are allowed.")

    if not text.strip():
        raise ValueError("The document contains no extractable text.")

    return text.strip()
