from pathlib import Path
import pandas as pd
from docx import Document, parts, text
from pypdf import PdfReader
from yaml import loader


def load_pdf(path):
    # read pdf file, extract text from each page, return as list of dicts
    reader = PdfReader(str(path))
    records = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        records.append({"text": text, "page": page_no})
    return records


def load_docx(path):
    # read docx file, extract text from paragraphs and tables, return as list of dicts
    doc = Document(str(path))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return [{"text": "\n".join(parts), "page": None}]


def load_text(path):
    # read text file, return as list of dicts
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    return [{"text": text, "page": None}]


def load_csv(path, rows_per_record=20):
    # read csv file, return as list of dicts with specified number of rows per record
    df = pd.read_csv(path)
    records = []
    for start in range(0, len(df), rows_per_record):
        block = df.iloc[start:start + rows_per_record]
        lines = [
        ", ".join(f"{col}: {val}" for col, val in row.items())
        for _, row in block.iterrows()
        ]
        records.append({"text": "\n".join(lines), "page": None})
    return records

LOADERS = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".txt": load_text,
    ".md": load_text,
    ".csv": load_csv,
}


def load_file(path):
    # determine the appropriate loader based on file extension and load the file
    loader = LOADERS.get(Path(path).suffix.lower())
    if loader is None:
        return []
    return loader(path)


# if __name__ == "__main__":
#     # ek ek file load karke dekho
#     recs = load_file("../data/raw/markdown/0a61a353b1ea9fd9b8f63b60239634ca3007d58f.md")
#     print(len(recs), "records")
#     print(recs[0]["page"])
#     print(recs[0]["text"][:300])