import json
from pathlib import Path

import faiss
import numpy as np
import yaml
from langchain_text_splitters import RecursiveCharacterTextSplitter

from embeddings.embedder import Embedder
from utils.loaders import load_file
from utils.text_cleaner import clean_text

def load_config(path="config/settings.yaml"):
    # Read settings.yaml and return it as a dict (paths, chunk size, model)
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)    # safe_load only reads data; it never runs code


def type_from_extension(path: Path) -> dict:
    # Use the file extension as the document type
    # e.g. data/raw/pdf/report.pdf -> {"type": "pdf"}
    return {"type": path.suffix.lstrip(".").lower() or "unknown"}   # no extension -> "unknown"

def make_splitter(embedder: Embedder, cfg: dict):
    # Build the text splitter that cuts documents into chunks
    return RecursiveCharacterTextSplitter(
        chunk_size=cfg["chunking"]["chunk_size"],        # max tokens per chunk (e.g. 500)
        chunk_overlap=cfg["chunking"]["chunk_overlap"],  # tokens repeated between chunks (e.g. 80)
        length_function=embedder.count_tokens,           # measure size in model tokens, not characters
        separators=["\n\n", "\n", ". ", " ", ""],        # cut at paragraph, then line, sentence, word, any char
    )

def build_chunks(cfg: dict, embedder: Embedder) -> list:
    # Load every file in data/raw/, clean it, split it into chunks, and attach metadata
    raw_dir = Path(cfg["paths"]["raw"])
    cleaned_dir = Path(cfg["paths"]["cleaned"])
    cleaned_dir.mkdir(parents=True, exist_ok=True)              # create data/cleaned/ if missing
    splitter = make_splitter(embedder, cfg)
    min_chars = cfg["chunking"]["min_chars"]                     # shorter text is treated as empty

    chunks = []
    for path in sorted(raw_dir.rglob("*")):                      # all files in all subfolders; sorted = same order every run
        if not path.is_file():                                   # skip folders
            continue
        records = load_file(path)                                # list of {"text", "page"} dicts
        if not records:                                          # unsupported extension
            print(f"SKIP (unsupported): {path}")
            continue

        rel = path.relative_to(raw_dir).as_posix()                # path inside raw/, e.g. "pdf/report.pdf" (unique source name)
        file_tags = type_from_extension(path)                     # {"type": "pdf"}
        cleaned_pages = []                                        # cleaned text, saved later for checking

        for rec_no, rec in enumerate(records):                    # one record = one page (PDF) or one block (CSV, DOCX, TXT)
            text = clean_text(rec["text"])
            if len(text) < min_chars:                             # empty page, often a scanned image
                print(f"EMPTY page {rec['page']} in {rel} (scanned? OCR on Day 3)")
                continue
            cleaned_pages.append(text)

            # Use the page number if there is one, else the record number (CSV, DOCX, TXT)
            part = f"p{rec['page']}" if rec["page"] else f"r{rec_no}"
            for i, piece in enumerate(splitter.split_text(text)):  # split this page/record into chunks
                chunks.append({
                    "chunk_id": f"{rel}::{part}::c{i}",            # stable id: file + page/record + chunk number
                    "text": piece,                                 # the chunk text that gets embedded
                    "source": rel,                                 # file it came from, used for citations
                    "file_type": path.suffix.lstrip(".").lower(),  # pdf, md, csv, docx, txt
                    "page": rec["page"],                           # page number, None if the format has no pages
                    "chunk_index": i,                              # position of the chunk within this page/record
                    "n_tokens": embedder.count_tokens(piece),      # chunk size in model tokens
                    **file_tags,                                   # adds "type"
                    "tags": [t for t in file_tags.values() if t],  # tag list, e.g. ["pdf"]
                })

        # Save the cleaned text so you can open it and check extraction quality
        out = cleaned_dir / (rel.replace("/", "__") + ".txt")     # "pdf/report.pdf" -> "pdf__report.pdf.txt"
        out.write_text("\n\n----- PAGE -----\n\n".join(cleaned_pages), encoding="utf-8")

    return chunks


def save_chunks(chunks: list, path: str):
    # Save all chunks to a JSON Lines file: one chunk (text + metadata) per line
    Path(path).parent.mkdir(parents=True, exist_ok=True)       # create data/chunks/ if missing
    with open(path, "w", encoding="utf-8") as f:                # "w" overwrites the old file on every run
        for c in chunks:
            # ensure_ascii=False keeps Hindi/special characters readable, not as escape codes
            f.write(json.dumps(c, ensure_ascii=False) + "\n")   # line i = vector i in the FAISS index


def build_index(vecs: np.ndarray, dim: int):
    # Build an exact (Flat) FAISS index that scores by inner product
    # Vectors are normalised, so inner product = cosine similarity
    index = faiss.IndexFlatIP(dim)                              # dim = vector size (384 for bge-small)
    index.add(vecs)                                             # vectors stored in order: position i = chunk i
    return index

def main():
    # Full ingestion: raw files -> chunks -> vectors -> FAISS index, all saved to disk
    cfg = load_config()
    embedder = Embedder(cfg["embedding"]["model_name"], cfg["embedding"]["batch_size"])  # load the model once

    # 1. Load, clean and chunk every file
    chunks = build_chunks(cfg, embedder)
    if not chunks:                                              # nothing to index: stop early
        raise SystemExit("No chunks created. Put files in data/raw/ first.")
    save_chunks(chunks, cfg["paths"]["chunks"])                 # data/chunks/chunks.jsonl

    # 2. Quick size check: max should stay under the embedder's 512-token limit
    sizes = [c["n_tokens"] for c in chunks]
    print(f"Chunks: {len(chunks)} | tokens min/avg/max: "
          f"{min(sizes)}/{sum(sizes) // len(sizes)}/{max(sizes)}")

    # 3. Embed all chunks (slowest step) and save the vectors for reuse
    vecs = embedder.embed_documents([c["text"] for c in chunks])  # shape: (num_chunks, 384)
    Path(cfg["paths"]["embeddings"]).parent.mkdir(parents=True, exist_ok=True)
    np.save(cfg["paths"]["embeddings"], vecs)                   # lets you build other indexes without re-embedding

    # 4. Build the index and check it lines up with the chunks
    index = build_index(vecs, embedder.dim)
    assert index.ntotal == len(chunks), "vector count and chunk count do not match"  # else results point to wrong text
    Path(cfg["paths"]["index"]).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, cfg["paths"]["index"])             # vectorstore/index.faiss

    # 5. Record which model built the index, so queries use the same model
    meta = {"model_name": embedder.model_name, "dim": embedder.dim, "n_vectors": index.ntotal}
    with open(cfg["paths"]["index_meta"], "w") as f:
        json.dump(meta, f, indent=2)                            # vectorstore/index_meta.json

    print(f"Index saved: {cfg['paths']['index']} ({index.ntotal} vectors, dim {embedder.dim})")


if __name__ == "__main__":
    main()                                                      # run only when executed directly, not on import