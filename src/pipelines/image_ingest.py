import json
from pathlib import Path

import faiss
import numpy as np
import pytesseract
import torch
import yaml
from PIL import Image, ImageOps
from pdf2image import convert_from_path
from transformers import BlipForConditionalGeneration, BlipProcessor

from embeddings.clip_embedder import ClipEmbedder
from embeddings.embedder import Embedder
from pipelines.ingest import load_metadata

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}
IMG_PREFIX = "img::"                                               # marks image chunks in chunks.jsonl


def load_config(path="config/settings.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)

# ---------- 1. find images (and render scanned PDF pages) ----------
def find_images(cfg: dict) -> list:
    # One item per image or per PDF page: {image_id, source, page, path}
    img_dir = Path(cfg["images"]["dir"])
    pages_dir = Path(cfg["images"]["pages_dir"])
    data_dir = img_dir.parent                                      # sources are relative to data/
    items = []
    for f in sorted(img_dir.rglob("*")):
        if not f.is_file() or pages_dir in f.parents:              # skip our own rendered pages
            continue
        rel = f.relative_to(data_dir).as_posix()                   # e.g. images/loan_form.png
        ext = f.suffix.lower()
        if ext in IMAGE_EXTS:
            items.append({"image_id": rel, "source": rel, "page": None, "path": f.as_posix()})
        elif ext == ".pdf":
            # A scanned PDF has no text layer: render each page to an image, then OCR it
            pages_dir.mkdir(parents=True, exist_ok=True)
            for n, page in enumerate(convert_from_path(str(f), dpi=cfg["images"]["pdf_dpi"]), start=1):
                out = pages_dir / f"{f.stem}_p{n}.png"
                page.save(out)
                items.append({"image_id": f"{rel}::p{n}", "source": rel, "page": n, "path": out.as_posix()})
    return items


# ---------- 2. OCR ----------
def preprocess(img: Image.Image) -> Image.Image:
    # Greyscale + stretch contrast; upscale small images so letters are big enough for Tesseract
    img = ImageOps.autocontrast(img.convert("L"))
    if img.width < 1000:
        img = img.resize((img.width * 2, img.height * 2), Image.LANCZOS)
    return img

def _ocr_once(img: Image.Image, cfg: dict, psm: int) -> dict:
    # One Tesseract pass with one page-segmentation mode
    o = cfg["ocr"]
    data = pytesseract.image_to_data(img, lang=o["lang"], config=f"--psm {psm}",
                                     output_type=pytesseract.Output.DICT)
    lines, confs, dropped = {}, [], 0
    for i, word in enumerate(data["text"]):
        conf = float(data["conf"][i])
        if not word.strip() or conf < 0:                           # -1 = layout box, not a word
            continue
        if conf < o["min_conf"]:                                   # low confidence = usually noise
            dropped += 1
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)                     # rebuild text line by line
        confs.append(conf)
    text = "\n".join(" ".join(ws) for ws in lines.values())
    return {"text": text, "conf": round(sum(confs) / len(confs), 1) if confs else 0.0,
            "n_words": len(confs), "n_dropped": dropped, "psm": psm}


def ocr_image(img: Image.Image, cfg: dict) -> dict:
    # Try each psm in config, keep the pass that read the most words
    # (psm 3 suits pages and forms; psm 11 suits charts with scattered labels)
    psms = cfg["ocr"]["psm"]
    psms = psms if isinstance(psms, list) else [psms]
    clean = preprocess(img)
    return max((_ocr_once(clean, cfg, p) for p in psms), key=lambda r: r["n_words"])

# ---------- 3. captions ----------
class Captioner:
    # BLIP: vision encoder + text decoder -> one sentence per image
    def __init__(self, cfg: dict):
        name = cfg["blip"]["model_name"]
        self.max_new_tokens = cfg["blip"].get("max_new_tokens", 30)
        self.processor = BlipProcessor.from_pretrained(name)
        self.model = BlipForConditionalGeneration.from_pretrained(name).eval()   # downloads once (~1 GB)

    def caption(self, img: Image.Image) -> str:
        inputs = self.processor(images=img.convert("RGB"), return_tensors="pt")
        with torch.no_grad():
            ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        return self.processor.decode(ids[0], skip_special_tokens=True).strip()

    # ---------- 4. image index (CLIP) ----------
def save_image_index(records: list, vecs: np.ndarray, cfg: dict):
    # Same pattern as Day 1: line i of image_meta.jsonl = vector i of image_index.faiss
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    assert index.ntotal == len(records), "image vectors and records do not match"
    Path(cfg["paths"]["image_index"]).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, cfg["paths"]["image_index"])
    with open(cfg["paths"]["image_meta"], "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------- 4. image index (CLIP) ----------
def save_image_index(records: list, vecs: np.ndarray, cfg: dict):
    # Same pattern as Day 1: line i of image_meta.jsonl = vector i of image_index.faiss
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    assert index.ntotal == len(records), "image vectors and records do not match"
    Path(cfg["paths"]["image_index"]).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, cfg["paths"]["image_index"])
    with open(cfg["paths"]["image_meta"], "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------- 5. add OCR text + captions to the text index ----------
def image_chunks(rec: dict, embedder: Embedder, max_tokens: int) -> list:
    # Caption + OCR text become normal text chunks, so bge + BM25 + reranker can find the image
    where = f"{rec['source']}" + (f", page {rec['page']}" if rec["page"] else "")
    header = f"[Image: {where}] Caption: {rec['caption']}"
    groups, cur = [], []
    for line in rec["ocr_text"].splitlines() or [""]:
        if cur and embedder.count_tokens("\n".join([header] + cur + [line])) > max_tokens:
            groups.append(cur)                                     # long OCR text -> several chunks
            cur = []
        cur.append(line)
    groups.append(cur)

    out = []
    for i, lines in enumerate(groups):
        text = "\n".join([header] + [l for l in lines if l]).strip()
        out.append({
            "chunk_id": f"{IMG_PREFIX}{rec['image_id']}::c{i}",
            "text": text,
            "source": rec["source"],
            "file_type": "image",
            "page": rec["page"],
            "chunk_index": i,
            "n_tokens": embedder.count_tokens(text),
            "type": rec["type"], "year": rec["year"], "company": rec["company"],
            "tags": [t for t in (rec["type"], rec["year"], rec["company"]) if t],
            "image_id": rec["image_id"],                           # link back to the image index
            "image_path": rec["path"],
        })
    return out


def update_text_index(records: list, cfg: dict, embedder: Embedder) -> int:
    # Remove old image chunks (re-runs stay clean), then append the new ones; documents are NOT re-embedded
    p = cfg["paths"]
    index = faiss.read_index(p["index"])
    with open(p["chunks"], encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    assert index.ntotal == len(chunks), "index and chunks.jsonl do not match before update"

    keep = [i for i, c in enumerate(chunks) if not c["chunk_id"].startswith(IMG_PREFIX)]
    vecs = index.reconstruct_n(0, index.ntotal)[keep]              # stored vectors, no re-embedding
    chunks = [chunks[i] for i in keep]

    new = [c for r in records for c in image_chunks(r, embedder, cfg["chunking"]["chunk_size"])]
    new_vecs = embedder.embed_documents([c["text"] for c in new])

    all_vecs = np.vstack([vecs, new_vecs]).astype("float32")
    all_chunks = chunks + new
    index = faiss.IndexFlatIP(all_vecs.shape[1])
    index.add(all_vecs)
    assert index.ntotal == len(all_chunks)

    faiss.write_index(index, p["index"])
    with open(p["chunks"], "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    np.save(p["embeddings"], all_vecs)                             # keep doc_vecs.npy in step
    with open(p["index_meta"], encoding="utf-8") as f:
        meta = json.load(f)
    meta["n_vectors"] = index.ntotal
    with open(p["index_meta"], "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return len(new)


def main():
    cfg = load_config()
    items = find_images(cfg)
    if not items:
        raise SystemExit(f"No images found in {cfg['images']['dir']}")
    print(f"Found {len(items)} images (PDF pages counted separately)")

    metadata = load_metadata(cfg["paths"]["metadata"])
    captioner = Captioner(cfg)

    records = []
    for it in items:
        img = Image.open(it["path"])
        ocr = ocr_image(img, cfg)
        cap = captioner.caption(img)
        meta = metadata.get(it["source"], {})
        if not meta:
            print(f"NO METADATA: {it['source']}")
        records.append({**it, "ocr_text": ocr["text"], "ocr_conf": ocr["conf"],
                        "ocr_words": ocr["n_words"], "ocr_dropped": ocr["n_dropped"], "ocr_psm": ocr["psm"],
                        "caption": cap,
                        "type": meta.get("type") or "image", "year": meta.get("year"),
                        "company": meta.get("company")})
        print(f"  {it['image_id']}: {ocr['n_words']} words, psm {ocr['psm']} (conf {ocr['conf']}, dropped {ocr['n_dropped']}) | {cap}")

    clip = ClipEmbedder()
    vecs = clip.embed_images([r["path"] for r in records])
    save_image_index(records, vecs, cfg)
    print(f"Image index: {len(records)} vectors, dim {vecs.shape[1]} -> {cfg['paths']['image_index']}")

    embedder = Embedder(cfg["embedding"]["model_name"], cfg["embedding"]["batch_size"])
    n = update_text_index(records, cfg, embedder)
    print(f"Text index: added {n} image chunks -> {cfg['paths']['index']}")


if __name__ == "__main__":
    main()
