import json
import sys
from pathlib import Path

import faiss
import yaml
from PIL import Image

from embeddings.clip_embedder import ClipEmbedder


class ImageSearch:
    # Three query modes over the CLIP image index (+ the Day 2 text index for image -> text)
    def __init__(self, cfg_path="config/settings.yaml"):
        with open(cfg_path, encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        p = self.cfg["paths"]
        self.clip = ClipEmbedder(cfg_path=cfg_path)
        self.index = faiss.read_index(p["image_index"])
        with open(p["image_meta"], encoding="utf-8") as f:
            self.records = [json.loads(line) for line in f]      # line i = vector i
        assert self.index.ntotal == len(self.records), "image index and image_meta.jsonl do not match"
        self._captioner = None                                     # loaded only if image -> text is used
        self._text_retriever = None

    # ---------- shared ----------
    def text_retriever(self):
        # Day 2 hybrid retriever (bge + BM25 + reranker), loaded once and only when needed
        if self._text_retriever is None:
            from retriever.hybrid_retriever import HybridRetriever
            self._text_retriever = HybridRetriever()
        return self._text_retriever

    def _search_vec(self, vec, k: int, exclude_path: str = None) -> list:
        # Nearest images to one CLIP vector; skips the query file itself
        scores, ids = self.index.search(vec, min(k + 1, self.index.ntotal))
        out = []
        for s, i in zip(scores[0], ids[0]):
            if i == -1:
                continue
            r = self.records[i]
            if exclude_path and Path(r["path"]).resolve() == Path(exclude_path).resolve():
                continue                                           # don't return the uploaded image
            out.append({"score": round(float(s), 4), "image_id": r["image_id"], "path": r["path"],
                        "source": r["source"], "page": r["page"], "type": r.get("type"),
                        "caption": r["caption"], "ocr_text": r["ocr_text"]})
        return out[:k]

    # ---------- mode 1: text -> image ----------
    def text_to_image(self, query: str, k: int = 5) -> list:
        # CLIP text encoder -> compare with CLIP image vectors (same space)
        return self._search_vec(self.clip.embed_text(query), k)

    # ---------- mode 2: image -> image ----------
    def image_to_image(self, image_path: str, k: int = 5) -> list:
        # CLIP image encoder -> nearest images
        return self._search_vec(self.clip.embed_images([image_path]), k, exclude_path=image_path)

    # ---------- mode 3: image -> text ----------

    # Performs image-to-text retrieval using OCR and image captioning.
    # Extracts textual and visual information from the uploaded image,
    # constructs a search query, and retrieves relevant text chunks from
    # the text index. Excludes self-matching results and retrieves similar
    # images to provide additional context for multimodal answer generation.

    def image_to_text(self, image_path: str, k: int = 5) -> dict:

        # Import OCR and image captioning components
        from pipelines.image_ingest import Captioner, ocr_image

        # Lazily initialize the BLIP captioning model on first use
        if self._captioner is None:
            self._captioner = Captioner(self.cfg)

        # Load the uploaded image
        img = Image.open(image_path)

        # Extract textual content from the image using OCR
        ocr = ocr_image(img, self.cfg)

        # Generate a natural language description of the image
        caption = self._captioner.caption(img)

        # Construct the search query:
        # - Use the first 60 OCR words if at least 5 words are detected
        # - Otherwise, fall back to the generated image caption
        query = (
            " ".join(ocr["text"].split()[:60])
            if ocr["n_words"] >= 5
            else caption
        )

        # Retrieve additional text candidates to compensate for filtering
        hits = self.text_retriever().search(query, top_k=k + 2)

        # Resolve the uploaded image path for accurate path comparison
        own = Path(image_path).resolve()

        # Exclude results associated with the uploaded image itself
        # and retain only the top-k relevant text chunks
        hits = [
            h for h in hits
            if not h.get("image_path")
            or Path(h["image_path"]).resolve() != own
        ][:k]

        # Return extracted image information, relevant text chunks,
        # and the top 3 visually similar images
        return {
            "query_used": query,       # Query used for text retrieval
            "caption": caption,        # Generated image description
            "ocr_words": ocr["n_words"],  # Number of OCR-extracted words
            "text_hits": hits,         # Retrieved relevant text chunks
            "similar_images": self.image_to_image(image_path, k=3)
        }


def _print_images(results: list):
    for n, r in enumerate(results, start=1):
        page = f" page {r['page']}" if r["page"] else ""
        print(f"{n}. {r['score']:.3f}  {r['source']}{page} ({r['type']})")
        print(f"   caption: {r['caption']}")
        print(f"   ocr: {r['ocr_text'][:100].replace(chr(10), ' / ')}")


if __name__ == "__main__":
    # Run from src/:
    #   python -m retriever.image_search text "loan approval flowchart"
    #   python -m retriever.image_search image data/images/loan_application_form_01.png
    #   python -m retriever.image_search image2text data/image_queries/form_photo.jpg
    mode, arg = sys.argv[1], " ".join(sys.argv[2:])
    s = ImageSearch()
    if mode == "text":
        _print_images(s.text_to_image(arg))
    elif mode == "image":
        _print_images(s.image_to_image(arg))
    elif mode == "image2text":
        out = s.image_to_text(arg)
        print(f"caption: {out['caption']}\nOCR words: {out['ocr_words']}\nquery used: {out['query_used'][:150]}\n")
        print("Related text:")
        for n, h in enumerate(out["text_hits"], start=1):
            print(f"  {n}. {h['source']} | rerank={h.get('rerank_score')} | {h['text'][:100].replace(chr(10), ' ')}")
        print("\nSimilar images:")
        _print_images(out["similar_images"])
    else:
        raise SystemExit("mode must be text, image or image2text")