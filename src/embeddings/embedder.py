import numpy as np
from sentence_transformers import SentenceTransformer
import yaml

# BGE v1.5 models query pe ye prefix chahte hain
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

def load_embedding_config(path="config/settings.yaml"):
    # config se embedding wali settings padho
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["embedding"]


class Embedder:
    def __init__(self, model_name=None, batch_size=None, cfg_path="config/settings.yaml"):
        cfg = load_embedding_config(cfg_path)
        # jo pass kiya wo lo, warna config se
        self.model_name = model_name or cfg["model_name"]
        self.batch_size = batch_size or cfg["batch_size"]
        self.model = SentenceTransformer(self.model_name)        # pehli baar download hoga
        self.tokenizer = self.model.tokenizer                    # chunking isi se naapenge
        self.dim = self.model.get_embedding_dimension()
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in self.model_name.lower() and "m3" not in self.model_name.lower() else ""

    def count_tokens(self, text: str) -> int:
        # text mein kitne tokens hain
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def embed_documents(self, texts):
        # chunks ko batch mein vectors banao, length 1 pe normalise
        vecs = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        return np.asarray(vecs, dtype="float32")

    def embed_query(self, query: str):
        # query pe prefix lagao, phir same model se vector
        vec = self.model.encode([self.query_prefix + query], normalize_embeddings=True)
        return np.asarray(vec, dtype="float32")


# if __name__ == "__main__":
#     emb = Embedder()
#     print(emb.model_name, emb.batch_size, emb.dim)   # config sahi aaya?

#     docs = ["Credit underwriting checks the borrower's income.",
#             "The cafeteria serves lunch at noon."]
#     d = emb.embed_documents(docs)
#     q = emb.embed_query("How is a loan approved?")
#     print(d.shape)                 # (2, 384) aana chahiye
#     print(np.linalg.norm(d[0]))    # ~1.0, matlab normalised
#     print(d @ q.T)                 # pehla score zyada hona chahiye