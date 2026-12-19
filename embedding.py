import os
import math
import uuid
import threading


class E5:
    def __init__(self):
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(3)
        self.model = SentenceTransformer(
            os.environ["EMBEDDING_MODEL_DIR"], device="cpu", local_files_only=True
        )
        self.lock = threading.Lock()

    def tokens(self, text):
        return len(self.model.tokenizer.encode(text, add_special_tokens=False))

    def embed(self, text, query=False):
        with self.lock:
            v = self.model.encode(
                ("query: " if query else "passage: ") + text, normalize_embeddings=True
            ).tolist()
        if len(v) != 384 or not math.isclose(math.hypot(*v), 1, abs_tol=1e-4):
            raise ValueError("Invalid embedding")
        return v

    def chunks(self, doc):
        src = doc["source"]
        ordinal = 0
        for seg in doc["segments"]:
            raw = seg["text"]
            offsets = self.model.tokenizer(
                raw, add_special_tokens=False, return_offsets_mapping=True
            )["offset_mapping"]
            for start in range(0, len(offsets), 320):
                end = min(start + 384, len(offsets))
                text = raw[offsets[start][0] : offsets[end - 1][1]]
                key = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        repr((src["kind"], src["source_id"], src["version"], ordinal)),
                    )
                )
                yield (
                    key,
                    ordinal,
                    seg.get("locator"),
                    text,
                    end - start,
                    self.embed(text),
                )
                ordinal += 1
                if end == len(offsets):
                    break
