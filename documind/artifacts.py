"""Read the user's verified Colab artifacts, validate row-to-ID alignment."""
import hashlib,json
import numpy as np
from .settings import ROOT
from .documents import Chunk

class DemoCorpus:
    def __init__(self,s,root=ROOT/"artifacts"):
        self.config=json.loads((root/"config.json").read_text(encoding="utf-8"))
        records=json.loads((root/"chunks.json").read_text(encoding="utf-8"))
        self.chunks=[Chunk(**p,doc_id=hashlib.sha256(("demo:"+p["filename"]).encode()).hexdigest()[:24],kind="demo") for p in records]
        self.by_id={c.id:c for c in self.chunks}
        self.by_doc={c.doc_id:c.filename for c in self.chunks}
        if len(self.by_id)!=len(self.chunks): raise ValueError("Duplicate chunk IDs")
        filename="semantic_vectors.npz" if s.embed_provider=="e5" else "hash_vectors.npz"
        with np.load(root/filename,allow_pickle=False) as data:
            ids=data["chunk_ids"].tolist()
            vectors=np.asarray(data["vectors"],dtype=np.float32)
        if ids!=[c.id for c in self.chunks] or vectors.shape!=(len(self.chunks),s.dimension):
            raise ValueError("Artifact vector/ID alignment failed")
        if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-5):
            raise ValueError("Artifact normalization failed")
        self.vectors=vectors
    def rows(self,doc_id=None): return [(c,v) for c,v in zip(self.chunks,self.vectors) if doc_id is None or c.doc_id==doc_id]
