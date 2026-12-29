"""Match the notebook hash projection or exact pretrained E5 query/passage encoding."""
import hashlib
import threading
import numpy as np
from .documents import terms
from .settings import MODEL

class UpstreamError(RuntimeError): pass

def hash_embedding(text,dim=768):
    v=np.zeros(dim,dtype=np.float32)
    for term in terms(text):
        h=hashlib.blake2b(term.encode("utf-8"),digest_size=8).digest()
        v[int.from_bytes(h[:4],"little")%dim]+=1 if h[4]%2 else -1
    norm=np.linalg.norm(v)
    return v/norm if norm else v

class Embedder:
    def __init__(self,s):
        self.s=s; self.model=None; self.lock=threading.Lock()
    def embed(self,texts,query=False):
        if not texts: return np.empty((0,self.s.dimension),dtype=np.float32)
        if self.s.embed_provider=="hash": return np.stack([hash_embedding(t) for t in texts])
        prefix="query: " if query else "passage: "
        try:
            with self.lock:
                if self.model is None:
                    import torch
                    from sentence_transformers import SentenceTransformer
                    torch.set_num_threads(2)
                    self.model=SentenceTransformer(MODEL,device="cpu")
                    self.model.max_seq_length=512
                result=np.asarray(self.model.encode([prefix+t for t in texts],batch_size=8,normalize_embeddings=True,show_progress_bar=False),dtype=np.float32)
            if result.shape!=(len(texts),384) or not np.isfinite(result).all(): raise ValueError("Invalid E5 vectors")
            return result
        except ImportError:
            raise UpstreamError("E5 dependencies missing. Install requirements-semantic.txt and CPU PyTorch.") from None
        except Exception:
            raise UpstreamError("E5 inference failed. Check model download, RAM and dependency versions.") from None
