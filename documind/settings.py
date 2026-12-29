"""Settings validated before serving. Never expose keys through the API."""
from dataclasses import dataclass
from pathlib import Path
import os,re

ROOT=Path(__file__).resolve().parents[1]
MODEL="intfloat/multilingual-e5-small"
@dataclass(frozen=True)
class Settings:
    embed_provider:str="hash"
    vector_backend:str="sqlite"
    generation_provider:str="extractive"
    gemini_model:str="gemini-3.5-flash-lite"
    gemini_key:str=""
    api_key:str=""
    qdrant_url:str=""
    qdrant_key:str=""
    demo_collection:str="documind_v2_demo_6669a81c9b"
    private_collection:str="documind_v2_private_e5_s1"
    db_path:str=str(ROOT/"runtime/workspaces.sqlite3")
    min_similarity:float|None=None
    max_chunks:int=250
    request_limit:int=45
    max_file_bytes:int=8*1024*1024
    def __post_init__(self):
        if self.embed_provider not in {"hash","e5"} or self.vector_backend not in {"sqlite","qdrant"} or self.generation_provider not in {"extractive","gemini"}:
            raise ValueError("Invalid provider configuration")
        if self.generation_provider=="gemini" and not self.gemini_key:
            raise ValueError("GEMINI_API_KEY is required for Gemini mode")
        if self.vector_backend=="qdrant":
            if self.embed_provider!="e5": raise ValueError("The existing Qdrant collection requires E5 (384D)")
            if not self.qdrant_url.startswith("https://") or not self.qdrant_key:
                raise ValueError("QDRANT_URL (HTTPS) and QDRANT_API_KEY required")
            if self.demo_collection==self.private_collection: raise ValueError("Private collection must differ from demo collection")
            if not all(re.fullmatch(r"[A-Za-z0-9_-]{1,128}",v) for v in [self.demo_collection,self.private_collection]): raise ValueError("Invalid collection name")
        if self.min_similarity is not None and not (-1<=self.min_similarity<=1):
            raise ValueError("Invalid similarity threshold")
        if not 1<=self.max_chunks<=1000 or self.request_limit<1: raise ValueError("Invalid limit")
        if os.getenv("RENDER") and not self.api_key: raise ValueError("DOCUMIND_API_KEY is required on Render")
    @property
    def dimension(self): return 384 if self.embed_provider=="e5" else 768
    @property
    def threshold(self): return self.min_similarity if self.min_similarity is not None else (0.8 if self.embed_provider=="e5" else 0.14)
    @classmethod
    def from_env(cls):
        env=os.environ
        return cls(embed_provider=env.get("EMBED_PROVIDER","hash"),
            vector_backend=env.get("VECTOR_BACKEND","sqlite"),
            generation_provider=env.get("GENERATION_PROVIDER","extractive"),
            gemini_model=env.get("GEMINI_MODEL","gemini-3.5-flash-lite"),
            gemini_key=env.get("GEMINI_API_KEY",""),api_key=env.get("DOCUMIND_API_KEY",""),
            qdrant_url=env.get("QDRANT_URL",""),qdrant_key=env.get("QDRANT_API_KEY",""),
            demo_collection=env.get("QDRANT_DEMO_COLLECTION","documind_v2_demo_6669a81c9b"),
            private_collection=env.get("QDRANT_PRIVATE_COLLECTION","documind_v2_private_e5_s1"),
            db_path=env.get("SQLITE_PATH",str(ROOT/"runtime/workspaces.sqlite3")),
            min_similarity=float(env["MIN_SIMILARITY"]) if env.get("MIN_SIMILARITY") else None,
            max_chunks=int(env.get("MAX_CHUNKS","250")),request_limit=int(env.get("REQUEST_LIMIT","45")))
