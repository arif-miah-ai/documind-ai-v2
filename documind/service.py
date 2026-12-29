"""Serve immutable V2 artifacts and scoped user document ingestion."""
import threading,time
from .artifacts import DemoCorpus
from .embeddings import Embedder
from .documents import make_chunks
from .storage import SQLiteStore,QdrantStore
from .retrieval import bm25_rank,dense_rank,rrf
from .generation import generate

class DocuMind:
    def __init__(self,s,embedder=None,store=None):
        self.s=s; self.corpus=DemoCorpus(s)
        self.embedder=embedder or Embedder(s)
        self.store=store or (QdrantStore(s,self.corpus) if s.vector_backend=="qdrant" else SQLiteStore(s))
        self.write_lock=threading.Lock()
    def private_rows(self,scope,doc_id=None):
        if doc_id and doc_id in self.corpus.by_doc: return []
        return self.store.load(scope,doc_id)
    def rows(self,scope,include_demo=True,doc_id=None):
        return (self.corpus.rows(doc_id) if include_demo else [])+self.private_rows(scope,doc_id)
    def docs(self,scope):
        items={}
        for c,_ in self.rows(scope):
            rec=items.setdefault(c.doc_id,{"doc_id":c.doc_id,"filename":c.filename,"kind":c.kind,"chunks":0})
            rec["chunks"]+=1
        return sorted(items.values(),key=lambda r:(r["kind"]!="demo",r["filename"]))
    def ingest(self,scope,filename,content):
        if not content or len(content)>self.s.max_file_bytes: raise ValueError("Empty file or file exceeds 8 MiB")
        chunks=make_chunks(scope,filename,content)
        with self.write_lock:
            previous=self.store.load(scope)
            seen={c.id for c,_ in previous}
            new=[c for c in chunks if c.id not in seen]
            if len(new)+len(previous)>self.s.max_chunks: raise ValueError("Workspace chunk limit reached. Delete private files first.")
            if new:
                vectors=self.embedder.embed([c.text for c in new])
                self.store.put(scope,new,vectors)
        return {"doc_id":chunks[0].doc_id,"filename":chunks[0].filename,"chunks":len(chunks),"new_chunks":len(new)}
    def delete(self,scope,doc_id=None):
        if doc_id in self.corpus.by_doc: raise ValueError("Bundled demo documents are immutable")
        with self.write_lock: self.store.delete(scope,doc_id)
    def retrieve(self,scope,question,mode="dense",top_k=4,include_demo=True,doc_id=None):
        if not question.strip(): return []
        if doc_id in self.corpus.by_doc and not include_demo: return []
        lexical=[]; dense=[]
        if mode in {"bm25","hybrid"}:
            rows=self.rows(scope,include_demo,doc_id)
            lexical=bm25_rank(question,[c for c,_ in rows])
        if mode in {"dense","hybrid"}:
            q=self.embedder.embed([question],query=True)[0]
            if self.s.vector_backend=="qdrant":
                dense=self.store.dense(scope,q,20,include_demo,doc_id)
            else:
                dense=dense_rank(q,self.rows(scope,include_demo,doc_id),self.s.threshold)
        if mode=="bm25": rank=lexical
        elif mode=="dense": rank=dense
        elif mode=="hybrid": rank=rrf(lexical,dense)
        else: raise ValueError("Unknown retrieval mode")
        return rank[:top_k]
    def ask(self,scope,question,mode="dense",top_k=4,include_demo=True,doc_id=None,history=None,task="qa"):
        start=time.perf_counter()
        if task=="summary":
            if not doc_id: raise ValueError("Choose one document to summarize")
            rank=[(c,1.0) for c,_ in self.rows(scope,include_demo,doc_id)][:top_k]
        else:
            # Recent question helps brief follow-ups; previous answers remain untrusted.
            query=history[-1]+" "+question if history and len(question.split())<=6 else question
            rank=self.retrieve(scope,query,mode,top_k,include_demo,doc_id)
        answer,sources,status=generate(self.s,question,rank,history,task)
        return {"answer":answer,"sources":sources,"status":status,"mode":mode,"task":task,
                "retrieved":len(rank),"embedding":self.s.embed_provider,
                "generation":self.s.generation_provider,"vector_backend":self.s.vector_backend,
                "latency_ms":round((time.perf_counter()-start)*1000,2)}
    def diagnostics(self):
        q=self.embedder.embed(["How many annual leave days do employees receive?"],query=True)
        if self.s.vector_backend=="qdrant":
            self.store.ensure_demo()
            # Do not create the private collection merely to check connectivity.
            demo_count=self.store.call("POST",self.s.demo_collection,"/points/count",{"exact":True})["count"]
        else: demo_count=len(self.corpus.chunks)
        return {"status":"ok","embedding":self.s.embed_provider,"dimension":q.shape[1],"demo_points":demo_count,
                "vector_backend":self.s.vector_backend,"generation":self.s.generation_provider,
                "note":"Embedding and configured demo index checked; Gemini is verified by a generated answer."}
