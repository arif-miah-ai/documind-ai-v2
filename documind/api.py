"""FastAPI routes with scoped access, size caps and process-local quota limits."""
import hashlib,hmac,re,threading,time
from collections import deque
from typing import Literal
from fastapi import FastAPI,HTTPException,Header,Depends,UploadFile,File
from fastapi.responses import JSONResponse
from pydantic import BaseModel,Field
from .settings import Settings
from .service import DocuMind
from .embeddings import UpstreamError

class AskRequest(BaseModel):
    question:str=Field(min_length=1,max_length=2000)
    mode:Literal["dense","bm25","hybrid"]="dense"
    top_k:int=Field(default=4,ge=1,le=8)
    include_demo:bool=True
    doc_id:str|None=Field(default=None,pattern=r"^[a-f0-9]{24}$")
    history:list[str]=Field(default_factory=list,max_length=2)
    task:Literal["qa","summary"]="qa"

def create_app(settings=None,service=None):
    settings=settings or Settings.from_env()
    service=service or DocuMind(settings)
    app=FastAPI(title="DocuMind AI V2",version="2.0.0",description="E5 + Qdrant + Gemini document assistant; offline baseline included.")
    app.state.service=service
    requests=deque(); lock=threading.Lock()
    def access(x_api_key:str=Header(default=""),x_workspace:str=Header(default="")):
        if settings.api_key and not hmac.compare_digest(x_api_key,settings.api_key):
            raise HTTPException(401,"Invalid API key")
        if not re.fullmatch(r"[a-f0-9]{64}",x_workspace):
            raise HTTPException(400,"X-Workspace must be a random 64-character hexadecimal secret")
        now=time.monotonic()
        with lock:
            while requests and now-requests[0]>=60: requests.popleft()
            if len(requests)>=settings.request_limit: raise HTTPException(429,"Process request limit reached. Retry later.")
            requests.append(now)
        return hashlib.sha256(x_workspace.encode()).hexdigest()
    @app.exception_handler(UpstreamError)
    async def upstream(request,exc): return JSONResponse(status_code=502,content={"detail":str(exc)})
    @app.exception_handler(ValueError)
    async def bad(request,exc): return JSONResponse(status_code=400,content={"detail":str(exc)})
    @app.get("/")
    def root(): return {"name":"DocuMind AI V2","docs":"/docs","health":"/health"}
    @app.get("/health")
    def health():
        return {"status":"ok","embedding":settings.embed_provider,"dimension":settings.dimension,"vector_backend":settings.vector_backend,
                "generation":settings.generation_provider,"demo_docs":len(service.corpus.by_doc),"demo_chunks":len(service.corpus.chunks),
                "note":"Liveness only. Use authenticated /v1/diagnostics for embedding/index connectivity."}
    @app.get("/v1/diagnostics")
    def diagnostics(scope:str=Depends(access)): return service.diagnostics()
    @app.get("/v1/documents")
    def docs(scope:str=Depends(access)): return {"documents":service.docs(scope)}
    @app.post("/v1/documents")
    def upload(file:UploadFile=File(...),scope:str=Depends(access)):
        try:
            return service.ingest(scope,file.filename or "",file.file.read(settings.max_file_bytes+1))
        except (UpstreamError,ValueError): raise
        except Exception: raise HTTPException(400,"Could not parse or index document.") from None
        finally: file.file.close()
    @app.delete("/v1/documents/{doc_id}")
    def remove(doc_id:str,scope:str=Depends(access)):
        if not re.fullmatch(r"[a-f0-9]{24}",doc_id): raise HTTPException(400,"Invalid document ID")
        service.delete(scope,doc_id); return {"status":"deleted"}
    @app.delete("/v1/documents")
    def clear(scope:str=Depends(access)):
        service.delete(scope); return {"status":"private_documents_cleared"}
    @app.post("/v1/ask")
    def ask(body:AskRequest,scope:str=Depends(access)):
        if not body.question.strip() or any(len(x)>2000 for x in body.history): raise HTTPException(400,"Invalid question/history")
        return service.ask(scope,body.question.strip(),body.mode,body.top_k,body.include_demo,body.doc_id,body.history,body.task)
    return app

app=create_app()
