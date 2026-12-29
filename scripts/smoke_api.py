"""Run with the API already started; never print service credentials."""
import argparse,os,secrets
import httpx
from dotenv import load_dotenv
load_dotenv()
p=argparse.ArgumentParser()
p.add_argument("--url",default="http://127.0.0.1:8000")
p.add_argument("--mode",choices=["dense","bm25","hybrid"],default="dense")
args=p.parse_args()
headers={"X-Workspace":secrets.token_hex(32),"X-API-Key":os.getenv("DOCUMIND_API_KEY","")}
with httpx.Client(base_url=args.url,headers=headers,timeout=180,trust_env=False) as client:
    def call(method,path,**kwargs):
        r=client.request(method,path,**kwargs)
        if not r.is_success: raise SystemExit(f"{method} {path}: HTTP {r.status_code} {r.text[:300]}")
        return r.json()
    health=call("GET","/health"); print("Health:",health)
    diagnostic=call("GET","/v1/diagnostics"); print("Diagnostics:",diagnostic)
    answer=call("POST","/v1/ask",json={"question":"How many annual leave days do employees receive?","mode":args.mode,"top_k":4})
    print("Answer status:",answer["status"]); print("Answer:",answer["answer"])
    print("Sources:",[s["filename"] for s in answer["sources"]])
    assert answer["retrieved"] and answer["sources"]
    try:
        uploaded=call("POST","/v1/documents",files={"file":("local_smoke.txt",b"Quasarproject code is Opalbridge.")})
        private=call("POST","/v1/ask",json={"question":"Quasarproject code","include_demo":False,"mode":"bm25"})
        print("Private upload:",uploaded["new_chunks"],"chunks; retrieval:",private["retrieved"])
        assert private["retrieved"]==1
    finally:
        call("DELETE","/v1/documents")
    print("HTTP smoke passed.")
