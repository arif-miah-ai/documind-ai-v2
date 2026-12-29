"""NFC normalization and V2 section-aware, whitespace-boundary overlap chunking."""
import csv,hashlib,io,re,unicodedata,uuid,zipfile
from dataclasses import dataclass,asdict
from pathlib import Path

@dataclass(frozen=True)
class Chunk:
    id:str
    doc_id:str
    filename:str
    location:str
    text:str
    kind:str="private"
    def record(self): return asdict(self)

STOP=set("a an the is are be was were it of to in and or what how when where which who does do can for on at by with from about why please must should কত কখন কে কী কি এবং ও এর জন্য কোথায় কবে কেন বলা হয়".split())
def clean_text(value):
    value=unicodedata.normalize("NFC",str(value)).replace("\x00","")
    return re.sub(r"[^\S\n]+"," ",re.sub(r"\n{3,}","\n\n",value)).strip()
def tokenize(text):
    result,current=[],[]
    for char in unicodedata.normalize("NFC",text.casefold()):
        if unicodedata.category(char)[0] in "LNM": current.append(char)
        elif current: result.append("".join(current)); current=[]
    if current: result.append("".join(current))
    return result
def terms(text): return [w for w in tokenize(text) if w not in STOP]
def safe_name(name):
    name=name.replace("\\","/").rsplit("/",1)[-1]
    name="".join(c for c in name if c.isprintable()).strip()
    if not name or len(name)>180: raise ValueError("Invalid filename")
    return name
def parse_document(filename,content):
    ext=Path(filename).suffix.lower()
    if ext==".pdf":
        from pypdf import PdfReader
        reader=PdfReader(io.BytesIO(content))
        if reader.is_encrypted or len(reader.pages)>100: raise ValueError("Encrypted or oversized PDF")
        segments=[(f"page {i}",page.extract_text() or "") for i,page in enumerate(reader.pages,1)]
    elif ext==".docx":
        from docx import Document
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            if sum(info.file_size for info in z.infolist())>32*1024*1024: raise ValueError("Expanded DOCX too large")
        doc=Document(io.BytesIO(content)); segments=[]; heading=""
        for i,p in enumerate(doc.paragraphs,1):
            if p.style and p.style.name.startswith("Heading"): heading=p.text
            elif p.text.strip(): segments.append((f"paragraph {i}",f"{heading}\n{p.text}" if heading else p.text))
        for i,table in enumerate(doc.tables,1):
            for j,row in enumerate(table.rows,1):
                segments.append((f"table {i}, row {j}"," | ".join(cell.text for cell in row.cells)))
    elif ext==".csv":
        reader=csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
        if not reader.fieldnames or len(reader.fieldnames)>50: raise ValueError("Invalid CSV header")
        segments=[]
        for i,row in enumerate(reader,2):
            if i>1001: raise ValueError("CSV exceeds 1000 rows")
            segments.append((f"row {i}"," | ".join(f"{k}: {v}" for k,v in row.items() if k is not None)))
    elif ext in {".txt",".md"}:
        segments=[(f"section {i}",p) for i,p in enumerate(re.split(r"\n\s*\n",content.decode("utf-8-sig")),1)]
    else: raise ValueError("Supported files: TXT, MD, PDF, DOCX, CSV")
    segments=[(loc,clean_text(t)) for loc,t in segments if clean_text(t)]
    if not segments or sum(len(t) for _,t in segments)>200000: raise ValueError("Empty or oversized extracted text; scanned PDFs need OCR")
    return segments
def make_chunks(scope,filename,content,size=600,overlap=100):
    filename=safe_name(filename)
    doc_id=hashlib.sha256(filename.encode()+b"\0"+content).hexdigest()[:24]
    chunks=[]
    for loc,text in parse_document(filename,content):
        start=0; index=1
        while start<len(text):
            end=min(start+size,len(text))
            if end<len(text):
                boundary=max(text.rfind(" ",start+size//2,end),text.rfind("\n",start+size//2,end))
                if boundary>start: end=boundary
            passage=text[start:end].strip()
            if passage:
                uid=str(uuid.uuid5(uuid.NAMESPACE_URL,f"documind-v2-private:{scope}:{doc_id}:{loc}:{index}:{passage}"))
                chunks.append(Chunk(uid,doc_id,filename,f"{loc}, chunk {index}",passage))
            if end==len(text): break
            start=max(start+1,end-overlap); index+=1
    return chunks
