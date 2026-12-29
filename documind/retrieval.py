"""Notebook-compatible BM25, dense cosine and reciprocal rank fusion."""
from collections import Counter,defaultdict
import math
import numpy as np
from .documents import terms

def bm25_rank(query,chunks,limit=20):
    if not chunks: return []
    tokens=[terms(c.filename.replace("_"," ")+" "+c.text) for c in chunks]
    counters=[Counter(t) for t in tokens]
    lengths=np.array([len(t) for t in tokens]); avg=max(float(lengths.mean()),1)
    df=Counter(t for counts in counters for t in counts); score=np.zeros(len(chunks))
    for term in set(terms(query)):
        f=np.array([c.get(term,0) for c in counters],dtype=float)
        frequency=df.get(term,0); idf=math.log(1+(len(chunks)-frequency+0.5)/(frequency+0.5))
        score+=idf*f*2.5/(f+1.5*(0.25+0.75*lengths/avg))
    return [(chunks[int(i)],float(score[i])) for i in np.argsort(-score,kind="stable")[:limit] if score[i]>0]

def dense_rank(q,rows,threshold,limit=20):
    hits=[(c,float(np.dot(q,v))) for c,v in rows]
    return sorted((x for x in hits if x[1]>threshold),key=lambda x:(-x[1],x[0].id))[:limit]

def rrf(*rankings,constant=60):
    scores=defaultdict(float); chunks={}
    for ranking in rankings:
        for rank,(c,_) in enumerate(ranking,1):
            chunks[c.id]=c; scores[c.id]+=1/(constant+rank)
    return sorted([(chunks[k],v) for k,v in scores.items()],key=lambda x:(-x[1],x[0].id))
