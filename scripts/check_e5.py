"""Run only after installing CPU PyTorch and semantic requirements."""
import numpy as np
from documind.artifacts import DemoCorpus
from documind.embeddings import Embedder
from documind.settings import Settings,MODEL
s=Settings(embed_provider="e5")
c=DemoCorpus(s)
indices=[0,len(c.chunks)//2,len(c.chunks)-1]
v=Embedder(s).embed([c.chunks[i].text for i in indices])
similarity=np.sum(v*c.vectors[indices],axis=1)
print("Model:",MODEL,"Shape:",v.shape)
print("Saved passage cosine similarity:",similarity)
if not np.all(similarity>.99):
    raise SystemExit("Embeddings differ from the Colab artifacts. Check model revision and encoding.")
print("Sample compatibility check passed.")
