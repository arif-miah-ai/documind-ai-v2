# DocuMind V2 — শেখা ও deployment guide

## Colab-এ কী হয়েছে
তুমি ২০টি fictional policy document থেকে ৬৫টি chunk বানিয়েছো। E5 pretrained model-এর প্রতিটি 384-dimensional normalized vector Qdrant-এ index করেছো। প্রশ্নের embedding বানিয়ে cosine search, relevant text retrieval, তারপর Gemini-কে evidence দিয়ে বাংলা/ইংরেজি উত্তরের চেষ্টা হয়েছে। এটা fine-tuning বা LLM training নয়।

## আজকের কাজ (ধাপে ধাপে)
1. ZIP extract করো। Anaconda Prompt-এ README-এর Quick Start অনুযায়ী env বানাও। আগে offline baseline test করো। কোনো API key লাগবে না।
2. `python -m unittest discover -s tests -v` চালিয়ে OK দেখো। এটি code test, model performance evaluation নয়।
3. API start করো, browser-এ /health এবং /docs দেখো। অন্য Prompt-এ smoke script চালাও। localhost 8000 API চলতে থাকবে।
4. দ্বিতীয় Prompt থেকে `cd frontend`, `python -m streamlit run app.py`। Connect & load document list; এই প্রশ্ন করো: কর্মীদের বার্ষিক ছুটি কত দিন? Offline mode-এ document excerpt দেখবে।
5. একটি ছোট TXT upload করো। Include built-in knowledge base বন্ধ করে নতুন ফাইল থেকে প্রশ্ন করো। শেষে delete করো। Demo corpus delete করা যাবে না।
6. Backend বন্ধ করে CPU torch ও semantic requirements install করো (README)। প্রথম E5 run-এ model download হবে। 4GB laptop-এ অন্য ভারী app বন্ধ করে RAM পর্যবেক্ষণ করো; দরকার হলে যথেষ্ট RAM-যুক্ত cloud host ব্যবহার করো। `python -m scripts.check_e5` দিয়ে sample vector similarity check করো।
7. Colab-এর Qdrant URL, Qdrant API key এবং Gemini API key নিজের .env-এ বসাও। Gemini model ও demo collection name package-এ দেওয়া আছে। API key তৈরি করে frontend secret-এ একই মান দাও। Secret কখনো screenshot, GitHub বা chat-এ পাঠাবে না।
8. API আবার চালু করো। /health-এ e5/qdrant/gemini দেখতে হবে। Diagnostics-এ 384D, 65 points। প্রথম inference কিছু সময় নিতে পারে।
9. Dense search ব্যবহার করে বাংলা/ইংরেজি leave question করো: প্রাসঙ্গিক document-এ ২০ দিন। Unknown question-এ refusal প্রত্যাশিত, তবে সব প্রশ্নে metric নিশ্চয়তা নেই। Source citation খুলে সত্যিই evidence আছে কি দেখো।
10. Github push-এর আগে `git status --short` পরীক্ষা করো। .env বা secrets.toml tracked নয়। Docker/Render এবং Streamlit Cloud ধাপ README-এ আছে। Full semantic mode এবং lightweight free baseline আলাদা; low RAM host-এ full semantic guaranteed নয়।

## File flow
data (original documents, QA) -> artifacts (chunks, vectors, metrics) -> artifacts.py (validated data) -> embeddings.py (query/new text embedding) -> storage.py (index) -> retrieval.py (top K) -> generation.py (evidence-grounded answer) -> service.py (full pipeline) -> api.py (HTTP interface) -> frontend/app.py (UI)।

## Debug checklist
- pypdf নেই: `python -m pip install -r requirements.txt` (active env-এ)।
- Connection refused: API Prompt চালু রাখো, URL check করো।
- 401: application API key mismatch; Qdrant বা Gemini provider key দিয়ে Swagger authenticate করা যাবে না।
- 400 Workspace: Swagger-এ random 64 hex character X-Workspace দাও।
- 502 Qdrant: endpoint/key/collection/access rights পরীক্ষা; original demo must contain same 65 points. Private collection create ও write করার rights প্রয়োজন।
- 502 Gemini: নিজের model access, API key, rate limit/quota check।
- E5 error: model files download, CPU Torch install, RAM এবং internet check। Existing 384D collection-এ 768D hash vector ঢোকাবে না।
- Scanned PDF: OCR করে text-based document বানাও।
- Render sleep/wake-up: প্রথম request ধীর হতে পারে; logs check। Full semantic deployment RAM যথেষ্ট না হলে কাজ নাও করতে পারে।
- Streamlit unable to connect: deployed backend URL এবং same application key verify করো, local 127.0.0.1 URL cloud UI-তে কাজ করে না।

## Portfolio claim
“Built a multilingual retrieval-augmented generation application using pretrained multilingual E5, Qdrant Cloud, Gemini, FastAPI and Streamlit. Evaluated on a small synthetic bilingual policy corpus.” Real deployment হওয়ার আগে live URL বা production-ready claim করবে না।
