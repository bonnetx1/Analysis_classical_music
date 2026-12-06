# AI Musicology v9c — Comparative Analysis of classical music works with audio Transformers (MERT) & RAG

A**I Musicology v9c** is an application of musicology analysis assisted by AI which allows to detect musical links  (themes, styles, harmoniies and orchestral structures between music works of the same composer or between different composers.

This project has been designed and developped in collaboration between the github user and **Google AI (Gemini)**.

---

##  Technical Architecture

1. D**eep audio encoding (`m-a-p/MERT-v1-95M` / `330M`)** : Slicing of the works in sliding windows of 12 sec. (steps of 6 sec.) and extraction of items with audio pretrained transformers.
2. **SVD Global Whitening** : Centering and whitening by decomposition in singular values  (SVD, projection on 64 main items) computed on the full set of the corpus SQLite in order to reduct the anisotrpy of the embeddings and to remove the false positives.
3. **Score Hybrid Harmonic (MERT + Chroma)** : Weighted combination between the cosine similarity of MERT vectors weighted and global harmonic similarity (mean Chroma profile), dynamic setting with a sliding cursor.
4. F**ast indexation (`FAISS`) & Temporal Fusion** : Search of the close neighbors and fusion of the close segments  or overlapping in identical theme. 
5. **Musicological Agent RAG (`SentenceTransformers` + `Ollama`)** : Searching in musicological local notices (PDF/TXT) to genrate a context analysis (harmony, orchestration, phrase, citations) with a local LLM (`mistral`).
6. K**nowledge Graph (`NetworkX` / `Neo4j`)** : Export of relations between composers and works or similar themes by Cypher script or direct injection in Neo4j.

---

## Project Structure

* `app_v9c_eng.py` : Interactive user interface using Streamlit (filter by composer, setting of the threshold and hybrid weight, audio play of matching sequences, grouped export, RAG and Neo4j).
* `moteur_rag_v9c.py` : Inference motor MERT, blanchiment global SVD whitening, FAISS search and RAG Ollama agent.
* `cache_v8.py` : Management of the incremental database SQLite keeping the harmonic profils and MERT embeddings.
* `analyse_mp3_backend_v8.py` : Tool for audio extraction, sample splitting MP3 (`ffmpeg`) and Neo4j graph generation.
* `export_db.py` : Tool allowing to export a anonym version of the SQLite for public sharing.

---

## Installation and execution

### Global tools
* Python 3.12
* `ffmpeg` installed for the splitting and listening of the short samples 
* [Ollama](https://ollama.com/) locally installed `mistral`  model (`ollama pull mistral`)

### Dépendances Python
```bash
pip install streamlit pandas numpy scipy librosa soundfile torch transformers faiss-cpu sentence-transformers pypdf networkx requests neo4j
```

###  Startup with the command main.sh
```bash
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
streamlit run app_v9.py
```

---

##  Legal aspects, interpretation rights and attribution 

* **No MP3 files in this repository***** : Even if the classical works are in the public domain , the audio recording are protected by rights**s (musicians and productor of the discs)*. To respect these rights, no MP3 files are supplied. 
* **Reproductiion with Embeddings** : Only the source code and the mathematical abstracts vectors (pre-computed embeddings and anonymised by `export_kaggle_db.py`) can be publically shared. To analyze your own audio files, load your MP3 in the folder hierarchy `./mp3_dir_v3/<Composer>/<Work>/<Sub-Title>.mp3`.
* **Attribution** : The developped code in collaboration of the project owner and **Google gemini AI**.
