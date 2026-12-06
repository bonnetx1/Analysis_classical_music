print("--Import libs in moteur_rag_v9b:")
print("--os,glob,sqlite3,requests,numpy,torch,librosa,faiss")
import os
import glob
import sqlite3
import requests
import numpy as np
import torch
import librosa
import faiss
faiss.omp_set_num_threads(1)
print("--transformers,sentence_transformers,pypdf,cache_v8")
from transformers import AutoFeatureExtractor, AutoModel
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
#from cache_v8 import MusicologyCacheV8, compute_fast_file_hash
import os
import json
import shutil
import sqlite3
import hashlib
import numpy as np

#-------------------------------------------------------------------
def compute_fast_file_hash(filepath):
    stat = os.stat(filepath)
    h = hashlib.sha256()
    h.update(f"{stat.st_size}_{stat.st_mtime_ns}".encode())
    with open(filepath, "rb") as f:
        h.update(f.read(65536))
    return h.hexdigest()

#-------------------------------------------------------------------
class MusicologyCacheV8:
    """Gere le cache SQLite V8 (metadonnees V7 + vecteurs Transformers MERT)."""
    #-------------------------------------------------------------------
    def __init__(self, db_path="musicologie_cache_8.db", legacy_db="musicologie_cache_3.db"):
        self.db_path = db_path
        if not os.path.exists(self.db_path) and os.path.exists(legacy_db):
            shutil.copy2(legacy_db, self.db_path)
        self._init_db()
    #-------------------------------------------------------------------
    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS tracks_cache (
                    file_hash TEXT PRIMARY KEY,
                    file_path TEXT,
                    composer TEXT,
                    work TEXT,
                    track TEXT,
                    duration REAL,
                    chroma_shape TEXT,
                    chroma_blob BLOB,
                    mean_chroma_blob BLOB,
                    harmonic_entropy REAL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS transformer_embeddings (
                    file_hash TEXT PRIMARY KEY,
                    model_name TEXT,
                    emb_shape TEXT,
                    emb_blob BLOB,
                    segments_json TEXT
                )
            """)
            conn.commit()
    #-------------------------------------------------------------------
    def get_embeddings(self, file_hash, model_name):
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "SELECT emb_shape, emb_blob, segments_json FROM transformer_embeddings "
                "WHERE file_hash = ? AND model_name = ?",
                (file_hash, model_name)
            )
            row = cur.fetchone()
            if not row:
                return None
            shape = tuple(map(int, row[0].split(",")))
            vectors = np.frombuffer(row[1], dtype=np.float32).reshape(shape)
            segments = json.loads(row[2])
            return {"vectors": vectors, "segments": segments}
    #-------------------------------------------------------------------
    def put_embeddings(self, item, model_name):
        shape_str = ",".join(map(str, item["vectors"].shape))
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO transformer_embeddings
                (file_hash, model_name, emb_shape, emb_blob, segments_json)
                VALUES (?, ?, ?, ?, ?)
            """, (
                item["file_hash"],
                model_name,
                shape_str,
                item["vectors"].astype(np.float32).tobytes(),
                json.dumps(item["segments"])
            ))
            conn.commit()
    #-------------------------------------------------------------------
    def list_all_metadata(self, model_name="m-a-p/MERT-v1-95M"):
        if not os.path.exists(self.db_path):
            return []
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("""
                SELECT t.file_hash, t.file_path, t.composer, t.work, t.track,
                       t.duration, t.harmonic_entropy, e.file_hash IS NOT NULL
                FROM tracks_cache t
                LEFT JOIN transformer_embeddings e
                  ON t.file_hash = e.file_hash AND e.model_name = ?
                ORDER BY t.composer, t.work, t.track
            """, (model_name,))
            return [
                {
                    "id": f"{r[2]}::{r[3]}::{r[4]}",
                    "file_hash": r[0],
                    "path": r[1],
                    "composer": r[2],
                    "work": r[3],
                    "track": r[4],
                    "duration": round(r[5], 1),
                    "harmonic_entropy": round(r[6], 3),
                    "vecteurs_mert": bool(r[7]),
                    "existe_sur_disque": os.path.exists(r[1])
                }
                for r in cur.fetchall()
            ]
#-------------------------------------------------------------------
def _merge_contiguous_segments(raw_matches, max_gap_sec=8.0):
    if not raw_matches:
        return []
    grouped = {}
    for m in raw_matches:
        grouped.setdefault((m["source_id"], m["target_id"]), []).append(m)
    merged = []
    for _, items in grouped.items():
        items.sort(key=lambda x: (x["source_start"], x["target_start"]))
        cur = dict(items[0])
        sims = [cur["similarity"]]
        for nxt in items[1:]:
            if -12.0 <= (nxt["source_start"] - cur["source_end"]) <= max_gap_sec and -12.0 <= (nxt["target_start"] - cur["target_end"]) <= max_gap_sec:
                cur["source_end"] = max(cur["source_end"], nxt["source_end"])
                cur["target_end"] = max(cur["target_end"], nxt["target_end"])
                sims.append(nxt["similarity"])
            else:
                dur = round(cur["source_end"] - cur["source_start"], 1)
                cur["duration_sec"] = dur
                cur["similarity"] = round(min(0.999, float(np.mean(sims)) * min(1.06, 0.96 + 0.1 * min(dur / 45.0, 1.0))), 3)
                merged.append(cur)
                cur, sims = dict(nxt), [nxt["similarity"]]
        dur = round(cur["source_end"] - cur["source_start"], 1)
        cur["duration_sec"] = dur
        cur["similarity"] = round(min(0.999, float(np.mean(sims)) * min(1.06, 0.96 + 0.1 * min(dur / 45.0, 1.0))), 3)
        merged.append(cur)
    return sorted(merged, key=lambda x: x["similarity"], reverse=True)
#-------------------------------------------------------------------
class MusicTransformerEngine:
    """Encodeur audio MERT + Blanchiment SVD Global + Hybride Harmonique + Fusion temporelle."""
    def __init__(self, model_name="m-a-p/MERT-v1-95M"):
        self.model_name = model_name
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.processor = AutoFeatureExtractor.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True).to(self.device)
        self.model.eval()
        self.sr = self.processor.sampling_rate
    #-----------------------------------------------------------
    def encode_track(self, file_path, win_sec=12.0, hop_sec=6.0):
        y, _ = librosa.load(file_path, sr=self.sr, mono=True)
        win_len, hop_len = int(win_sec * self.sr), int(hop_sec * self.sr)
        vectors, segments = [], []
        for start in range(0, max(1, len(y) - win_len + 1), hop_len):
            chunk = y[start:start + win_len]
            if len(chunk) < win_len * 0.6:
                continue
            inputs = self.processor(chunk, sampling_rate=self.sr, return_tensors="pt").to(self.device)
            with torch.no_grad():
                emb = self.model(**inputs).last_hidden_state.mean(dim=1).squeeze().cpu().numpy().astype(np.float32)
            vectors.append(emb / (np.linalg.norm(emb) + 1e-8))
            segments.append({"start_sec": round(start / self.sr, 1), "end_sec": round((start + len(chunk)) / self.sr, 1)})
        return np.array(vectors, dtype=np.float32), segments
    #-----------------------------------------------------------
    def _load_mean_chromas(self, db_path):
        chromas = {}
        if os.path.exists(db_path):
            with sqlite3.connect(db_path) as conn:
                for fh, blob in conn.execute("SELECT file_hash, mean_chroma_blob FROM tracks_cache WHERE mean_chroma_blob IS NOT NULL"):
                    v = np.frombuffer(blob, dtype=np.float32)
                    chromas[fh] = v / (np.linalg.norm(v) + 1e-8)
        return chromas
    #-----------------------------------------------------------
    def _compute_global_whitening_params(self, db_path, fallback_mat):
        """Apprend la transformation SVD sur toute la base SQLite pour des scores stables."""
        global_vecs = []
        if os.path.exists(db_path):
            with sqlite3.connect(db_path) as conn:
                cur = conn.execute(
                    "SELECT emb_shape, emb_blob FROM transformer_embeddings WHERE model_name = ?",
                    (self.model_name,)
                )
                for shape_str, blob in cur.fetchall():
                    shape = tuple(map(int, shape_str.split(",")))
                    global_vecs.append(np.frombuffer(blob, dtype=np.float32).reshape(shape))

        ref_mat = np.vstack(global_vecs).astype(np.float32) if len(global_vecs) > 0 else fallback_mat
        mean_vec = np.mean(ref_mat, axis=0, keepdims=True)
        centered = ref_mat - mean_vec
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        k = min(64, vt.shape[0])
        W = vt[:k].T / (s[:k] + 1e-5)
        return mean_vec, W
#-----------------------------------------------------------
    def sync_and_search(self, tracks_meta, db_path="musicologie_cache_8.db", threshold=0.55, top_k=15, hybrid_weight=0.20, progress_cb=None):
        cache = MusicologyCacheV8(db_path=db_path)
        mean_chromas = self._load_mean_chromas(db_path)
        all_vecs, lookup = [], []
        for idx, t in enumerate(tracks_meta):
            if progress_cb:
                progress_cb(idx + 1, len(tracks_meta), f"Embeddings MERT : {t['track']}")
            fhash = t.get("file_hash") or compute_fast_file_hash(t["path"])
            t["file_hash"] = fhash
            cached = cache.get_embeddings(fhash, self.model_name)
            if cached is None and os.path.exists(t["path"]):
                vecs, segs = self.encode_track(t["path"])
                if len(vecs) > 0:
                    cache.put_embeddings({"file_hash": fhash, "vectors": vecs, "segments": segs}, self.model_name)
                    cached = {"vectors": vecs, "segments": segs}
            if cached and len(cached["vectors"]) > 0:
                for i, seg in enumerate(cached["segments"]):
                    all_vecs.append(cached["vectors"][i])
                    lookup.append((t, seg))

        if len(all_vecs) < 2:
            return []

        raw_mat = np.vstack(all_vecs).astype(np.float32)
        mean_vec, W = self._compute_global_whitening_params(db_path, raw_mat)
        whitened = (raw_mat - mean_vec) @ W
        mat = (whitened / (np.linalg.norm(whitened, axis=1, keepdims=True) + 1e-8)).astype(np.float32)

        index = faiss.IndexFlatIP(mat.shape[1])
        index.add(mat)
        scores, indices = index.search(mat, min(top_k, len(all_vecs)))

        raw_matches = []
        for q_i, (src_t, src_s) in enumerate(lookup):
            c_src = mean_chromas.get(src_t["file_hash"])
            for rank in range(1, scores.shape[1]):
                tgt_t, tgt_s = lookup[int(indices[q_i, rank])]
                if src_t["composer"] == tgt_t["composer"] and src_t["work"] == tgt_t["work"]:
                    continue
                mert_sim = max(0.0, float(scores[q_i, rank]))
                c_tgt = mean_chromas.get(tgt_t["file_hash"])
                harm_sim = float(np.dot(c_src, c_tgt)) if (c_src is not None and c_tgt is not None) else mert_sim
                final_sim = (1.0 - hybrid_weight) * mert_sim + hybrid_weight * harm_sim
                if final_sim >= threshold:
                    raw_matches.append({
                        "type": "INTER_COMPOSERS" if src_t["composer"] != tgt_t["composer"] else "INTRA_COMPOSER",
                        "similarity": round(final_sim, 3), "duration_sec": round(src_s["end_sec"] - src_s["start_sec"], 1),
                        "source_id": src_t["id"], "source_composer": src_t["composer"], "source_work": src_t["work"],
                        "source_track": src_t["track"], "source_path": src_t["path"],
                        "source_start": src_s["start_sec"], "source_end": src_s["end_sec"],
                        "target_id": tgt_t["id"], "target_composer": tgt_t["composer"], "target_work": tgt_t["work"],
                        "target_track": tgt_t["track"], "target_path": tgt_t["path"],
                        "target_start": tgt_s["start_sec"], "target_end": tgt_s["end_sec"]
                    })
        return _merge_contiguous_segments(raw_matches)
#-------------------------------------------------------------------
class MusicologyRAGAgent:
    """Indexe les notices PDF/TXT et interroge Ollama en local."""
    #-----------------------------------------------------------
    def __init__(self, docs_dir="./notices_musicologiques"):
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
        self.chunks, self.index = [], None
        if os.path.isdir(docs_dir):
            texts = []
            for p in glob.glob(os.path.join(docs_dir, "**/*.*"), recursive=True):
                ext = os.path.splitext(p)[1].lower()
                raw = open(p, encoding="utf-8", errors="ignore").read() if ext in (".txt", ".md") else (
                    "".join(pg.extract_text() or "" for pg in PdfReader(p).pages) if ext == ".pdf" else ""
                )
                for i in range(0, len(raw), 550):
                    snippet = raw[i:i + 650].strip()
                    if len(snippet) > 80:
                        texts.append(snippet)
                        self.chunks.append({"source": os.path.basename(p), "text": snippet})
            if texts:
                vecs = self.encoder.encode(texts, normalize_embeddings=True).astype(np.float32)
                self.index = faiss.IndexFlatIP(vecs.shape[1])
                self.index.add(vecs)
    #-----------------------------------------------------------
    def explain(self, m, ollama_model="mistral"):
        docs = []
        if self.index is not None:
            # Pensez aussi à traduire les mots-clés de recherche vectorielle pour vos documents anglais
            q = f"{m['source_composer']} {m['source_work']} {m['target_composer']} {m['target_work']} style harmony orchestration"
            qv = self.encoder.encode([q], normalize_embeddings=True).astype(np.float32)
            _, idxs = self.index.search(qv, min(4, len(self.chunks)))
            docs = [self.chunks[i] for i in idxs[0] if i >= 0]
            
        ctx = "\n".join(f"[{d['source']}] {d['text']}" for d in docs) or "No musicological notes available."
        
        prompt = (
            f"You are an expert musicologist. An audio Transformer (MERT) detected a musical similarity ({m['similarity']}) between:\n"
            f"- A: {m['source_composer']} - {m['source_work']} ({m['source_track']}, {m['source_start']}s-{m['source_end']}s)\n"
            f"- B: {m['target_composer']} - {m['target_work']} ({m['target_track']}, {m['target_start']}s-{m['target_end']}s)\n\n"
            f"Musicological notes:\n{ctx}\n\n"
            f"Explain the musical relationships (orchestration, harmony, phrasing, or quotation) in English, citing the provided sources."
        )
        
        r = requests.post("http://localhost:11434/api/generate", json={"model": ollama_model, "prompt": prompt, "stream": False}, timeout=90)
        r.raise_for_status()
        return r.json().get("response", ""), docs
#--------------------------------------------------------------------
