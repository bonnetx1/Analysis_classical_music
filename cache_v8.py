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
    """Manage the cache SQLite V8 (metadata V7 + vectors of Transformers MERT)."""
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
