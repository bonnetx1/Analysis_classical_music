import os
import sqlite3
#---------------------------------------------------------------
def export_public_github_db(src_db="musicologie_cache_9.db", dst_db="musicologie_public_github.db"):

    print("--Export the SQLite base and remove identity to the path of local files (file_path)")
    print("--for a secured sharing on Kaggle or GitHub without showing the file hierarchy.")

    if not os.path.exists(src_db):
        raise FileNotFoundError(f"Base source not found : {src_db}")

    if os.path.exists(dst_db):
        os.remove(dst_db)

    src_conn = sqlite3.connect(src_db)
    dst_conn = sqlite3.connect(dst_db)

    dst_conn.execute("""
        CREATE TABLE tracks_cache (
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

    dst_conn.execute("""
        CREATE TABLE transformer_embeddings (
            file_hash TEXT PRIMARY KEY,
            model_name TEXT,
            emb_shape TEXT,
            emb_blob BLOB,
            segments_json TEXT
        )
    """)

    cur = src_conn.execute("""
        SELECT file_hash, composer, work, track, duration,
               chroma_shape, chroma_blob, mean_chroma_blob, harmonic_entropy
        FROM tracks_cache
    """)
    tracks_rows = []
    for r in cur.fetchall():
        anon_path = f"github_dataset/{r[1]}/{r[2]}/{r[3]}.mp3"
        tracks_rows.append((r[0], anon_path, r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]))

    dst_conn.executemany("""
        INSERT INTO tracks_cache VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, tracks_rows)

    cur_emb = src_conn.execute("""
        SELECT file_hash, model_name, emb_shape, emb_blob, segments_json
        FROM transformer_embeddings
    """)
    emb_rows = cur_emb.fetchall()
    dst_conn.executemany("""
        INSERT INTO transformer_embeddings VALUES (?, ?, ?, ?, ?)
    """, emb_rows)

    dst_conn.commit()
    src_conn.close()
    dst_conn.close()

    print(f"--Export finished with success : {dst_db}")
    print(f"--Works indexed (path anonymised) : {len(tracks_rows)}")
    print(f"--Vectors Transformers MERT exported   : {len(emb_rows)}")
#-----------------------------------------------------------------
if __name__ == "__main__":
    print("****************************************")
    export_public_github_db()
    print("************** END **********************")
