import os
import io
import hashlib
import sqlite3
import subprocess
import tempfile
import numpy as np
import librosa
import networkx as nx
from scipy.spatial.distance import cosine
from concurrent.futures import ThreadPoolExecutor, as_completed
#------------------------------------------------------------------------------
try:
    from neo4j import GraphDatabase
    NEO4J_AVAILABLE = True
except ImportError:
    NEO4J_AVAILABLE = False

# =====================================================================
# 1. CACHE MANAGEMENT CACHE SQLITE INCREMENTAL
# =====================================================================
class AudioFeatureCache:
    """Storage the musical fingerprint on disk to avoid to calculate again all the MP3 files."""
    def __init__(self, db_path="musicologie_cache.db"):
        self.db_path = db_path
        self._init_db()
#------------------------------------------------------------------------------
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
            conn.commit()
#------------------------------------------------------------------------------
    def get(self, file_hash):
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "SELECT composer, work, track, duration, chroma_shape, chroma_blob, mean_chroma_blob, harmonic_entropy "
                "FROM tracks_cache WHERE file_hash = ?",
                (file_hash,)
            )
            row = cur.fetchone()
            if not row:
                return None
            shape = tuple(map(int, row[4].split(",")))
            chroma = np.frombuffer(row[5], dtype=np.float32).reshape(shape)
            mean_chroma = np.frombuffer(row[6], dtype=np.float32)
            return {
                "composer": row[0],
                "work": row[1],
                "track": row[2],
                "duration": row[3],
                "chroma": chroma,
                "mean_chroma": mean_chroma,
                "harmonic_entropy": row[7]
            }
#------------------------------------------------------------------------------
    def list_all_metadata(self):
        if not os.path.exists(self.db_path):
            return []
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "SELECT file_hash, file_path, composer, work, track, duration, harmonic_entropy "
                "FROM tracks_cache ORDER BY composer, work, track"
            )
            rows = cur.fetchall()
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
                    "existe_sur_disque": os.path.exists(r[1])
                }
                for r in rows
            ]
#------------------------------------------------------------------------------
    def put(self, item):
        shape_str = ",".join(map(str, item["chroma"].shape))
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO tracks_cache
                (file_hash, file_path, composer, work, track, duration, chroma_shape, chroma_blob, mean_chroma_blob, harmonic_entropy)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                item["file_hash"],
                item["path"],
                item["composer"],
                item["work"],
                item["track"],
                item["duration"],
                shape_str,
                item["chroma"].astype(np.float32).tobytes(),
                item["mean_chroma"].astype(np.float32).tobytes(),
                float(item["harmonic_entropy"])
            ))
            conn.commit()
#------------------------------------------------------------------------------
def compute_fast_file_hash(filepath):
    stat = os.stat(filepath)
    h = hashlib.sha256()
    h.update(f"{stat.st_size}_{stat.st_mtime_ns}".encode())
    with open(filepath, "rb") as f:
        h.update(f.read(65536))
    return h.hexdigest()
#------------------------------------------------------------------------------
# =====================================================================
# 2. EXTRACT OPTIMIZED AUDIO OPTIMISEE (APPLE SILICON / 16GB RAM)
# =====================================================================
def scan_mp3_directory(root_dir):
    tracks = []
    if not os.path.exists(root_dir):
        return tracks
    for composer in sorted(os.listdir(root_dir)):
        comp_path = os.path.join(root_dir, composer)
        if not os.path.isdir(comp_path) or composer.startswith("."):
            continue
        for work in sorted(os.listdir(comp_path)):
            work_path = os.path.join(comp_path, work)
            if not os.path.isdir(work_path) or work.startswith("."):
                continue
            for filename in sorted(os.listdir(work_path)):
                if filename.lower().endswith(".mp3") and not filename.startswith("."):
                    full_path = os.path.join(work_path, filename)
                    track_name = os.path.splitext(filename)[0]
                    tracks.append({
                        "composer": composer,
                        "work": work,
                        "track": track_name,
                        "path": full_path,
                        "id": f"{composer}::{work}::{track_name}",
                        "file_hash": compute_fast_file_hash(full_path)
                    })
    return tracks
#------------------------------------------------------------------------------
def _extract_single_track(track_info, sr=11025, hop_length=2048):
    try:
        y, sr = librosa.load(track_info["path"], sr=sr, mono=True, dtype=np.float32)
        duration = float(len(y) / sr)
        if duration < 5.0:
            return None

        y_harmonic = librosa.effects.harmonic(y, margin=3.0)
        chroma = librosa.feature.chroma_cens(
            y=y_harmonic, sr=sr, hop_length=hop_length
        ).astype(np.float32)

        mean_chroma = np.mean(chroma, axis=1).astype(np.float32)
        prob = mean_chroma / (np.sum(mean_chroma) + 1e-8)
        entropy = float(-np.sum(prob * np.log2(prob + 1e-8)))

        res = dict(track_info)
        res.update({
            "duration": duration,
            "chroma": chroma,
            "mean_chroma": mean_chroma,
            "harmonic_entropy": entropy
        })
        return res
    except Exception as e:
        res = dict(track_info)
        res["error"] = str(e)
        return res

# =====================================================================
# 3. DISCRIMINATION DETECTION MODULATED (CENS + DELTAS + RETUNING)
# =====================================================================
def _build_discriminative_feature(chroma, use_cens_norm=True, use_deltas=True, delta_weight=1.2):
    """
    Build the musical fingerprint according to the settings :
    - use_cens_norm : apply a global normalization CENS (preserving the dynamic contrast)
                      or apply a normalization L2 by frame (chroma standard).
    - use_deltas : add the melodic/harmonic transitions (temporal derivation).
    - delta_weight : weights give melodic movement according to static melodies.
    """
    feat = chroma.astype(np.float32)

    if use_cens_norm:
        mean = np.mean(feat)
        std = np.std(feat) + 1e-6
        base_feat = ((feat - mean) / std).astype(np.float32)
    else:
        norm = np.linalg.norm(feat, axis=0, keepdims=True) + 1e-6
        base_feat = (feat / norm).astype(np.float32)

    if not use_deltas:
        return base_feat

    delta = librosa.feature.delta(base_feat, width=5)
    d_std = np.std(delta) + 1e-6
    z_delta = (delta / d_std).astype(np.float32)

    return np.vstack([base_feat, delta_weight * z_delta]).astype(np.float32)
#------------------------------------------------------------------------------
def _merge_contiguous_matches(raw_matches, max_gap_sec=4.0):
    """
    Merge the consecutive windows or overlaps having the same transposition 
    and compute a global score which gives a value of the temporal contunity of the theme.
    """
    if not raw_matches:
        return []

    grouped = {}
    for m in raw_matches:
        key = (m["source_id"], m["target_id"], m["transposition_semitones"])
        grouped.setdefault(key, []).append(m)

    merged_all = []
    for key, items in grouped.items():
        items.sort(key=lambda x: (x["source_start"], x["target_start"]))
        current = dict(items[0])
        sim_list = [current["similarity"]]

        for nxt in items[1:]:
            src_gap = nxt["source_start"] - current["source_end"]
            tgt_gap = nxt["target_start"] - current["target_end"]

            if -15.0 <= src_gap <= max_gap_sec and -15.0 <= tgt_gap <= max_gap_sec:
                current["source_end"] = max(current["source_end"], nxt["source_end"])
                current["target_end"] = max(current["target_end"], nxt["target_end"])
                sim_list.append(nxt["similarity"])
            else:
                dur = round(current["source_end"] - current["source_start"], 1)
                base_sim = float(np.mean(sim_list))
                continuity_factor = min(1.08, 0.92 + 0.16 * min(dur / 45.0, 1.0))
                current["similarity"] = round(min(0.999, base_sim * continuity_factor), 3)
                current["duration_sec"] = dur
                merged_all.append(current)
                current = dict(nxt)
                sim_list = [current["similarity"]]

        dur = round(current["source_end"] - current["source_start"], 1)
        base_sim = float(np.mean(sim_list))
        continuity_factor = min(1.08, 0.92 + 0.16 * min(dur / 45.0, 1.0))
        current["similarity"] = round(min(0.999, base_sim * continuity_factor), 3)
        current["duration_sec"] = dur
        merged_all.append(current)

    best_per_pair = {}
    for m in merged_all:
        pair_key = (m["source_id"], m["target_id"])
        rank_score = m["similarity"] + 0.003 * min(m["duration_sec"], 90.0)
        if pair_key not in best_per_pair or rank_score > best_per_pair[pair_key][0]:
            best_per_pair[pair_key] = (rank_score, m)

    return sorted([v[1] for v in best_per_pair.values()], key=lambda x: x["similarity"], reverse=True)
#------------------------------------------------------------------------------
def find_theme_matches_with_timestamps(
    tracks_data,
    motif_sec=12.0,
    sr=11025,
    hop_length=2048,
    similarity_threshold=0.52,
    use_cens_norm=True,
    use_deltas=True,
    delta_weight=1.2,
    strict_tempo=True,
    contrast_power=1.6
):
    """
    Compare the samples with subsequent DTW on modulated fingerprint (CENS, Deltas, DTW strict).
    """
    fps = sr / hop_length
    motif_frames = max(10, int(motif_sec * fps))
    raw_matches = []
    n = len(tracks_data)

    step_sizes = np.array([[1, 1], [1, 2], [2, 1]], dtype=np.int32)
    weights_mul = np.array([1.0, 2.8, 2.8] if strict_tempo else [1.0, 2.0, 2.0], dtype=np.float64)

    features_list = [
        _build_discriminative_feature(
            t["chroma"],
            use_cens_norm=use_cens_norm,
            use_deltas=use_deltas,
            delta_weight=delta_weight
        )
        for t in tracks_data
    ]

    for i in range(n):
        t1 = tracks_data[i]
        f1 = features_list[i]
        if f1.shape[1] < motif_frames * 2:
            continue

        step = max(1, motif_frames // 2)
        candidate_starts = range(0, f1.shape[1] - motif_frames, step)

        for start_idx in candidate_starts:
            query_motif = f1[:, start_idx:start_idx + motif_frames]
            src_start_sec = round(start_idx / fps, 1)
            src_end_sec = round((start_idx + motif_frames) / fps, 1)

            for j in range(i + 1, n):
                t2 = tracks_data[j]
                if t1["work"] == t2["work"] and t1["composer"] == t2["composer"]:
                    continue

                f2 = features_list[j]
                if f2.shape[1] < motif_frames:
                    continue

                best_sim = 0.0
                best_shift = 0
                best_tgt_start = 0.0
                best_tgt_end = 0.0

                for shift in range(12):
                    if use_deltas and query_motif.shape[0] == 24:
                        shifted_chroma = np.roll(query_motif[:12, :], shift, axis=0)
                        shifted_delta = np.roll(query_motif[12:, :], shift, axis=0)
                        shifted_query = np.vstack([shifted_chroma, shifted_delta])
                    else:
                        shifted_query = np.roll(query_motif, shift, axis=0)

                    D, wp = librosa.sequence.dtw(
                        X=shifted_query,
                        Y=f2,
                        metric="cosine",
                        subseq=True,
                        step_sizes_sigma=step_sizes,
                        weights_mul=weights_mul
                    )
                    end_frame_y = int(np.argmin(D[-1, :]))
                    start_frame_y = int(wp[-1, 1])
                    matched_frames_y = max(1, end_frame_y - start_frame_y)
                    matched_dur_sec = matched_frames_y / fps

                    if matched_dur_sec < motif_sec * 0.65 or matched_dur_sec > motif_sec * 1.55:
                        continue

                    norm_factor = float(motif_frames + matched_frames_y) * 0.5
                    avg_cosine_dist = float(D[-1, end_frame_y]) / norm_factor
                    raw_sim = max(0.0, 1.0 - avg_cosine_dist)
                    similarity = float(raw_sim ** contrast_power)

                    if similarity > best_sim:
                        best_sim = similarity
                        best_shift = shift
                        best_tgt_start = round(start_frame_y / fps, 1)
                        best_tgt_end = round(end_frame_y / fps, 1)

                if best_sim >= similarity_threshold:
                    relation_type = "INTER_COMPOSITEURS" if t1["composer"] != t2["composer"] else "INTRA_COMPOSITEUR"
                    raw_matches.append({
                        "source_id": t1["id"],
                        "source_composer": t1["composer"],
                        "source_work": t1["work"],
                        "source_track": t1["track"],
                        "source_path": t1["path"],
                        "source_start": src_start_sec,
                        "source_end": src_end_sec,
                        "target_id": t2["id"],
                        "target_composer": t2["composer"],
                        "target_work": t2["work"],
                        "target_track": t2["track"],
                        "target_path": t2["path"],
                        "target_start": best_tgt_start,
                        "target_end": best_tgt_end,
                        "similarity": round(best_sim, 3),
                        "transposition_semitones": best_shift,
                        "type": relation_type
                    })

    return _merge_contiguous_matches(raw_matches, max_gap_sec=4.0)
#------------------------------------------------------------------------------
def compute_innovation_scores(tracks_data):
    if len(tracks_data) < 2:
        return []
    all_means = np.array([t["mean_chroma"] for t in tracks_data])
    corpus_centroid = np.mean(all_means, axis=0)
    results = []
    for t in tracks_data:
        novelty = float(cosine(t["mean_chroma"], corpus_centroid))
        score = round(novelty * 100 + t["harmonic_entropy"] * 5, 2)
        results.append({
            "id": t["id"],
            "composer": t["composer"],
            "work": t["work"],
            "track": t["track"],
            "path": t["path"],
            "duration": round(t["duration"], 1),
            "novelty_distance": round(novelty, 4),
            "harmonic_entropy": round(t["harmonic_entropy"], 3),
            "innovation_score": score
        })
    return sorted(results, key=lambda x: x["innovation_score"], reverse=True)

# =====================================================================
# 4. EXPORT & LISTEN TO CUT AUDIO SAMPLES
# =====================================================================
def _sanitize_filename(text):
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in text)[:40]
#------------------------------------------------------------------------------
def get_audio_snippet_bytes(input_path, start_sec, end_sec, padding_sec=1.5):
    """
    Extract a short audio samples in bytes (MP3 or WAV) for lecture Base64 dans Safari.
    """
    s_start = max(0.0, start_sec - padding_sec)
    raw_dur = (end_sec - start_sec) + 2 * padding_sec
    s_dur = min(45.0, max(2.0, raw_dur))

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", str(round(s_start, 2)),
            "-t", str(round(s_dur, 2)),
            "-i", input_path,
            "-acodec", "libmp3lame", "-b:a", "96k",
            tmp_path
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode == 0 and os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
            with open(tmp_path, "rb") as f:
                return f.read(), "audio/mp3"
    except Exception:
        pass
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    try:
        import soundfile as sf
        y, sr = librosa.load(input_path, sr=16000, offset=s_start, duration=s_dur, mono=True)
        buf = io.BytesIO()
        sf.write(buf, y, sr, format="WAV")
        return buf.getvalue(), "audio/wav"
    except Exception:
        return None, None

#------------------------------------------------------------------------------
def export_matched_audio_clips(matches, output_dir="extraits_themes_detectes", padding_sec=2.0):
    os.makedirs(output_dir, exist_ok=True)
    exported_pairs = []

    for idx, m in enumerate(matches, start=1):
        sim_pct = int(round(m["similarity"] * 100))
        c1 = _sanitize_filename(m["source_composer"])
        w1 = _sanitize_filename(m["source_work"])
        c2 = _sanitize_filename(m["target_composer"])
        w2 = _sanitize_filename(m["target_work"])

        pair_prefix = f"Paire_{idx:03d}_Sim{sim_pct}pct_{c1}_vs_{c2}"

        s1_start = max(0.0, m["source_start"] - padding_sec)
        s1_dur = max(2.0, (m["source_end"] - m["source_start"]) + 2 * padding_sec)
        out_src = os.path.join(output_dir, f"{pair_prefix}_A_{c1}_{w1}_{int(m['source_start'])}s.mp3")

        s2_start = max(0.0, m["target_start"] - padding_sec)
        s2_dur = max(2.0, (m["target_end"] - m["target_start"]) + 2 * padding_sec)
        out_tgt = os.path.join(output_dir, f"{pair_prefix}_B_{c2}_{w2}_{int(m['target_start'])}s.mp3")

        ok_src = _cut_mp3_segment(m["source_path"], out_src, s1_start, s1_dur)
        ok_tgt = _cut_mp3_segment(m["target_path"], out_tgt, s2_start, s2_dur)

        if ok_src and ok_tgt:
            exported_pairs.append({
                "paire": idx,
                "similarite": m["similarity"],
                "duree_sec": m.get("duration_sec", round(m["source_end"] - m["source_start"], 1)),
                "type": m["type"],
                "transposition": m["transposition_semitones"],
                "fichier_A": out_src,
                "fichier_B": out_tgt
            })

    return exported_pairs
#------------------------------------------------------------------------------
def _cut_mp3_segment(input_path, output_path, start_sec, duration_sec):
    try:
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", str(round(start_sec, 2)),
            "-t", str(round(duration_sec, 2)),
            "-i", input_path,
            "-c", "copy",
            output_path
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode == 0 and os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            return True
    except FileNotFoundError:
        pass

    try:
        import soundfile as sf
        y, sr = librosa.load(input_path, sr=22050, offset=start_sec, duration=duration_sec, mono=False)
        if y.ndim > 1:
            y = y.T
        wav_fallback = os.path.splitext(output_path)[0] + ".wav"
        sf.write(wav_fallback, y, sr)
        return True
    except Exception:
        return False
#------------------------------------------------------------------------------
# =====================================================================
# 5. MAIN PIPELINE PARALLELE + CACHE + SELECTION FILTER
# =====================================================================
def sync_directory_to_cache(root_dir, max_workers=4, cache_path="musicologie_cache.db", progress_callback=None):
    raw_tracks = scan_mp3_directory(root_dir)
    cache = AudioFeatureCache(cache_path)
    if not raw_tracks:
        return [], {"cached": 0, "computed": 0}

    tracks_data = []
    to_compute = []

    for t in raw_tracks:
        cached_item = cache.get(t["file_hash"])
        if cached_item is not None:
            cached_item["id"] = t["id"]
            cached_item["path"] = t["path"]
            cached_item["file_hash"] = t["file_hash"]
            tracks_data.append(cached_item)
        else:
            to_compute.append(t)

    total = len(raw_tracks)
    done = len(tracks_data)
    if progress_callback:
        progress_callback(done, total, f"{done} morceaux charges depuis le cache SQLite...")

    if to_compute:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_extract_single_track, t): t for t in to_compute}
            for future in as_completed(futures):
                done += 1
                res = future.result()
                if res and "error" not in res:
                    cache.put(res)
                    tracks_data.append(res)
                if progress_callback:
                    progress_callback(done, total, f"Extraction audio ({done}/{total}) : {futures[future]['track']}")

    stats = {"cached": len(raw_tracks) - len(to_compute), "computed": len(to_compute)}
    return tracks_data, stats
#------------------------------------------------------------------------------
def run_parallel_pipeline(
    root_dir,
    max_workers=4,
    motif_sec=12.0,
    similarity_threshold=0.52,
    cache_path="musicologie_cache.db",
    selected_ids=None,
    use_cens_norm=True,
    use_deltas=True,
    delta_weight=1.2,
    strict_tempo=True,
    contrast_power=1.6,
    progress_callback=None
):
    tracks_data, stats = sync_directory_to_cache(
        root_dir=root_dir,
        max_workers=max_workers,
        cache_path=cache_path,
        progress_callback=progress_callback
    )

    if not tracks_data:
        return [], [], [], nx.DiGraph(), {"cached": 0, "computed": 0}

    if selected_ids is not None:
        selected_set = set(selected_ids)
        active_tracks = [t for t in tracks_data if t["id"] in selected_set]
    else:
        active_tracks = tracks_data

    total = len(active_tracks)
    if progress_callback:
        progress_callback(total, total, f"Searching similar themes on a total {total} of selected works ...")

    matches = find_theme_matches_with_timestamps(
        active_tracks,
        motif_sec=motif_sec,
        similarity_threshold=similarity_threshold,
        use_cens_norm=use_cens_norm,
        use_deltas=use_deltas,
        delta_weight=delta_weight,
        strict_tempo=strict_tempo,
        contrast_power=contrast_power
    )
    innovations = compute_innovation_scores(active_tracks)
    graph = build_knowledge_graph(active_tracks, matches, innovations)
    return active_tracks, matches, innovations, graph, stats


# =====================================================================
# 6. NETWORKX GRAPH & DIRECT CONNECTION TO NEO4J
# =====================================================================
def build_knowledge_graph(tracks_data, matches, innovations):
    G = nx.DiGraph()
    inno_map = {item["id"]: item["innovation_score"] for item in innovations}

    for t in tracks_data:
        comp_node = f"COMP::{t['composer']}"
        work_node = f"WORK::{t['composer']}::{t['work']}"
        track_node = f"TRACK::{t['id']}"

        G.add_node(comp_node, label=t["composer"], node_type="Compositeur")
        G.add_node(work_node, label=t["work"], node_type="Oeuvre", composer=t["composer"])
        G.add_node(
            track_node,
            label=t["track"],
            node_type="Morceau",
            composer=t["composer"],
            work=t["work"],
            path=t["path"],
            duration=round(t["duration"], 1),
            innovation_score=inno_map.get(t["id"], 0.0)
        )
        G.add_edge(comp_node, work_node, relation="A_COMPOSE")
        G.add_edge(work_node, track_node, relation="CONTIENT")

    for m in matches:
        G.add_edge(
            f"TRACK::{m['source_id']}",
            f"TRACK::{m['target_id']}",
            relation="THEME_SIMILAIRE",
            similarity=m["similarity"],
            transposition=m["transposition_semitones"],
            type=m["type"],
            source_start=m["source_start"],
            source_end=m["source_end"],
            target_start=m["target_start"],
            target_end=m["target_end"]
        )
    return G
#------------------------------------------------------------------------------
def generate_neo4j_cypher(G):
    lines = [
        "// Script Cypher genere automatiquement - Musicologie IA",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Compositeur) REQUIRE c.id IS UNIQUE;",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (o:Oeuvre) REQUIRE o.id IS UNIQUE;",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (m:Morceau) REQUIRE m.id IS UNIQUE;"
    ]
    for node_id, data in G.nodes(data=True):
        ntype = data.get("node_type", "Entite")
        label = str(data.get("label", node_id)).replace('"', '\"')
        safe_id = str(node_id).replace('"', '\"')
        if ntype == "Morceau":
            score = data.get("innovation_score", 0.0)
            dur = data.get("duration", 0.0)
            lines.append(f'MERGE (n:{ntype} {{id: "{safe_id}"}}) SET n.nom = "{label}", n.score_innovation = {score}, n.duree_sec = {dur};')
        else:
            lines.append(f'MERGE (n:{ntype} {{id: "{safe_id}"}}) SET n.nom = "{label}";')

    lines.append("")
    for u, v, data in G.edges(data=True):
        rel = data.get("relation", "LIE_A")
        u_safe = str(u).replace('"', '\"')
        v_safe = str(v).replace('"', '\"')
        if rel == "THEME_SIMILAIRE":
            sim = data.get("similarity", 0.0)
            trans = data.get("transposition", 0)
            mtype = data.get("type", "")
            s_start = data.get("source_start", 0.0)
            s_end = data.get("source_end", 0.0)
            t_start = data.get("target_start", 0.0)
            t_end = data.get("target_end", 0.0)
            lines.append(
                f'MATCH (a {{id: "{u_safe}"}}), (b {{id: "{v_safe}"}}) '
                f'MERGE (a)-[r:{rel} {{similarite: {sim}, transposition_demi_tons: {trans}, '
                f'categorie: "{mtype}", debut_source_sec: {s_start}, fin_source_sec: {s_end}, '
                f'debut_cible_sec: {t_start}, fin_cible_sec: {t_end}}}]->(b);'
            )
        else:
            lines.append(f'MATCH (a {{id: "{u_safe}"}}), (b {{id: "{v_safe}"}}) MERGE (a)-[:{rel}]->(b);')
    return "".join(lines)
#-----------------------------------------------------------------------
def push_graph_to_neo4j(G, uri, user, password, database="neo4j"):
    if not NEO4J_AVAILABLE:
        raise RuntimeError("The driver python of 'neo4j' is not installed. Execute : pip install neo4j")

    composers, works, tracks = [], [], []
    hierarchy_edges, theme_edges = [], []

    for node_id, data in G.nodes(data=True):
        ntype = data.get("node_type")
        if ntype == "Compositeur":
            composers.append({"id": node_id, "nom": data.get("label", "")})
        elif ntype == "Oeuvre":
            works.append({"id": node_id, "nom": data.get("label", "")})
        elif ntype == "Morceau":
            tracks.append({
                "id": node_id,
                "nom": data.get("label", ""),
                "score_innovation": float(data.get("innovation_score", 0.0)),
                "duree_sec": float(data.get("duration", 0.0))
            })

    for u, v, data in G.edges(data=True):
        rel = data.get("relation")
        if rel == "THEME_SIMILAIRE":
            theme_edges.append({
                "u": u,
                "v": v,
                "similarite": float(data.get("similarity", 0.0)),
                "transposition": int(data.get("transposition", 0)),
                "categorie": str(data.get("type", "")),
                "debut_source": float(data.get("source_start", 0.0)),
                "fin_source": float(data.get("source_end", 0.0)),
                "debut_cible": float(data.get("target_start", 0.0)),
                "fin_cible": float(data.get("target_end", 0.0))
            })
        else:
            hierarchy_edges.append({"u": u, "v": v, "rel": rel})

    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        driver.verify_connectivity()
        with driver.session(database=database) as session:
            session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (c:Compositeur) REQUIRE c.id IS UNIQUE")
            session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (o:Oeuvre) REQUIRE o.id IS UNIQUE")
            session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (m:Morceau) REQUIRE m.id IS UNIQUE")

            if composers:
                session.run("UNWIND $rows AS row MERGE (c:Compositeur {id: row.id}) SET c.nom = row.nom", rows=composers)
            if works:
                session.run("UNWIND $rows AS row MERGE (o:Oeuvre {id: row.id}) SET o.nom = row.nom", rows=works)
            if tracks:
                session.run(
                    "UNWIND $rows AS row MERGE (m:Morceau {id: row.id}) "
                    "SET m.nom = row.nom, m.score_innovation = row.score_innovation, m.duree_sec = row.duree_sec",
                    rows=tracks
                )

            for rel_type in ("A_COMPOSE", "CONTIENT"):
                subset = [e for e in hierarchy_edges if e["rel"] == rel_type]
                if subset:
                    session.run(
                        f"UNWIND $rows AS row MATCH (a {{id: row.u}}), (b {{id: row.v}}) MERGE (a)-[:{rel_type}]->(b)",
                        rows=subset
                    )

            if theme_edges:
                session.run(
                    "UNWIND $rows AS row "
                    "MATCH (a:Morceau {id: row.u}), (b:Morceau {id: row.v}) "
                    "MERGE (a)-[r:THEME_SIMILAIRE]->(b) "
                    "SET r.similarite = row.similarite, "
                    "    r.transposition_demi_tons = row.transposition, "
                    "    r.categorie = row.categorie, "
                    "    r.debut_source_sec = row.debut_source, "
                    "    r.fin_source_sec = row.fin_source, "
                    "    r.debut_cible_sec = row.debut_cible, "
                    "    r.fin_cible_sec = row.fin_cible",
                    rows=theme_edges
                )
    finally:
        driver.close()

    return {
        "compositeurs": len(composers),
        "oeuvres": len(works),
        "morceaux": len(tracks),
        "themes_similaires": len(theme_edges)
    }
#------------------------------------------------------------------------------
