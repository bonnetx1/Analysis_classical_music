import os
import base64
import streamlit as st
import pandas as pd
# internal libs
from cache_v8 import MusicologyCacheV8
from moteur_rag_v9c import MusicTransformerEngine, MusicologyRAGAgent
from analyse_mp3_backend_v8 import (
    scan_mp3_directory, get_audio_snippet_bytes, export_matched_audio_clips,
    build_knowledge_graph, push_graph_to_neo4j, generate_neo4j_cypher, NEO4J_AVAILABLE
)
#-----------------------------------------------------------
st.set_page_config(page_title="AI analysis of classic music v9c ", layout="wide")
#-----------------------------------------------------------
def play_safari_audio(audio_bytes, mime="audio/mp3"):
    if not audio_bytes:
        st.warning("Audio sample not present")
        return
    b64 = base64.b64encode(audio_bytes).decode("ascii")
    st.markdown(f'<audio controls style="width:100%;height:40px;"><source src="data:{mime};base64,{b64}" type="{mime}"></audio>', unsafe_allow_html=True)
#-----------------------------------------------------------
@st.cache_resource
def load_engines(model_name, docs_dir):
    return MusicTransformerEngine(model_name=model_name), MusicologyRAGAgent(docs_dir=docs_dir)
#-----------------------------------------------------------
st.title("AI analysis of classic music v9c ")
#----------------------------------------------------
with st.sidebar:
    st.header("1. Folders & Cache V9c")
    root_dir = st.text_input("MP3 root folder ", value="./mp3_dir_v3")
    db_path = st.text_input("Base SQLite V9", value="musicology_cache_9.db")
    docs_dir = st.text_input("Notice folder (PDF/TXT)", value="./notices_musicologiques")
    export_dir = st.text_input("Export folder for MP3 samples ", value="./extraits_themes_v9")
    
    st.header("2. Parameters Transformers & RAG")
    mert_model = st.selectbox("Audio model", ["m-a-p/MERT-v1-95M", "m-a-p/MERT-v1-330M"])
    sim_threshold = st.slider("Detection cosine threshold: ", 0.20, 0.98, 0.55, 0.01)
    hybrid_weight = st.slider("Harmonic hybrid weights (Chroma)", 0.0, 1.0, 0.20, 0.05)
    ollama_model = st.text_input("Local Ollama model", value="mistral")
    run_btn = st.button("Run transformer analysis", type="primary", width='stretch')

    st.markdown("---")
    if st.button("Quit program",type="primary", width='stretch'):
        st.warning("Stop server Streamlit in progress... You can close this window")
        time.sleep(0.5)
        os._exit(0)
#----------------------------------------------------
cache = MusicologyCacheV8(db_path=db_path)
rows = cache.list_all_metadata(model_name=mert_model)
if not rows and os.path.isdir(root_dir):
    rows = scan_mp3_directory(root_dir)

selected_ids = []
if rows:
    df_c = pd.DataFrame(rows)
    no_composers=[]
    all_composers = sorted(df_c["composer"].unique().tolist())
    chosen_composers = st.multiselect(
        "Composers selection :",
        options=all_composers,
 # TB 261206       default=all_composers
        default=[]
    )
    df_filtered = df_c[df_c["composer"].isin(chosen_composers)].copy()
    df_filtered.insert(0, "Compare", True)
    ed = st.data_editor(
        df_filtered[["Compare", "composer", "work", "track", "id"]],
        hide_index=True,
        width="stretch",
        column_config={"id": None}
    )
    selected_ids = ed[ed["Compare"]]["id"].tolist()
    st.caption(f"**{len(selected_ids)}** selected pieces ")

if run_btn and len(selected_ids) >= 2:
    prog = st.progress(0)
    status = st.empty()
    engine, rag_agent = load_engines(mert_model, docs_dir)
    active = [r for r in rows if r["id"] in set(selected_ids)]
    matches = engine.sync_and_search(
        active, db_path=db_path, threshold=sim_threshold,
        hybrid_weight=hybrid_weight,
        progress_cb=lambda d, t, m: (prog.progress(int(d / t * 100)), status.text(m))
    )
    for m in matches:
        m["transposition_semitones"] = 0
    st.session_state["v8_matches"] = matches
    st.session_state["v8_tracks"] = active
    st.session_state["rag_agent"] = rag_agent
    status.success(f"Terminated analysis : {len(matches)} detected samples.")
#-------------------------------------------------------------------
def render_safari_audio_player(audio_bytes, mime_type="audio/mp3"):
    """
    Reader HTML5 Base64 nativ which avoids the streaming /media/ of Streamlit
    (correct the Safari bug and RuntimeError ASGI Starlette).
    """
    if not audio_bytes:
        st.warning("Audio sample not available ")
        return
    b64 = base64.b64encode(audio_bytes).decode("ascii")
    html = f"""
        <audio controls preload="metadata" style="width: 100%; height: 40px; border-radius: 6px;">
            <source src="data:{mime_type};base64,{b64}" type="{mime_type}">
            Your browser does not support the play of HTML5 audio.
        </audio>
    """
    st.markdown(html, unsafe_allow_html=True)
#-------------------------------------------------------------------
def render_safari_download_link(file_bytes, filename, label, mime_type="application/octet-stream"):
    """
    Link of downlod of native HTML5 Base64 which avoid the st.download_button
    and remove the RuntimeError ASGI Starlette under Safari/Uvicorn.
    """
    b64 = base64.b64encode(file_bytes).decode("ascii")
    html = f"""
        <a href="data:{mime_type};base64,{b64}" download="{filename}"
           style="display: inline-block; width: 100%; text-align: center; padding: 0.5rem 1rem;
                  background-color: #ff4b4b; color: white; text-decoration: none;
                  border-radius: 0.5rem; font-weight: 600; margin-top: 0.4rem;">
            {label}
        </a>
    """
    st.markdown(html, unsafe_allow_html=True)
#-------------------------------------------------------------------
if "v8_matches" in st.session_state:
    matches = st.session_state["v8_matches"]
    t1, t2 = st.tabs(["Similarities, Listen & RAG Ollama", "Export Neo4j"])
    with t1:
        if not matches:
            st.info("No correspondance below the threshold. Lower the cursor in the le curseur dans la barre laterale.")
        else:
            st.dataframe(pd.DataFrame(matches)[["type", "similarity", "source_composer", "source_work", "source_track", "source_start", "target_composer", "target_work", "target_track", "target_start"]], width='stretch')
            
            # --- EXPORTATION OF SAMPLES ---
            if st.button(f"Save all couples ({len(matches)} paires) in '{export_dir}'"):
                with st.spinner("Splitting and export of audio files ..."):
                    exported = export_matched_audio_clips(matches, output_dir=export_dir, padding_sec=2.0)
                    if exported:
                        csv_path = os.path.join(export_dir, "index_paires_detectees.csv")
                        pd.DataFrame(exported).to_csv(csv_path, index=False)
                        st.success(f"{len(exported)} pairs saved in `{export_dir}` (with the `index_paires_detectees.csv`).")
                    else:
                        st.error("No samples has been exported. Verify that ffmpeg is installed and that the source files exist.")

            st.divider()
            opts = [f"#{i+1} [{m['type']}] {m['source_composer']} ({m['source_track']}) <-> {m['target_composer']} ({m['target_track']}) | Sim: {m['similarity']}" for i, m in enumerate(matches)]
            idx = st.selectbox("Pair to listen and analyze :", range(len(opts)), format_func=lambda i: opts[i])
            ch = matches[idx]
#*******************************************************************************
            c1, c2 = st.columns(2)
            with c1:
                st.write(f"**A :** {ch['source_composer']} — {ch['source_work']} ({ch['source_start']}s-{ch['source_end']}s)")
                if os.path.exists(ch["source_path"]):
                    b1, m1 = get_audio_snippet_bytes(ch["source_path"], ch["source_start"], ch["source_end"])
                    play_safari_audio(b1, m1)
             #       render_safari_audio_player(b1, m1)
                else:
                    st.error(f"Not found source path : {ch['source_path']}")
            with c2:
                st.write(f"**B :** {ch['target_composer']} — {ch['target_work']} ({ch['target_start']}s-{ch['target_end']}s)")
                if os.path.exists(ch["target_path"]):
                    b2, m2 = get_audio_snippet_bytes(ch["target_path"], ch["target_start"], ch["target_end"])
                    play_safari_audio(b2, m2)
             #       render_safari_audio_player(b2, m2)
                else:
                    st.error(f"Not found files : {ch['target_path']}")

            if st.button("Explain correspondance with the chatBot (Ollama)", type="primary"):
                with st.spinner("Read the musicology documents and Ollama generation..."):
                    ans, docs = st.session_state["rag_agent"].explain(ch, ollama_model=ollama_model)
                    st.markdown(ans)
                if docs:
                    with st.expander("Musicological sources used"):
                        for d in docs:
                            st.caption(f"**{d['source']}** : {d['text']}")
    with t2:
        tracks_for_g = [{**t, "duration": t.get("duration", 0.0)} for t in st.session_state["v8_tracks"]]
        G = build_knowledge_graph(tracks_for_g, matches, [])
        uri = st.text_input("URI Neo4j", "bolt://localhost:7687")
        pwd = st.text_input("Password Neo4j", type="password")
        if st.button("Inject in Neo4j") and NEO4J_AVAILABLE:
            res = push_graph_to_neo4j(G, uri, "neo4j", pwd)
            st.success(f"Inject : {res}")
        st.text_area("Generate Cypher", generate_neo4j_cypher(G)[:2000], height=180)
