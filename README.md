# Musicologie IA v9c — Analyse Comparative par Transformers Audio (MERT) & RAG

**Musicologie IA v9** est une application d'analyse musicologique assistée par intelligence artificielle permettant de détecter des parentés thématiques, stylistiques, harmoniques et orchestrales entre des œuvres musicales.

Ce projet a été conçu et développé en collaboration conjointe entre l'auteur du dépôt et **Google AI (Gemini)**.

---

## Architecture Technique

1. **Encodage Audio Profond (`m-a-p/MERT-v1-95M` / `330M`)** : Découpage des œuvres en fenêtres glissantes de 12 secondes (pas de 6 secondes) et extraction de représentations latentes via des Transformers acoustiques pré-entraînés.
2. **Blanchiment SVD Global (Whitening)** : Centrage et blanchiment par décomposition en valeurs singulières (SVD, projection sur 64 composantes principales) calculés sur l'ensemble du corpus SQLite afin de réduire l'anisotropie des embeddings et d'éliminer les faux positifs.
3. **Score Hybride Harmonique (MERT + Chroma)** : Combinaison pondérée entre la similarité cosinus des vecteurs MERT blanchis et la similarité harmonique globale (profils Chroma moyens), ajustable dynamiquement via un curseur.
4. **Indexation Rapide (`FAISS`) & Fusion Temporelle** : Recherche des plus proches voisins et fusion des segments contigus ou chevauchants en thèmes continus.
5. **Agent Musicologue RAG (`SentenceTransformers` + `Ollama`)** : Interrogation de notices musicologiques locales (PDF/TXT) pour générer une analyse contextuelle (harmonie, orchestration, phrasé, citations) via un LLM local (`mistral`).
6. **Graphe de Connaissances (`NetworkX` / `Neo4j`)** : Exportation des relations entre compositeurs, œuvres et thèmes similaires sous forme de script Cypher ou injection directe dans Neo4j.

---

## Structure du Projet

* `app_v9c_eng.py` : Interface utilisateur interactive sous Streamlit (filtrage par compositeur, réglage du seuil et du poids hybride, écoute des extraits, exportation groupée, RAG et Neo4j).
* `moteur_rag_v9c.py` : Moteur d'inférence MERT, blanchiment SVD global, recherche FAISS et agent RAG Ollama.
* `cache_v8.py` : Gestionnaire de base de données SQLite incrémentale stockant les profils harmoniques et les embeddings MERT.
* `analyse_mp3_backend_v8.py` : Utilitaires d'extraction audio, découpage d'extraits MP3 (`ffmpeg`) et génération de graphes Neo4j.
* `export_db.py` : Script utilitaire permettant d'exporter une version anonymisée de la base SQLite pour le partage public.

---

## Installation et Lancement

### Prérequis
* Python 3.12
* `ffmpeg` installé sur le système (pour le découpage et l'écoute des extraits)
* [Ollama](https://ollama.com/) installé en local avec le modèle `mistral` (`ollama pull mistral`)

### Dépendances Python
```bash
pip install streamlit pandas numpy scipy librosa soundfile torch transformers faiss-cpu sentence-transformers pypdf networkx requests neo4j
```

### Démarrage with main.py
```bash
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
streamlit run app_v9.py
```

---

## Aspects Légaux, Droits d'Interprétation et Attribution

* **Absence de fichiers MP3 dans ce dépôt** : Bien que les compositions musicales analysées (Bach, Mozart, Beethoven, Chopin, Wagner, Monteverdi, Palestrina, Vivaldi) appartiennent au domaine public, **les enregistrements audio sont protégés par des droits voisins (droits des artistes-interprètes et des producteurs de phonogrammes)**. Par respect pour ces droits d'interprétation, aucun fichier MP3 n'est fourni avec ce code.
* **Reproductibilité via Embeddings** : Seuls le code source et les vecteurs mathématiques abstraits (embeddings pré-calculés et anonymisés via `export_kaggle_db.py`) peuvent être partagés publiquement. Pour analyser vos propres fichiers audio, placez vos MP3 dans une arborescence `./mp3_dir_v3/<Compositeur>/<Oeuvre>/<Morceau>.mp3`.
* **Attribution** : Code développé en collaboration entre l'auteur du projet et **Google gemini AI**.
