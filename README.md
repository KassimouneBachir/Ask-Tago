# Ask TAGO — Assistant Juridique, Fiscal et Douanier du Niger

Application intelligente basée sur **LangGraph**, **RAG hybride (BM25 + Dense + Cross-Encoder)** et **vérification de fiabilité** pour le droit des affaires (OHADA), la fiscalité (CGI/LFI 2026) et les douanes (Niger/UEMOA/TEC SH2022).

## Arborescence du projet (`C:\Users\lenovo\Ask TAGO`)

```text
Ask TAGO/
├── configs/pipeline.yaml              # Configuration unifiée (Phases 1–4, v0.3.0)
├── data/
│   ├── raw/                           # Les 4 sous-dossiers de Dataset_RAG_Niger_Actif (29 documents)
│   ├── normalized/                    # Sortie Phase 1 : Markdown UTF-8 propres + manifest.json
│   ├── chunks/                        # Sortie Phase 2 : segments JSONL hiérarchiques + rapport
│   ├── index/                         # Sortie Phase 3 : bm25_index.pkl + qdrant_db/ + index_report.json
│   └── eval/                          # Benchmark Golden Niger (N=19 actifs + TEC isolé) et rapports d'ablation
├── src/ask_tago/
│   ├── config.py                      # Chargement typé (Pydantic) de pipeline.yaml
│   ├── ingestion/                     # Phase 1 : ETL 4 branches, OCR Tesseract fra, nettoyage NFC
│   ├── chunking/                      # Phase 2 : découpage hiérarchique par Article + TEC SH2022
│   ├── retrieval/                     # Phase 3 : BM25 + Qdrant local + RRF + bge-reranker-v2-m3
│   ├── graph/                         # Phase 4 : graphe LangGraph à 6 nœuds + client LLM unifié
│   └── evaluation/                    # Métriques IR (Hit@1, Recall@5, MRR@5, nDCG@5) + LaTeX IEEE
├── scripts/
│   ├── run_normalization.py           # CLI Phase 1 : normalisation et OCR
│   ├── run_chunking.py                # CLI Phase 2 : découpage hiérarchique & tabulaire
│   ├── build_index.py                 # CLI Phase 3 : construction des index BM25 + Qdrant
│   ├── query_retriever.py             # CLI Phase 3 : test de recherche hybride
│   ├── ask_tago.py                    # CLI Phase 4 : interrogation de l'agent à 6 nœuds
│   └── run_evaluation.py              # CLI Phase 4 : étude d'ablation Golden Niger
└── tests/
    ├── test_ingestion.py
    ├── test_chunking.py
    ├── test_retrieval.py
    └── test_graph_and_eval.py
```

## Installation sous Windows (VS Code PowerShell)

1. **Créer et activer l'environnement virtuel (utiliser `py -3.10` si LibreOffice est dans le `PATH`) :**
   ```powershell
   cd "C:\Users\lenovo\Ask TAGO"
   py -3.10 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -e ".[retrieval,agent]"
   ```
   *(Ou `pip install -r requirements.txt` pour installer directement les dépendances des Phases 1 à 4.)*

2. **Prérequis système (pour OCR, PDF chiffrés et `.doc` binaires) :**
   - **Poppler** (`pdftotext`, `pdftoppm`) : `winget install oschwartz10612.Poppler`
   - **Tesseract OCR** (pack langue `fra`) : `winget install UB-Mannheim.TesseractOCR`
   - **LibreOffice** (`soffice`, pour les 4 fichiers `.doc`) : `winget install TheDocumentFoundation.LibreOffice`
   - Copier `.env.example` vers `.env` et renseigner les chemins ou clés API (`GEMINI_API_KEY`, `OPENAI_API_KEY`) si nécessaire.

3. **Déposer le dataset validé :**
   Déposez les 4 sous-dossiers de `Dataset_RAG_Niger_Actif` dans `data\raw\` :
   - `data\raw\01_Droit_Affaires_et_Societes\`
   - `data\raw\02_Fiscalite_Active_2026\`
   - `data\raw\03_Douanes_et_Commerce_Regional\`
   - `data\raw\04_Investissements_et_Obligations_Complementaires\`

4. **Commandes du pipeline (Phases 1 à 4) :**
   ```powershell
   # Phase 1 : Normalisation et OCR
   python scripts/run_normalization.py

   # Phase 2 : Chunking hiérarchique et TEC SH2022
   python scripts/run_chunking.py

   # Phase 3 : Indexation hybride BM25 + Qdrant local
   python scripts/build_index.py
   python scripts/query_retriever.py -q "Quel est le capital social minimum d'une SARL au Niger ?"

   # Phase 4 : Agent LangGraph (6 nœuds) & étude d'ablation
   python scripts/ask_tago.py -q "Quel est le capital social minimum d'une SARL au Niger ?" --provider mock --no-rerank
   python scripts/ask_tago.py -q "Quel est le taux normal de la TVA au Niger ?" --provider ollama --model qwen2.5:1.5b
   python scripts/run_evaluation.py

   # Lancer les tests unitaires
   python -m unittest discover -s tests -v
   ```
