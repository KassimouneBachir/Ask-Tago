"""Configuration typée (Pydantic) du pipeline Ask TAGO."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

import yaml
from pydantic import BaseModel, Field


def load_dotenv_if_present(dotenv_path: Path | str = ".env") -> int:
    """Charge les paires CLE=VALEUR d'un fichier .env sans écraser l'environnement actif."""
    path = Path(dotenv_path)
    if not path.exists():
        return 0
    loaded = 0
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ and value:
            os.environ[key] = value
            loaded += 1
    return loaded


class PathsConfig(BaseModel):
    raw_dir: Path = Path("data/raw")
    normalized_dir: Path = Path("data/normalized")
    chunks_dir: Path = Path("data/chunks")
    index_dir: Path = Path("data/index")
    eval_dir: Path = Path("data/eval")
    tec_db_path: Path = Path("data/index/tec_sh2022.sqlite")


class DomainConfig(BaseModel):
    code: str
    default_jurisdiction: str
    description: str = ""


class ExtractionConfig(BaseModel):
    ocr_dpi: int = 300
    ocr_lang: str = "fra"
    min_chars_per_page_native: int = 80
    tabular_filename_patterns: List[str] = Field(default_factory=lambda: ["TEC"])
    ocr_filename_markers: List[str] = Field(default_factory=lambda: ["[OCR]"])
    cmap_corruption_threshold: float = 0.25


class CleaningConfig(BaseModel):
    unicode_form: str = "NFC"
    fix_hyphenation: bool = True
    strip_page_numbers: bool = True
    normalize_whitespace: bool = True
    repair_ocr_mixed_case: bool = True


class RetrievalConfig(BaseModel):
    embedding_model: str = "intfloat/multilingual-e5-base"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    qdrant_collection: str = "ask_tago_legal_v1"
    bm25_top_k: int = 40
    dense_top_k: int = 40
    rrf_k: int = 60
    rrf_top_k: int = 20
    final_top_k: int = 8
    batch_size: int = 32


class AgentConfig(BaseModel):
    llm_provider: str = "ollama"
    llm_model: str = "qwen2.5:7b"
    ollama_base_url: str = "http://localhost:11434"
    temperature: float = 0.1
    max_retries: int = 1
    min_rerank_score: float = 0.15
    top_k_context: int = 6


class PipelineConfig(BaseModel):
    project_name: str = "Ask TAGO"
    version: str = "0.3.0"
    paths: PathsConfig = Field(default_factory=PathsConfig)
    domains: Dict[str, DomainConfig] = Field(default_factory=dict)
    extraction: ExtractionConfig = Field(default_factory=ExtractionConfig)
    cleaning: CleaningConfig = Field(default_factory=CleaningConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)


def load_config(config_path: Path | str = "configs/pipeline.yaml") -> PipelineConfig:
    """Charge et valide le fichier YAML de configuration."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Fichier de configuration introuvable : {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return PipelineConfig.model_validate(raw)
