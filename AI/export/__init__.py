"""HF -> GGUF export tooling for G (Llama) and D (ModernBERT).

Modules:
    gguf_export.py        shared core + CLI (convert / quantize / verify / merge)
    llama_to_gguf.py      G's converter
    modernbert_to_gguf.py D's converter
    export_gguf.py        front end: merge | convert | quantize | export | verify
    fetch_models.py       download G/D/fallback into SAMMONIC_MODEL_DIR
"""
