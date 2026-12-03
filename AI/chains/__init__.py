"""LangChain wiring for the Sammonic script pipeline.

    memory         G's memory layer: write -> buffer -> read
    generator      G, over llama.cpp's OpenAI-compatible chat endpoint
    discriminator  D, over llama.cpp's /v1/rerank endpoint
    pipeline       the loop: memory read -> generate -> lint -> score -> revise

The heavy imports (langchain, torch, transformers) live inside the
modules that need them, so importing this package does not pull in the
training stack. The sidecar and the linter stay stdlib-only.
"""

from AI.console import safe_console

# The console is cp1252 on Windows and this pipeline prints model output,
# which routinely contains characters it cannot encode. Escaping them
# beats dying with a UnicodeEncodeError halfway through a run.
safe_console()

__all__ = ["memory", "generator", "discriminator", "pipeline"]
