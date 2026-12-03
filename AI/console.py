# -*- coding: utf-8 -*-
"""
Console encoding safety.

Windows consoles default to cp1252, and this project's data contains
characters that cp1252 cannot encode -- U+0120 (the byte-level BPE space
marker) in every GGUF tokenizer dump, typographic quotes in scripts,
emoji in raw corpora. Printing one raises UnicodeEncodeError, which
kills the whole command and hides whatever it was about to report.

`backslashreplace` keeps the console's encoding and escapes the
characters it cannot represent (`\u0120`), so a dump is still readable
and a run does not die on a stray glyph.
"""

import sys


def safe_console():
    """Make stdout/stderr tolerant of unencodable characters.

    Safe to call more than once, and safe to call when the streams have
    been replaced by something that does not support `reconfigure`.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except Exception:
            pass
