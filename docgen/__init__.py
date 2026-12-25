"""docgen: authority-style document generator (papers, journals, news, gov notices)."""
import os as _os
from pathlib import Path as _P
_lib = _P(__file__).resolve().parent.parent / ".libs/root/usr/lib/x86_64-linux-gnu"
if _lib.exists() and str(_lib) not in _os.environ.get("LD_LIBRARY_PATH", ""):
    _os.environ["LD_LIBRARY_PATH"] = f"{_lib}:" + _os.environ.get("LD_LIBRARY_PATH", "")
