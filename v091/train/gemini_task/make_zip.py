"""Pack the request for Gemini Task: the prompt, the checker, and the hashes of existing eval text.

    python make_zip.py <out.zip>
"""

import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
with zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_DEFLATED) as z:
    for name in ("PROMPT.md", "check.py", "used_hashes.txt"):
        z.write(HERE / name, name)
print("packed", sys.argv[1])
