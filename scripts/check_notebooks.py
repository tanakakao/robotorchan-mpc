"""Execute the examples from the repository root without rewriting their outputs."""

from pathlib import Path

import nbformat
from nbclient import NotebookClient

for path in sorted(Path("examples").glob("phase*.ipynb"), key=lambda p: int(p.stem[5:])):
    print(path, flush=True)
    NotebookClient(nbformat.read(path, as_version=4), kernel_name="python3", timeout=300).execute()
