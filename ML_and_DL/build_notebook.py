"""Convert the percent-format sources (# %% / # %% [markdown]) into LA2_STL_ARIMA_vs_SARIMA.ipynb (outputs cleared)."""
import re, sys
from pathlib import Path
import nbformat as nbf

src = "\n".join(Path(p).read_text(encoding="utf-8") for p in sys.argv[2:])
cells = []
for block in re.split(r"(?m)^# %%", src)[1:]:
    first, _, body = block.partition("\n")
    body = body.strip("\n")
    if first.strip() == "[markdown]":
        text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") if l.startswith("#") else l for l in body.split("\n"))
        cells.append(nbf.v4.new_markdown_cell(text))
    else:
        cells.append(nbf.v4.new_code_cell(body))
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
nbf.write(nb, sys.argv[1])
Path(sys.argv[1]).with_suffix(".py").write_text(src, encoding="utf-8") if False else None
print("wrote", sys.argv[1], "cells:", len(cells))
