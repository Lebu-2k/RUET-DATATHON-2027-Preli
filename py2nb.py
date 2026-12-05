"""Convert a '# %%'-cell Python script into a Jupyter notebook: python3 py2nb.py file.py"""
import json, re, sys
for path in sys.argv[1:]:
    src = open(path, encoding="utf-8").read()
    cells = []
    for part in re.split(r"^# %%", src, flags=re.M)[1:]:
        head, _, body = part.partition("\n")
        if head.strip().startswith("[markdown]"):
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.strip().splitlines())
            cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})
        else:
            code = (f"# {head.strip()}\n" if head.strip() else "") + body.strip("\n") + "\n"
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                          "source": code.splitlines(True)})
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = path[:-3] + ".ipynb"
    json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(out, len(cells), "cells")
