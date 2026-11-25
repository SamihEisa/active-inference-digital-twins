# Jupyter notebooks

These notebooks were converted from the eight Markdown tutorial chapters and preserve the chapter sequence. Chapters 1–7 contain executable Python examples. **Notebook 8 is a source-reading guide:** its original ActiveDT code excerpts are presented as Markdown rather than executable cells.

## Setup

From the repository root:

```bash
python -m pip install -e ".[dev]"
python -m pip install jupyterlab
jupyter lab
```

Open notebooks from the repository's root (or after installing the editable package). Execute the notebooks in order to build an intuition for the model; the individual examples are intended to be independently runnable after setup.

**Validation scope:** GitHub Actions runs the Python package tests and a command-line demo on Python 3.10 and 3.12. Notebook execution is **not yet included** in the automated pipeline. All notebook code cells have execution counts and outputs reset and therefore should not be presented as previously executed.

## Mathematics and provenance

The notebooks distinguish VFE, one-observation EFE, the **EFE-inspired** multi-modal score, and trajectory information gain. The toy model is not the original published ActiveDT code. See `tutorials/08_original_activedt.md` for source mapping and explicit reproduction limitations.
