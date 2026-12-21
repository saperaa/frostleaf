"""Check every notebook: valid nbformat JSON, and no hard-coded local paths in code cells.

Usage: python .github/scripts/check_notebooks.py notebooks
Prints a Markdown table and exits with code 1 if a notebook fails.
"""
import re
import sys
from pathlib import Path

import nbformat

# Paths that only exist on one person's machine. Colab paths (/content/...) are allowed,
# because the notebooks are meant to run there.
LOCAL_PATH = re.compile(r"(/Users/|/home/(?!runner)|[A-Za-z]:\\\\|~/Desktop|~/Documents)")


def check(path):
    """Return a list of problems found in one notebook."""
    problems = []
    try:
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
    except Exception as exc:  # any read or schema error is a failure
        return [f"invalid notebook: {exc.__class__.__name__}"]
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == "code" and LOCAL_PATH.search(cell.source):
            problems.append(f"cell {i}: hard-coded local path")
    return problems


def main(folder):
    """Check all notebooks in folder and print the result table."""
    paths = sorted(Path(folder).glob("*.ipynb"))
    failed = 0
    print(f"## Notebooks: {len(paths)} checked\n")
    print("| Notebook | Result |")
    print("|---|---|")
    for path in paths:
        problems = check(path)
        failed += bool(problems)
        print(f"| `{path.name}` | {'✅ ok' if not problems else '❌ ' + '; '.join(problems)} |")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
