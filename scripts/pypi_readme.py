"""Point the README's relative links at GitHub, so they also work on PyPI.

The release workflow runs this before building: python scripts/pypi_readme.py v1.0.0
It changes README.md in place. Don't commit the result.
"""

import re
import sys
from pathlib import Path

REPO = "abhishekaryan23/mcplatch"
README = Path(__file__).resolve().parent.parent / "README.md"


def absolute_links(text: str, ref: str) -> str:
    relative = r"(?!https?:|#|mailto:)([^)\s]+)\)"
    text = re.sub(r"(!\[[^\]]*\]\()" + relative, rf"\1https://raw.githubusercontent.com/{REPO}/{ref}/\2)", text)
    return re.sub(r"(\]\()" + relative, rf"\1https://github.com/{REPO}/blob/{ref}/\2)", text)


if __name__ == "__main__":
    README.write_text(absolute_links(README.read_text(encoding="utf-8"), sys.argv[1]), encoding="utf-8")
