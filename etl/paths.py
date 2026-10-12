"""Where data lives. The one place that knows the repo layout."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"  # extract writes here, per source
KB_DATA_DIR = DATA_DIR / "kbs"  # transform writes clean Markdown here, one folder per KB
INDEX_DIR = DATA_DIR / "faiss_indexes"  # load writes the search indexes here, one folder per KB
