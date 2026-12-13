"""Hybrid search over a knowledge base: no LLM, no API key, no backend.

python -m examples.search --kb hr-policies "How many PTO days do I get?"
"""

import argparse

from ai.agent.citations import source_label
from ai.retrieval import search
from etl.logging_config import configure_logging


def main() -> None:
    """CLI entry point."""
    configure_logging(plain=True)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query")
    parser.add_argument("--kb", default="hr-policies", help="KB slug under data/kbs/ (default hr-policies)")
    parser.add_argument("--k", type=int, default=5, help="Passages to return (default 5)")
    args = parser.parse_args()

    for rank, doc in enumerate(search(args.kb, args.query, k=args.k), start=1):
        section = doc.metadata.get("section", "")
        print(f"\n#{rank}  {source_label(doc)}{'  > ' + section if section else ''}")
        print(doc.page_content[:400])


if __name__ == "__main__":
    main()
