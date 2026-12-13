"""Ask the DocQA agent one question and print the cited answer. No backend or UI needed.

Needs OPENROUTER_API_KEY in the repo-root .env (a few cents per question at most).

    python -m examples.ask --kb hr-policies "Can I work remotely from another country?"
    python -m examples.ask --kb product-docs --mode deep "How does a question flow through the system?"
"""

import argparse
from pathlib import Path

from dotenv import load_dotenv

from ai.agent.run import stream_answer
from etl.logging_config import configure_logging


def main() -> None:
    """CLI entry point."""
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    configure_logging(plain=True)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("--kb", default="hr-policies", help="KB slug under data/kbs/ (default hr-policies)")
    parser.add_argument("--mode", choices=["instant", "deep"], default="instant")
    args = parser.parse_args()

    messages = [{"role": "user", "content": args.question}]
    for text in stream_answer(args.kb, messages, mode=args.mode):
        print(text, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
