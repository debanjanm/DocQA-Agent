"""Logging setup for the ETL scripts. Call once per entrypoint before doing anything else."""

import logging

from etl.config import get_etl_settings

_NOISY_LOGGERS = ("httpx", "httpcore", "urllib3")


def configure_logging(*, plain: bool = False) -> None:
    """Configure root logging once; `plain=True` drops timestamps for CLI scripts."""
    level = get_etl_settings().log_level.upper()
    fmt = "%(message)s" if plain else "%(asctime)s %(levelname)-8s %(name)s: %(message)s"
    logging.basicConfig(level=level, format=fmt, datefmt="%Y-%m-%d %H:%M:%S")
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
