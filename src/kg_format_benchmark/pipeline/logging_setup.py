"""Log progress to the console and details to the run's `run.log`."""

import logging
from pathlib import Path

import transformers

LOGGER_NAME = "kg_format_benchmark"
CONSOLE_FORMAT = "%(asctime)s  %(message)s"
FILE_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def setup_logging(log_file: Path | None = None) -> logging.Logger:
    """Configure the package logger: INFO to the console and, if given, DEBUG to `log_file` (appended).

    Calling it again replaces the previous handlers. `transformers` is limited to errors, because
    it otherwise repeats generation warnings for every prompt.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.DEBUG)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter(CONSOLE_FORMAT, datefmt="%H:%M:%S"))
    logger.addHandler(console)

    if log_file is not None:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(FILE_FORMAT))
        logger.addHandler(file_handler)

    transformers.logging.set_verbosity_error()
    return logger
