"""Logging de producción: logs/predict.log (rotativo) + logs/runs.jsonl (una línea por ejecución)."""
import contextlib
import io
import json
import logging
import logging.handlers
from datetime import datetime
from pathlib import Path

from inference.artifacts import PROJECT_ROOT

LOGS_DIR = PROJECT_ROOT / "logs"
logger = logging.getLogger("mml.inference")


def setup_logging(logs_dir: Path = LOGS_DIR, verbose: bool = False) -> logging.Logger:
    logs_dir.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")

    fh = logging.handlers.RotatingFileHandler(logs_dir / "predict.log", maxBytes=5_000_000,
                                              backupCount=5, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler()  # stderr: stdout queda libre para el resumen JSON
    sh.setLevel(logging.DEBUG if verbose else logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


class _LoggerStream(io.TextIOBase):
    """Redirige los print() del código legacy al log (nivel DEBUG)."""

    def __init__(self, level=logging.DEBUG):
        self._buf = ""
        self._level = level

    def write(self, s):
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.strip():
                logger.log(self._level, "  | %s", line.rstrip())
        return len(s)

    def flush(self):
        if self._buf.strip():
            logger.log(self._level, "  | %s", self._buf.rstrip())
        self._buf = ""


@contextlib.contextmanager
def captured_prints():
    """Silencia stdout/stderr del código legacy mandándolo a logs/predict.log."""
    stream = _LoggerStream()
    with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        try:
            yield
        finally:
            stream.flush()


def record_run(entry: dict, logs_dir: Path = LOGS_DIR) -> None:
    logs_dir.mkdir(parents=True, exist_ok=True)
    entry = {"timestamp": datetime.now().astimezone().isoformat(timespec="seconds"), **entry}
    with open(logs_dir / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
