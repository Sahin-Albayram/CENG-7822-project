"""CSV logging. One file per stream (train.csv, eval.csv); every row is flushed at once, so a
killed run keeps everything it logged up to that point.

Written by AI agent (see docs/PROVENANCE.md).
"""

import csv
from pathlib import Path


class CSVLogger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = None
        self._writer = None
        self._fields = None

    def log(self, row):
        """Append one row (a dict). The first row fixes the columns; later rows may not add new ones."""
        row = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
        if self._writer is None:
            self._fields = list(row.keys())
            new_file = not self.path.exists() or self.path.stat().st_size == 0
            self._file = open(self.path, "a", newline="", encoding="utf-8")
            self._writer = csv.DictWriter(self._file, fieldnames=self._fields)
            if new_file:
                self._writer.writeheader()
        extra = set(row) - set(self._fields)
        if extra:
            raise KeyError(f"{self.path.name}: new columns after the header was written: {sorted(extra)}")
        self._writer.writerow(row)
        self._file.flush()

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None
            self._writer = None
