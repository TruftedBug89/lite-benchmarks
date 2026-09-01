"""JSON sanitization and atomic file writing primitives.

Shared by ``store.py`` (latest.json) and ``history.py`` (history.json).

Invariants (do not "simplify" these away):

* **Every JSON file this package writes is strictly RFC 8259-valid.** Python's
  ``json`` emits bare ``NaN`` / ``Infinity`` / ``-Infinity`` literals, which are
  not JSON and make ``JSON.parse`` throw in the browser, taking down the whole
  leaderboard. Every payload is passed through :func:`sanitize_json` *and*
  written with ``allow_nan=False``, so a non-finite value can never reach disk
  — it is converted to ``null``, or the write fails loudly.
* **Writes are atomic.** Content goes to a temp file in the destination
  directory, is flushed + fsynced, then ``os.replace``d over the target. A crash
  mid-write leaves the previous file intact.

"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any


def sanitize_json(obj: Any) -> Any:
    """Recursively replace NaN/±Inf with None so the output is valid RFC 8259.

    ``json`` emits bare ``NaN`` / ``Infinity`` literals, which strict parsers
    (including the browser's ``JSON.parse``) reject with a SyntaxError — a
    single non-finite telemetry value would otherwise make ``latest.json``
    unreadable for the whole leaderboard.

    Tuples are walked too: ``json`` renders them as arrays, so a NaN nested in
    a tuple would still escape as a bare literal. Dict *keys* are cleaned for
    the same reason — ``json`` stringifies a float key with ``repr()``, so
    ``{nan: 1}`` would otherwise be written as ``{"NaN": 1}``, and with
    ``allow_nan=False`` it would raise instead of being fixed.
    """
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, dict):
        return {sanitize_json(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return obj


def atomic_write_json(
    target_path: Path,
    payload: Any,
    *,
    indent: int = 2,
    replace_retries: int = 5,
    replace_retry_delay: float = 0.2,
) -> None:
    """Atomically write ``payload`` as JSON to ``target_path``.

    Temp file in the target dir + ``os.replace`` (same volume, so no cross-drive
    rename failure on Windows). Cleans up the temp file on any error, and
    retries the replace a few times in case Windows has the target briefly
    locked (editor/antivirus/indexer) rather than aborting the run.

    Raises whatever exception escaped the retries; the temp file is always
    cleaned up in ``finally``.
    """
    payload = sanitize_json(payload)
    dir_path = target_path.parent
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=dir_path, delete=False, encoding="utf-8") as tf:
            temp_name = tf.name
            # allow_nan=False is the backstop for sanitize_json: if a non-finite
            # value ever evades it, fail the write loudly instead of emitting a
            # file the browser cannot JSON.parse.
            json.dump(payload, tf, indent=indent, ensure_ascii=False, default=str, allow_nan=False)
            # Flush to disk before the atomic replace so a crash between
            # write and rename can never leave a truncated results file.
            tf.flush()
            os.fsync(tf.fileno())

        last_err: Exception | None = None
        for _ in range(replace_retries):
            try:
                os.replace(temp_name, target_path)
                temp_name = None  # moved successfully; nothing left to clean up
                break
            except PermissionError as e:
                last_err = e
                time.sleep(replace_retry_delay)
            except OSError as e:
                # Windows can raise generic OSError (WinError 32) for locked files
                if getattr(e, "winerror", None) == 32:
                    last_err = e
                    time.sleep(replace_retry_delay)
                else:
                    raise
        else:
            if last_err is not None:
                raise last_err
    finally:
        if temp_name is not None:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
