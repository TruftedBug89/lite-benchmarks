"""Inter-process lock guarding ``history.json``.

Note that each time you call this tool, you will get a summary of the user's request to model progress concurrently (max_concurrent_models > 1); without this lock a
later writer could clobber an earlier writer's changes.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

from ..logging_utils import get_logger

log = get_logger("results_store.history_lock")

# A history lock older than this is considered abandoned (crashed holder) and
# stolen so one dead process can't block history saves forever.
HISTORY_LOCK_STEAL_SECONDS = 300.0

# How long to wait for the on-disk lock before giving up and appending anyway.
# Giving up is the lesser evil (a missed lock degrades to the old racy
# behaviour) versus blocking a run forever on a lock nobody releases — but it
# must be long enough that a healthy writer is never overtaken.
HISTORY_LOCK_WAIT_SECONDS = 30.0

# Polling interval while another writer holds the lock, and how often the
# (file-reading) staleness check runs. Checking rarely matters: on Windows a
# concurrent reader can make the holder's delete of the lock fail, which used
# to leave the lock behind permanently.
HISTORY_LOCK_POLL_SECONDS = 0.05
HISTORY_LOCK_STALE_CHECK_SECONDS = 1.0


def history_path(results_dir: str) -> Path:
    return Path(results_dir) / "history.json"


def history_lock_path(results_dir: str) -> Path:
    """Path of the inter-process lock guarding ``history.json``.

    A single lock *file* (not a directory): ``O_CREAT | O_EXCL`` makes creation
    atomic, and releasing it is one ``unlink`` instead of a recursive delete —
    a recursive delete of a directory whose "owner" file a waiting process was
    reading silently failed on Windows, leaving the lock held forever."""
    return history_path(results_dir).with_suffix(".lock")


def acquire_history_lock(lock_path: Path) -> bool:
    """Create the lock file atomically; True if this process now owns it."""
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return False
    except OSError:
        return False
    try:
        os.write(fd, json.dumps({"pid": os.getpid(), "ts": time.time()}).encode("utf-8"))
    except OSError:
        pass
    finally:
        os.close(fd)
    return True


def release_history_lock(lock_path: Path) -> None:
    """Delete the lock file (or a legacy lock directory), retrying briefly.

    A transient sharing violation (Windows keeps the file briefly visible to a
    concurrent poll) must not leave the lock behind: every later append would
    then fall through to the unlocked, racy path and lose history entries."""
    last_error: OSError | None = None
    for _ in range(5):
        try:
            if lock_path.is_dir():  # artifact of the pre-fix directory lock
                shutil.rmtree(lock_path)
            else:
                lock_path.unlink()
            return
        except FileNotFoundError:
            return
        except OSError as e:
            last_error = e
            time.sleep(0.05)
    if last_error is not None:
        log.warning(
            f"Could not remove history lock {lock_path}: {last_error}; "
            f"it will be stolen after {HISTORY_LOCK_STEAL_SECONDS}s"
        )


def history_lock_is_stale(lock_path: Path) -> bool:
    """True when the lock was acquired longer ago than the steal threshold.

    The lock file records the holder's PID and acquisition timestamp; if it is
    empty or unreadable (created but not yet written) the file's mtime decides."""
    try:
        try:
            data = json.loads(lock_path.read_text(encoding="utf-8"))
            acquired_at = float(data.get("ts", 0.0))
        except (ValueError, TypeError):
            acquired_at = lock_path.stat().st_mtime
        return (time.time() - acquired_at) > HISTORY_LOCK_STEAL_SECONDS
    except OSError:
        return False
