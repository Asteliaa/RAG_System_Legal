"""Agent worker: polls Postgres for gap-analysis jobs that are new or were resumed by an
analyst, and advances them through the LangGraph workflow (state lives in the DynamoDB
checkpointer, so any worker replica can resume any job)."""

from __future__ import annotations

import logging
import signal
import time

from compliance_assistant.agents.runner import run_gap_job
from compliance_assistant.container import Container, get_container
from compliance_assistant.db import repository as repo
from compliance_assistant.db.models import GapStatus

log = logging.getLogger("worker")


def process_one(c: Container) -> str | None:
    with c.sessions.begin() as s:
        job = repo.claim_next_job(s)
        if job is None:
            return None
        job_id = job.id
        resuming = job.status == GapStatus.RESUME_REQUESTED
        # Claim inside the same transaction (row is locked with SKIP LOCKED on Postgres).
        job.status = GapStatus.RUNNING
    status = run_gap_job(c, job_id, resuming=resuming)
    log.info("job %s -> %s", job_id, status.value)
    return job_id


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    c = get_container()
    stop = False

    def _stop(*_):  # type: ignore[no-untyped-def]
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    log.info("worker started")
    while not stop:
        try:
            if process_one(c) is None:
                time.sleep(c.settings.worker_poll_seconds)
        except Exception:  # noqa: BLE001
            log.exception("worker iteration failed")
            time.sleep(c.settings.worker_poll_seconds)


if __name__ == "__main__":
    main()
