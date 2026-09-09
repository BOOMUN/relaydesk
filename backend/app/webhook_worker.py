"""Recover persisted webhook work, preserving per-customer processing order."""
from __future__ import annotations

import json
import logging
import os
import time

from sqlalchemy import func, select

from .api.webhooks import process_pending_events
from .config import PROJECT_ROOT, settings
from .database import SessionLocal, create_tables
from .models import ChannelWebhookEvent, utcnow

logger = logging.getLogger(__name__)


def _queue_health() -> dict[str, int]:
    with SessionLocal() as db:
        rows = db.execute(
            select(ChannelWebhookEvent.status, func.count(ChannelWebhookEvent.id))
            .where(
                ChannelWebhookEvent.status.in_(
                    ["received", "processing", "failed", "held", "dead_letter"]
                )
            )
            .group_by(ChannelWebhookEvent.status)
        ).all()
    return {str(status): int(count) for status, count in rows}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s webhook-worker %(message)s")
    create_tables()
    logger.info("Durable webhook worker ready")
    runtime = PROJECT_ROOT / "data" / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            count = process_pending_events()
            temporary = runtime / f".webhook-worker-{os.getpid()}.json"
            temporary.write_text(json.dumps({"pid": os.getpid(), "deployment_id": settings.deployment_id,
                                             "checked_at": utcnow().isoformat(), "processed": count,
                                             "queue": _queue_health()}), encoding="utf-8")
            temporary.replace(runtime / "webhook-worker-health.json")
            if count:
                logger.info("Processed %s durable events", count)
        except Exception as exc:
            logger.error("Worker iteration failed error_type=%s", type(exc).__name__)
        time.sleep(settings.webhook_worker_interval_seconds)


if __name__ == "__main__":
    main()
