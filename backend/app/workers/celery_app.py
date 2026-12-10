"""Celery application factory configured with Redis broker and reliable execution defaults."""

from celery import Celery

from app.core.config import Settings, get_settings


def create_celery_app(settings: Settings | None = None) -> Celery:
    """Create and configure the Celery application for background workers."""
    resolved = settings or get_settings()
    app = Celery(
        "enterprise_ai_platform",
        broker=resolved.resolved_celery_broker_url,
        backend=resolved.resolved_celery_result_backend,
        include=["app.workers.tasks"],
    )
    app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        timezone="UTC",
        enable_utc=True,
        task_track_started=True,
        task_acks_late=True,
        task_reject_on_worker_lost=True,
        worker_prefetch_multiplier=1,
        broker_connection_retry_on_startup=True,
        task_soft_time_limit=300,
        task_time_limit=360,
        result_expires=86400,
    )
    return app


celery_app = create_celery_app()
