"""Local optimization deployment checks; never sends customer messages."""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "consultation-v3-20260908"
sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["inspect", "backup", "prepare", "probe", "reindex", "activate"])
    parser.add_argument("--database", default="sqlite:///./data/agentdesk.db")
    args = parser.parse_args()
    os.environ["AGENTDESK_DATABASE_URL"] = args.database
    from backend.app.config import settings

    if args.action == "backup":
        if not args.database.startswith("sqlite:///"):
            raise SystemExit("This local snapshot command requires SQLite.")
        source = Path(args.database.removeprefix("sqlite:///"))
        if not source.is_absolute():
            source = ROOT / source
        target = ROOT / "data" / "backups" / "optimization-20260908" / ("agentdesk-" + datetime.now().strftime("%H%M%S") + ".db")
        target.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(f"file:{source.as_posix()}?mode=ro", uri=True) as original:
            with sqlite3.connect(target) as snapshot:
                original.backup(snapshot)
                assert snapshot.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        print(json.dumps({"snapshot": str(target), "integrity": "ok"}))
        return

    if args.action == "probe":
        queue_ready = None
        if settings.knowledge_queue_mode == "redis":
            from backend.app.services.knowledge_tasks import get_redis
            queue_ready = bool(get_redis().ping())
        subprocess.run([sys.executable, str(ROOT / "scripts" / "model_capability_probe.py")], check=True)
        print(json.dumps({"knowledge_queue": queue_ready, "capability_checks": "passed"}))
        return

    from sqlalchemy import text
    from backend.app.database import engine, create_tables
    if args.action == "reindex":
        from sqlalchemy import select
        from backend.app.database import SessionLocal
        from backend.app.models import KnowledgeDocument
        from backend.app.services.knowledge_ingestion import rebuild_documents_chunks
        from backend.app.services.embeddings import embedding_fingerprint
        with SessionLocal() as db:
            documents = list(db.scalars(select(KnowledgeDocument).where(KnowledgeDocument.is_active.is_(True))))
            count = rebuild_documents_chunks(db, documents)
            db.commit()
        print(json.dumps({"indexed_documents": len(documents), "indexed_chunks": count, "fingerprint": embedding_fingerprint()}))
        return
    if args.action == "activate":
        from sqlalchemy import select
        from backend.app.database import SessionLocal
        from backend.app.models import User, AgentProfileVersion, AuditLog
        from backend.app.services.agent_profiles import (
            ensure_agent_profile, active_version, draft_version, _new_version,
            _VERSION_FIELDS, DEFAULT_AGENT_CONFIGURATION, render_agent_instructions,
        )
        from backend.app.models import utcnow
        with SessionLocal() as db:
            user = db.scalar(select(User).where(User.tenant_id == 1, User.role == "admin", User.is_active.is_(True)))
            if user is None:
                raise SystemExit("An active tenant administrator is required.")
            profile = ensure_agent_profile(db, user.tenant_id, user.id)
            current = active_version(db, profile)
            if current is not None and current.generation_summary == RELEASE:
                print(json.dumps({"active_version": current.version_number, "changed": False}))
                return
            prior_draft = draft_version(db, profile)
            source = current or prior_draft
            config = {key: getattr(source, key) for key in _VERSION_FIELDS} if source else dict(DEFAULT_AGENT_CONFIGURATION)
            config["tone"] = "像熟悉商品的客服顾问一样自然交流。先回应客人的用途或给出可确定的建议，再问一个影响选择的关键问题。推荐咨询记住目的地、人数、用途、日期与预算；一次说齐就直接推荐，不按固定顺序盘问。已知条件不重复问，短答结合上一问题理解。推荐说明理由，报价给主方案和省钱备选，使用准确金额和来源链接。默认2至4句话。"
            config["prohibitions"] = list(dict.fromkeys(list(config.get("prohibitions") or []) + [
                "不把商家资料缺失或系统故障伪装成客户资料不足；不索取无关订单或个人信息。",
                "缺少可靠证据时不编造价格、库存、政策或链接；过期价格必须明确标为参考。",
                "不重复追问已确认信息；客户改变主题时先处理新问题；连续两轮无进展停止重复询问。",
                "问哪个好时先帮助选择，不直接堆砌商品目录；只有客人明确要求完整目录才分页展示。",
                "不要仅凭5G名称保证更快、稳定、不限速或覆盖；区分推荐判断和已核实的商品事实。",
                "租期按明确日期计算；包含首尾日的估算规则须说明，未核实结算规则时不把估算说成最终应付金额。",
                "只要价格、链接或拒绝继续回答时尊重客人选择，不强行完成问题清单。",
            ]))
            config["generation_summary"] = RELEASE
            if not config.get("web_search_allowed_domains"):
                config["web_search_enabled"] = False
            config["instructions"] = render_agent_instructions(config)
            new = _new_version(db, profile, user.id, config, status="published")
            new.published_by_user_id = user.id
            new.published_at = utcnow()
            if current:
                current.status = "superseded"
            # Preserve the previous draft and its contents as a historical
            # version; do not leave an older draft looking newer than release.
            if prior_draft and source is prior_draft:
                prior_draft.status = "superseded"
            profile.active_version_id = new.id
            db.add(AuditLog(tenant_id=user.tenant_id, user_id=user.id,
                           action="agent_profile.optimization_deployed", entity_type="agent_profile_version",
                           entity_id=str(new.id), details={"release": RELEASE, "source_version_id": source.id if source else None}))
            db.commit()
            print(json.dumps({"active_version": new.version_number, "version_id": new.id, "changed": True}))
        return
    if args.action == "prepare":
        create_tables()
        with engine.begin() as connection:
            result = connection.execute(text(
                "UPDATE channel_webhook_events SET status = 'held', "
                "error_code = 'legacy_pending_review', failure_reason = 'Historical event held for manual review during deployment', "
                "lease_until = NULL, lock_token = NULL "
                "WHERE status IN ('received', 'processing', 'failed') AND received_at < :cutoff"
            ), {"cutoff": datetime.now(timezone.utc) - timedelta(hours=24)})
            print(json.dumps({"legacy_events_held": result.rowcount}))
    with engine.connect() as connection:
        counts = {}
        for table in ("messages", "conversations", "products", "product_price_offers", "knowledge_documents", "knowledge_chunks", "knowledge_learning_topics", "channel_webhook_events"):
            try:
                counts[table] = connection.scalar(text(f"SELECT COUNT(*) FROM {table}"))
            except Exception:
                counts[table] = None
        profiles = [dict(row._mapping) for row in connection.execute(text(
            "SELECT id,tenant_id,active_version_id FROM agent_profiles"
        ))]
        source_status = [dict(row._mapping) for row in connection.execute(text(
            "SELECT id,root_url,status,imported_pages FROM knowledge_sources"
        ))]
        faq_pages = [dict(row._mapping) for row in connection.execute(text(
            "SELECT id,title,source FROM knowledge_documents WHERE category != 'agent_learning' "
            "AND (LOWER(source) LIKE '%faq%' OR LOWER(title) LIKE '%faq%') LIMIT 15"
        ))]
    print(json.dumps({"database": engine.dialect.name, "model": settings.openai_model,
                      "embedding_provider": settings.embedding_provider, "counts": counts,
                      "profiles": profiles, "knowledge_sources": source_status, "faq_pages": faq_pages}, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Provider/database exceptions can echo credentials or SQL parameters.
        # Keep command output redacted; stage details live in structured health.
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}))
        raise SystemExit(1) from None
