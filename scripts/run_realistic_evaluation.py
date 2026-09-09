"""Run the 40-case end-to-end Agent quality suite locally."""

from __future__ import annotations

import json
import argparse
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-model", action="store_true")
    parser.add_argument("--suite", type=Path)
    parser.add_argument("--tenant-id", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fail-on-quality", action="store_true")
    parser.add_argument("--database", help="Explicit database URL for the evaluation source")
    parser.add_argument("--snapshot", action="store_true", help="Evaluate a SQLite backup; leave source data unchanged")
    parser.add_argument("--summary", action="store_true", help="Print compact results while saving the complete report")
    parser.add_argument("--reindex", action="store_true", help="Rebuild embeddings in the evaluation snapshot")
    parser.add_argument("--case-id", action="append", help="Run only the named case; may be repeated")
    args = parser.parse_args()
    if args.database:
        os.environ["AGENTDESK_DATABASE_URL"] = args.database
    if args.snapshot:
        database = os.environ.get("AGENTDESK_DATABASE_URL", "")
        if not database.startswith("sqlite:///"):
            parser.error("--snapshot requires an explicit SQLite database")
        root = Path(__file__).resolve().parents[1]
        source = Path(database.removeprefix("sqlite:///"))
        if not source.is_absolute():
            source = root / source
        target = root / "data" / "quality" / ("evaluation-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".db")
        target.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(f"file:{source.as_posix()}?mode=ro", uri=True) as original:
            with sqlite3.connect(target) as snapshot:
                original.backup(snapshot)
        os.environ["AGENTDESK_DATABASE_URL"] = "sqlite:///" + str(target)
    from backend.app.database import SessionLocal, create_tables
    from backend.app.services.quality_evaluation import run_realistic_evaluation
    create_tables()
    with SessionLocal() as db:
        if args.reindex:
            if not args.snapshot:
                parser.error("--reindex is allowed only with --snapshot")
            from sqlalchemy import select
            from backend.app.models import KnowledgeDocument
            from backend.app.services.knowledge_ingestion import rebuild_documents_chunks
            documents = list(db.scalars(select(KnowledgeDocument).where(KnowledgeDocument.is_active.is_(True))))
            rebuild_documents_chunks(db, documents)
            db.commit()
        report = run_realistic_evaluation(db, args.tenant_id, live_model=args.live_model, suite_path=args.suite,
                                          case_ids=set(args.case_id) if args.case_id else None)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(json.dumps({"metrics": report["metrics"], "cases": [
        {key: row[key] for key in ("id", "predicted_route", "route_correct", "handoff_correct", "content_quality", "error")}
        for row in report["cases"]]}, ensure_ascii=False) if args.summary else rendered)
    if args.fail_on_quality and (
        report["metrics"]["answer_graded_case_count"] != report["case_count"]
        or report["metrics"]["answer_content_pass_pct"] != 100.0
        or any(row["error"] or not row["route_correct"] or not row["language_correct"] or not row["handoff_correct"] for row in report["cases"])
    ):
        raise SystemExit(1)
