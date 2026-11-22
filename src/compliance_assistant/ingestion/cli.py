"""Command-line entry point for ingestion and maintenance.

compliance-ingest seed [--acts DORA MiCA]
compliance-ingest act --file path.xhtml --celex 32022R2554 --name DORA --url ...
compliance-ingest policy --file policy.md --tenant acme-bank
compliance-ingest obligations --celex 32022R2554 --articles 5 6 19
compliance-ingest reindex        # blue/green rebuild of the OpenSearch index
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from compliance_assistant.container import get_container
from compliance_assistant.ingestion import pipeline


def reindex() -> dict:
    """Rebuild the whole search index from Postgres into a new physical index, then switch
    the alias atomically (zero-downtime reindex)."""
    from compliance_assistant.db.models import Act, Policy
    from compliance_assistant.ingestion.handlers import _provision_docs
    from compliance_assistant.retrieval.index import OpenSearchIndex, SearchDoc

    c = get_container()
    index = c.index
    if not isinstance(index, OpenSearchIndex):
        raise SystemExit("reindex only applies to the OpenSearch backend")
    new_index = index.create_next_version()
    total = 0
    with c.sessions() as s:
        for act in s.query(Act).all():
            provs = [p for p in act.provisions if p.is_current]
            docs = _provision_docs(c, act, provs, [p.embedding for p in provs])
            for i in range(0, len(docs), 200):
                index.upsert(docs[i : i + 200], index=new_index)
            total += len(docs)
        for pol in s.query(Policy).all():
            vecs = c.embedder.embed_documents([f"{x.heading}\n{x.text}" for x in pol.sections])
            docs = [
                SearchDoc(
                    id=f"policy:{x.id}",
                    doc_type="policy",
                    tenant_id=pol.tenant_id,
                    text=x.text,
                    heading=x.heading,
                    policy_id=pol.id,
                    policy_title=pol.title,
                    embedding=v,
                )
                for x, v in zip(pol.sections, vecs, strict=True)
            ]
            index.upsert(docs, index=new_index)
            total += len(docs)
    index.swap_alias(new_index)
    return {"index": new_index, "documents": total}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(prog="compliance-ingest")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_seed = sub.add_parser("seed", help="ingest data/acts/manifest.json + data/policies")
    p_seed.add_argument("--acts", nargs="*", help="short names or CELEX ids to include")

    p_act = sub.add_parser("act", help="ingest (a new version of) an act")
    p_act.add_argument("--file", required=True, type=Path)
    p_act.add_argument("--celex", required=True)
    p_act.add_argument("--name", required=True)
    p_act.add_argument("--url", default="")

    p_pol = sub.add_parser("policy", help="ingest a tenant policy")
    p_pol.add_argument("--file", required=True, type=Path)
    p_pol.add_argument("--tenant", required=True)

    p_ob = sub.add_parser("obligations", help="extract obligations with the LLM")
    p_ob.add_argument("--celex", required=True)
    p_ob.add_argument("--articles", nargs="+", required=True)
    p_ob.add_argument("--force", action="store_true")

    sub.add_parser("reindex", help="blue/green rebuild of the search index")

    args = parser.parse_args()
    c = get_container()
    if args.cmd == "seed":
        result = pipeline.seed(c, acts=args.acts)
    elif args.cmd == "act":
        result = pipeline.ingest_act(c, args.file, args.celex, args.name, args.url)
    elif args.cmd == "policy":
        result = pipeline.ingest_policy(c, args.file, args.tenant)
    elif args.cmd == "obligations":
        obs = c.tools.extract_obligations(args.celex, args.articles, force=args.force)
        result = {"obligations": len(obs), "sample": obs[:3]}
    else:
        result = reindex()
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
