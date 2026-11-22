"""Evaluation harness.

    compliance-eval retrieval [--modes bm25 dense hybrid hybrid+rerank] [--min-hit5 0.6]
    compliance-eval generation [--ragas] [--limit 10]
    compliance-eval ragas eval/reports/generation-<stamp>.json   # score a saved run

Retrieval runs on the golden set (`data/golden/qa_golden_v1.jsonl`) against whatever index
the configured container points to. Results are written to `eval/reports/` and, when
`MLFLOW_TRACKING_URI` is set, logged to MLflow. `--min-*` thresholds turn the run into a CI
quality gate (non-zero exit code on regression).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

from compliance_assistant.container import Container, get_container
from compliance_assistant.eval.metrics import dedupe, first_hit_rank, hit_at_k, mrr

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[3]
GOLDEN = ROOT / "data" / "golden" / "qa_golden_v1.jsonl"
REPORTS = ROOT / "eval" / "reports"
EVAL_TENANT = "eval"


def load_golden(path: Path = GOLDEN) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def evaluate_retrieval(
    c: Container, golden: list[dict[str, Any]], mode: str, k: int = 10
) -> dict[str, Any]:
    base_mode, _, rr = mode.partition("+")
    rows = []
    for q in (g for g in golden if g["answerable"]):
        hits = c.retriever.search(
            q["question"],
            tenant_id=EVAL_TENANT,
            doc_type="provision",
            top_k=k * 2,
            mode=base_mode,
            rerank=rr == "rerank",
        )
        refs = dedupe([f"{h.doc.celex}:{h.doc.ref}" for h in hits])[:k]
        rows.append(
            {
                "id": q["id"],
                "rank_paragraph": first_hit_rank(refs, q["expected_refs"], "paragraph"),
                "rank_article": first_hit_rank(refs, q["expected_refs"], "article"),
                "top3": refs[:3],
            }
        )
    pr = [r["rank_paragraph"] for r in rows]
    ar = [r["rank_article"] for r in rows]
    metrics = {
        "hit@1": hit_at_k(pr, 1),
        "hit@3": hit_at_k(pr, 3),
        "hit@5": hit_at_k(pr, 5),
        "hit@10": hit_at_k(pr, 10),
        "mrr": mrr(pr),
        "article_hit@5": hit_at_k(ar, 5),
        "article_mrr": mrr(ar),
    }
    return {
        "mode": mode,
        "n": len(rows),
        "metrics": {k: round(v, 4) for k, v in metrics.items()},
        "rows": rows,
    }


def evaluate_generation(
    c: Container,
    golden: list[dict[str, Any]],
    *,
    use_ragas: bool = False,
    rows_log: Path | None = None,
    done: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Answer every golden question. With `rows_log`, each row is appended to a JSONL file
    as soon as it is done, so an interrupted run keeps what it already answered. `done`
    holds rows from such a run: their questions are skipped and the rows reused."""
    from compliance_assistant.agents.runner import ask

    rows = list(done or [])
    answered = {r["id"] for r in rows}
    for q in golden:
        if q["id"] in answered:
            continue
        t0 = time.perf_counter()
        res = ask(c, tenant_id=EVAL_TENANT, user="eval", question=q["question"], use_cache=False)
        latency = time.perf_counter() - t0
        cited = [f"{x['celex']}:{x['ref']}" for x in res.get("citations", [])]
        abstained = res["answer"].startswith("I cannot answer") or res["status"] != "verified"
        rows.append(
            {
                "id": q["id"],
                "answerable": q["answerable"],
                "status": res["status"],
                "abstained": abstained,
                "citation_hit": bool(set(cited) & set(q["expected_refs"]))
                if q["answerable"]
                else None,
                "latency_s": round(latency, 2),
                "answer": res["answer"],
                # label each context with its citation, as the answer refers to it by that name
                "contexts": [
                    f"{x['citation']}: {x.get('text', x['quote'])}"
                    for x in res.get("citations", [])
                ],
                "question": q["question"],
            }
        )
        if rows_log is not None:
            with rows_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    metrics: dict[str, float] = {
        "citation_accuracy": sum(bool(r["citation_hit"]) for r in answerable)
        / max(len(answerable), 1),
        "answer_rate": sum(not r["abstained"] for r in answerable) / max(len(answerable), 1),
        "abstention_accuracy": sum(r["abstained"] for r in unanswerable)
        / max(len(unanswerable), 1),
        "verified_rate": sum(r["status"] == "verified" for r in rows) / max(len(rows), 1),
        "p50_latency_s": sorted(r["latency_s"] for r in rows)[len(rows) // 2] if rows else 0.0,
    }
    report = {"n": len(rows), "metrics": {k: round(v, 4) for k, v in metrics.items()}, "rows": rows}
    if use_ragas:
        add_ragas(c, report)
    return report


def add_ragas(c: Container, report: dict[str, Any]) -> dict[str, Any]:
    """Add RAGAS faithfulness to a generation report. A judge failure is logged, not raised,
    so it never throws away a long generation run."""
    rows = [r for r in report["rows"] if r["answerable"] and not r["abstained"]]
    try:
        scores = _ragas_scores(c, rows)
        report["metrics"].update({k: round(v, 4) for k, v in scores.items()})
    except Exception:
        log.exception("RAGAS scoring failed; reporting the other metrics only")
    return report


def sample_golden(golden: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """A deterministic subset of about `n` questions: every out-of-scope question plus
    answerable ones spread evenly over the file (so both acts are represented)."""
    unanswerable = [g for g in golden if not g["answerable"]]
    answerable = [g for g in golden if g["answerable"]]
    k = max(n - len(unanswerable), 1)
    if k >= len(answerable):
        return answerable + unanswerable
    step = len(answerable) / k
    return [answerable[int(i * step)] for i in range(k)] + unanswerable


def _ragas_scores(c: Container, rows: list[dict[str, Any]]) -> dict[str, float]:
    """Faithfulness + answer relevancy with RAGAS, judged by the configured LLM endpoint."""
    try:
        from langchain_openai import ChatOpenAI  # pulled in by ragas
        from ragas import EvaluationDataset, evaluate
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import Faithfulness
        from ragas.run_config import RunConfig
    except ImportError as err:  # pragma: no cover - optional dependency
        raise RuntimeError(f"Install the eval extra (`uv sync --extra eval`): {err}") from err
    s = c.settings
    judge = LangchainLLMWrapper(
        ChatOpenAI(
            model=s.llm_model, base_url=s.llm_base_url, api_key=s.llm_api_key or "x", temperature=0
        )
    )
    dataset = EvaluationDataset.from_list(
        [
            {
                "user_input": r["question"],
                "response": r["answer"],
                "retrieved_contexts": r["contexts"],
            }
            for r in rows
            if r["contexts"]
        ]
    )
    # One judge call at a time with a long timeout: a local model serves requests serially,
    # and RAGAS' default (16 workers, 180 s) times every job out on a laptop GPU.
    run_config = RunConfig(timeout=900, max_workers=1, max_retries=2)
    result = evaluate(dataset, metrics=[Faithfulness(llm=judge)], run_config=run_config)
    df = result.to_pandas()
    return {"ragas_faithfulness": float(df["faithfulness"].mean())}


def _log_mlflow(
    c: Container, kind: str, report: dict[str, Any], path: Path, run_name: str | None = None
) -> None:
    uri = c.settings.mlflow_tracking_uri
    if not uri:
        return
    try:
        import mlflow
    except ImportError:
        log.warning("mlflow not installed; skipping tracking")
        return
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(f"compliance-assistant-{kind}")
    s = c.settings
    with mlflow.start_run(run_name=run_name or f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}"):
        mlflow.log_params(
            {
                "embedding": s.embedding_model if s.embedding_provider != "hashing" else "hashing",
                "reranker": s.reranker_model
                if s.reranker_provider in ("remote", "local")
                else s.reranker_provider,
                "llm": s.llm_model if s.llm_provider != "fake" else "fake",
                "top_k": s.retrieval_top_k,
                "candidates": s.retrieval_candidates,
                "rerank_candidates": s.rerank_candidates,
            }
        )
        for block in report["results"] if "results" in report else [report]:
            prefix = f"{block['mode']}." if "mode" in block else ""
            mlflow.log_metrics(
                {f"{prefix}{k}".replace("@", "_at_"): v for k, v in block["metrics"].items()}
            )
        mlflow.log_artifact(str(path))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="compliance-eval")
    sub = parser.add_subparsers(dest="kind", required=True)
    pr = sub.add_parser("retrieval")
    pr.add_argument("--modes", nargs="+", default=["bm25", "dense", "hybrid", "hybrid+rerank"])
    pr.add_argument("--min-hit5", type=float, default=None, help="gate on the last mode")
    pr.add_argument("--seed", action="store_true", help="ingest data first (in-memory runs)")
    pr.add_argument("--acts", nargs="*", help="with --seed: only these acts (e.g. DORA)")
    pr.add_argument("--golden-prefix", default=None, help="only golden ids with this prefix")
    pg = sub.add_parser("generation")
    pg.add_argument("--ragas", action="store_true")
    pg.add_argument("--limit", type=int, default=None)
    pg.add_argument("--min-citation-accuracy", type=float, default=None)
    pg.add_argument("--seed", action="store_true")
    pg.add_argument("--acts", nargs="*")
    pg.add_argument("--golden-prefix", default=None)
    pg.add_argument("--run-name", default=None, help="MLflow run name, e.g. an experiment")
    pg.add_argument(
        "--resume", type=Path, default=None, help="continue an interrupted run's .rows.jsonl"
    )
    pj = sub.add_parser("ragas", help="add RAGAS faithfulness to a saved generation report")
    pj.add_argument("report", type=Path)
    args = parser.parse_args(argv)

    c = get_container()
    if args.kind == "ragas":
        report = json.loads(args.report.read_text(encoding="utf-8"))
        add_ragas(c, report)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("  ".join(f"{k}={v:.3f}" for k, v in report["metrics"].items()))
        _log_mlflow(c, "generation", report, args.report)
        return 0
    if args.seed:
        from compliance_assistant.ingestion.pipeline import seed

        if c.settings.database_url.startswith("sqlite"):
            c.create_schema()
        seed(c, acts=args.acts)
    golden = load_golden()
    if args.golden_prefix:
        golden = [g for g in golden if g["id"].startswith(args.golden_prefix)]
    REPORTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")

    if args.kind == "retrieval":
        results = [evaluate_retrieval(c, golden, m) for m in args.modes]
        report: dict[str, Any] = {"kind": "retrieval", "results": results}
        for r in results:
            print(f"{r['mode']:>14}  " + "  ".join(f"{k}={v:.3f}" for k, v in r["metrics"].items()))
        gate_value = results[-1]["metrics"]["hit@5"]
        threshold = args.min_hit5
    else:
        subset = sample_golden(golden, args.limit) if args.limit else golden
        if args.ragas:  # fail before a long run, not after it
            try:
                import ragas  # noqa: F401
            except ImportError as err:
                raise SystemExit(f"--ragas needs `uv sync --extra eval`: {err}") from err
        done = None
        if args.resume:
            rows_log = args.resume
            stamp = rows_log.name.removeprefix("generation-").removesuffix(".rows.jsonl")
            lines = rows_log.read_text(encoding="utf-8").splitlines()
            done = [json.loads(line) for line in lines if line.strip()]
            print(f"resuming: {len(done)} answers already saved", flush=True)
        else:
            rows_log = REPORTS / f"generation-{stamp}.rows.jsonl"
        report = {
            "kind": "generation",
            **evaluate_generation(c, subset, rows_log=rows_log, done=done),
        }
        # Save the answers before the (slow) judge runs, so stopping it loses nothing.
        partial = REPORTS / f"generation-{stamp}.json"
        partial.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        rows_log.unlink(missing_ok=True)
        if args.ragas:
            print(f"answers saved to {partial}; scoring with RAGAS", flush=True)
            add_ragas(c, report)
        print("  ".join(f"{k}={v:.3f}" for k, v in report["metrics"].items()))
        gate_value = report["metrics"]["citation_accuracy"]
        threshold = args.min_citation_accuracy

    path = REPORTS / f"{args.kind}-{stamp}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _log_mlflow(c, args.kind, report, path, getattr(args, "run_name", None))
    if threshold is not None and gate_value < threshold:
        print(f"QUALITY GATE FAILED: {gate_value:.3f} < {threshold:.3f}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
