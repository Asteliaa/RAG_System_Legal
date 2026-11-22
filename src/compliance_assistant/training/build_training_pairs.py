"""Build (query, positive, hard negative) triples for fine-tuning the embedding model on
regulatory text.

Sources of queries:
* golden-set questions (held out from evaluation with --exclude-golden in real runs)
* obligations from the registry, phrased as "Who must <action>?"

Hard negatives are high-ranking BM25 hits from the same act that are not the positive
provision, which is what teaches the model the fine distinctions between neighbouring
paragraphs. Output is JSONL in the format sentence-transformers' MultipleNegativesRankingLoss
expects. The actual GPU training run (SageMaker training job / pipeline) is out of scope for
the local MVP; see docs/architecture.md, "Fine-tuning".

    python -m compliance_assistant.training.build_training_pairs --out data/training/pairs.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from compliance_assistant.container import get_container
from compliance_assistant.eval.run import load_golden


def build(out: Path, include_golden: bool = False, negatives: int = 2) -> int:
    c = get_container()
    queries: list[tuple[str, str]] = []  # (query, "celex:ref")
    if include_golden:
        for g in load_golden():
            queries += [(g["question"], ref) for ref in g["expected_refs"][:1]]
    for act in c.tools.list_acts():
        for ob in c.tools.list_obligations(act["celex"]):
            queries.append((f"Who must {ob['action'][:200]}?", f"{ob['celex']}:{ob['ref']}"))

    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for query, target in queries:
            celex, ref = target.split(":", 1)
            positive = c.tools.get_provision(celex, ref)
            if not positive:
                continue
            hits = c.retriever.search(
                query,
                tenant_id="training",
                doc_type="provision",
                celex=celex,
                top_k=10,
                mode="bm25",
                rerank=False,
            )
            hard = [h.doc.text for h in hits if h.doc.ref != ref][:negatives]
            for neg in hard:
                f.write(
                    json.dumps({"anchor": query, "positive": positive["text"], "negative": neg})
                    + "\n"
                )
                n += 1
    return n


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("data/training/pairs.jsonl"))
    p.add_argument("--include-golden", action="store_true")
    args = p.parse_args()
    print(f"wrote {build(args.out, args.include_golden)} triples to {args.out}")


if __name__ == "__main__":
    main()
