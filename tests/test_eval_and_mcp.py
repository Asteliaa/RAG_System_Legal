import asyncio

from compliance_assistant.eval.metrics import dedupe, first_hit_rank, hit_at_k, mrr
from compliance_assistant.eval.run import evaluate_retrieval, load_golden, sample_golden
from compliance_assistant.security import issue_token


def test_metrics():
    ranks = [1, 3, None, 2]
    assert hit_at_k(ranks, 1) == 0.25
    assert hit_at_k(ranks, 3) == 0.75
    assert abs(mrr(ranks) - (1 + 1 / 3 + 0.5) / 4) < 1e-9
    assert first_hit_rank(["A:art_1.2", "A:art_2.1"], ["A:art_2.3"], "paragraph") is None
    assert first_hit_rank(["A:art_1.2", "A:art_2.1"], ["A:art_2.3"], "article") == 2
    assert dedupe(["a", "b", "a"]) == ["a", "b"]


def test_golden_set_shape():
    golden = load_golden()
    assert len(golden) >= 30
    assert all(g["expected_refs"] or not g["answerable"] for g in golden)


def test_sample_golden_keeps_out_of_scope_and_both_acts():
    golden = load_golden()
    subset = sample_golden(golden, 20)
    ids = [g["id"] for g in subset]
    assert len(subset) == 20 and len(set(ids)) == 20
    assert {g["id"] for g in golden if not g["answerable"]} <= set(ids)
    assert any(i.startswith("dora") for i in ids) and any(i.startswith("mica") for i in ids)


def test_retrieval_eval_runs_on_seeded_index(seeded):
    dora = [g for g in load_golden() if g["id"].startswith("dora")]
    report = evaluate_retrieval(seeded, dora, "hybrid+rerank")
    assert report["n"] == len(dora)
    assert report["metrics"]["hit@5"] >= 0.7  # CI quality floor with lexical models


def test_mcp_tools_are_registered_and_tenant_scoped(seeded, monkeypatch):
    from compliance_assistant.mcp_server import server

    names = {t.name for t in asyncio.run(server.mcp.list_tools())}
    assert names == {
        "search_regulations",
        "get_provision",
        "list_obligations",
        "search_client_policies",
    }
    monkeypatch.setenv(
        "MCP_ACCESS_TOKEN",
        issue_token(seeded.settings, user="bot", tenant_id="nordic-pay", role="viewer"),
    )
    hits = server.search_client_policies("incident reporting")
    assert hits and {h["policy"] for h in hits} == {"Information Security Policy"}
    assert server.get_provision("32022R2554", "art_19.4")["citation"] == "DORA Art. 19(4)"


def test_generation_rows_are_logged_as_they_finish(seeded, tmp_path):
    from compliance_assistant.eval.run import evaluate_generation

    golden = sample_golden(load_golden(), 3)
    log_file = tmp_path / "rows.jsonl"
    report = evaluate_generation(seeded, golden, rows_log=log_file)
    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == report["n"] == len(golden)
