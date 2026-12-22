"""Fast, offline unit tests for FreightIQ guardrails, SQL parsing, and retrieval helpers."""

import contextlib
import json
import sys
from unittest.mock import MagicMock, patch

import pytest
from groq import RateLimitError
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import agent.nodes as agent_nodes
import config
from agent.models import create_model_instance, resolve_api_key
from agent.nodes import (
    _DualFailoverExhaustedError,
    _invoke_with_retry,
    _prepare_context_messages,
    _session_cache,
    agent_node,
    get_active_models,
    get_windowed_messages,
    reset_active_models,
)
from agent.tools import (
    _find_top_level_where,
    _has_top_level_set_operator,
    _split_sql_and_conditions,
    _strip_sql_comments,
    _strip_trailing_sql_clauses,
    carrier_sql_query,
    check_fmcsa_authority,
    freight_class_calculator,
)
from rag.retriever import reciprocal_rank_fusion, sanitize_fts5_query
from rag.utils import load_feedback, save_feedback
from utils.security import _redact_secrets, is_configured_key


class TestSQLParsingAndGuardrails:
    def test_find_top_level_where_ignores_quotes_and_parens(self):
        sql = "SELECT * FROM carriers WHERE notes = 'WHERE x = 1' AND (hq_state = 'TX')"
        start, end = _find_top_level_where(sql)
        assert sql[start:end].upper() == "WHERE"
        assert start == sql.index("WHERE notes")

    def test_find_top_level_where_missing(self):
        assert _find_top_level_where("SELECT * FROM carriers LIMIT 5") == (-1, -1)

    def test_strip_trailing_sql_clauses_preserves_quoted_keywords(self):
        where_clause = "notes = 'ORDER BY priority' AND hq_state = 'OH' ORDER BY years_operating DESC LIMIT 10"
        conds, trailing = _strip_trailing_sql_clauses(where_clause)
        assert conds == "notes = 'ORDER BY priority' AND hq_state = 'OH'"
        assert trailing == "ORDER BY years_operating DESC LIMIT 10"

    def test_split_sql_and_conditions_handles_between_and_parens(self):
        where_conds = (
            "hq_state = 'OH' AND years_operating BETWEEN 5 AND 15 "
            "AND (equipment_types LIKE '%reefer%' AND safety_rating = 'satisfactory')"
        )
        parts = _split_sql_and_conditions(where_conds)
        assert parts == [
            "hq_state = 'OH'",
            "years_operating BETWEEN 5 AND 15",
            "(equipment_types LIKE '%reefer%' AND safety_rating = 'satisfactory')",
        ]

    @patch("agent.tools.query_carriers_sql")
    def test_carrier_sql_query_rejects_mutations(self, mock_sql):
        for bad_sql in [
            "DELETE FROM carriers",
            "DROP TABLE carriers",
            "UPDATE carriers SET hq_state = 'TX'",
            "/* comment */ INSERT INTO carriers VALUES (1)",
        ]:
            res = carrier_sql_query.invoke({"query": bad_sql})
            assert "Only SELECT queries are permitted" in res
        mock_sql.assert_not_called()

    @patch("agent.tools.query_carriers_sql", return_value="row1")
    def test_carrier_sql_query_strips_comments_and_wraps_limit_25(self, mock_sql):
        res = carrier_sql_query.invoke({
            "query": "-- leading comment\nSELECT carrier_name FROM carriers WHERE hq_state = 'TX';"
        })
        assert res == "row1"
        called_sql = mock_sql.call_args[0][0]
        assert called_sql == (
            "SELECT * FROM (SELECT carrier_name FROM carriers WHERE hq_state = 'TX') "
            "AS _bounded_carriers LIMIT 25"
        )

    @patch("agent.tools.query_carriers_sql")
    def test_zero_row_relaxation_preserves_safety_and_hazmat_filters(self, mock_sql):
        # First strict query returns no rows; relaxed query returns a match
        mock_sql.side_effect = [
            "No matching records found in the SQL database.",
            "Carrier A | satisfactory",
        ]
        query = (
            "SELECT * FROM carriers WHERE safety_rating = 'satisfactory' "
            "AND cargo_specializations LIKE '%hazardous materials%' "
            "AND hq_state = 'ZZ'"
        )
        res = carrier_sql_query.invoke({"query": query})
        assert "Relaxed partial search" in res
        assert "hq_state = 'ZZ'" in res
        relaxed_sql = mock_sql.call_args_list[1][0][0]
        assert "safety_rating = 'satisfactory'" in relaxed_sql
        assert "hazardous materials" in relaxed_sql
        assert "hq_state = 'ZZ'" not in relaxed_sql


class TestFreightClassCalculator:
    def test_standard_density_tier(self):
        # 12x12x12 = 1 ft^3, 20 lbs => 20 lb/ft^3 => Class 70 (15 <= density < 22.5)
        res = freight_class_calculator.invoke({
            "weight_lbs": 20.0,
            "length_in": 12.0,
            "width_in": 12.0,
            "height_in": 12.0,
            "cargo_description": "machined steel brackets",
        })
        assert "Standard NMFC Freight Class: 70" in res

    def test_exception_rule_overrides_density(self):
        res = freight_class_calculator.invoke({
            "weight_lbs": 50.0,
            "length_in": 12.0,
            "width_in": 12.0,
            "height_in": 12.0,
            "cargo_description": "fiberglass insulation rolls",
        })
        assert "fixed NMFC Class 150 overrides density calculation" in res

    def test_negation_prevents_false_exception_match(self):
        res = freight_class_calculator.invoke({
            "weight_lbs": 20.0,
            "length_in": 12.0,
            "width_in": 12.0,
            "height_in": 12.0,
            "cargo_description": "steel panels with no insulation",
        })
        assert "Standard NMFC Freight Class: 70" in res
        assert "EXCEPTION" not in res

    def test_invalid_inputs_rejected(self):
        for bad_val in (0.0, -5.0, float("nan"), float("inf")):
            res = freight_class_calculator.invoke({
                "weight_lbs": bad_val,
                "length_in": 12.0,
                "width_in": 12.0,
                "height_in": 12.0,
            })
            assert res.startswith("Error:")

    def test_rejects_bool_and_overflow_dimensions(self):
        for field in ("weight_lbs", "length_in", "width_in", "height_in"):
            kwargs = {"weight_lbs": 20.0, "length_in": 12.0, "width_in": 12.0, "height_in": 12.0}
            kwargs[field] = True
            res = freight_class_calculator.func(**kwargs)
            assert res.startswith("Error:")

        overflow_res = freight_class_calculator.invoke({
            "weight_lbs": 10.0,
            "length_in": 1e105,
            "width_in": 1e105,
            "height_in": 1e105,
        })
        assert overflow_res.startswith("Error:")
        assert "inf" not in overflow_res.lower()
        assert "500" not in overflow_res

        density_overflow = freight_class_calculator.invoke({
            "weight_lbs": 1e308,
            "length_in": 1e-100,
            "width_in": 1.0,
            "height_in": 1.0,
        })
        assert density_overflow.startswith("Error:")


class TestContextWindowAndLoopGuardrails:
    def test_windowed_messages_aligns_to_human_turn(self):
        msgs = [
            HumanMessage(content="turn 1"),
            AIMessage(content="", tool_calls=[{"id": "1", "name": "t1", "args": {}}]),
            ToolMessage(content="out1", tool_call_id="1", name="t1"),
            AIMessage(content="ans 1"),
            HumanMessage(content="turn 2"),
            AIMessage(content="", tool_calls=[{"id": "2", "name": "t2", "args": {}}]),
            ToolMessage(content="out2", tool_call_id="2", name="t2"),
            AIMessage(content="ans 2"),
            HumanMessage(content="turn 3"),
            AIMessage(content="ans 3"),
        ]
        windowed = get_windowed_messages(msgs, max_messages=4)
        assert isinstance(windowed[0], HumanMessage)
        assert len(windowed) <= 4
        assert windowed[0].content == "turn 3"

    def test_prepare_context_truncates_oversized_tool_output(self, monkeypatch):
        monkeypatch.setattr(config, "TOOL_TRUNCATION_LIMIT", 20)
        msgs = [
            HumanMessage(content="hi"),
            ToolMessage(content="x" * 100, tool_call_id="1", name="t1"),
        ]
        cleaned = _prepare_context_messages(msgs)
        assert "Output truncated to stay within model token quota" in cleaned[1].content
        assert cleaned[1].content.startswith("x" * 20)

    @patch("agent.nodes._invoke_with_retry")
    def test_exact_repeat_tool_call_triggers_unbound_guardrail(self, mock_invoke):
        mock_invoke.return_value = AIMessage(content="Synthesized answer")
        dup_call = [{"id": "c1", "name": "carrier_sql_query", "args": {"query": "SELECT 1"}}]
        state = {
            "messages": [
                HumanMessage(content="find carriers"),
                AIMessage(content="", tool_calls=dup_call),
                ToolMessage(content="res1", tool_call_id="c1", name="carrier_sql_query"),
                AIMessage(content="", tool_calls=dup_call),
                ToolMessage(content="res1", tool_call_id="c1", name="carrier_sql_query"),
            ]
        }
        out = agent_node(state)
        assert out["messages"][0].content == "Synthesized answer"
        # First positional arg is is_tool_bound=False for loop guardrail
        assert mock_invoke.call_args[0][0] is False

    @patch("agent.nodes._invoke_with_retry")
    def test_alternating_ping_pong_triggers_guardrail(self, mock_invoke):
        mock_invoke.return_value = AIMessage(content="Stopped ping-pong")
        state = {
            "messages": [
                HumanMessage(content="find carriers"),
                AIMessage(content="", tool_calls=[{"id": "1", "name": "tool_a", "args": {}}]),
                ToolMessage(content="a1", tool_call_id="1", name="tool_a"),
                AIMessage(content="", tool_calls=[{"id": "2", "name": "tool_b", "args": {}}]),
                ToolMessage(content="b1", tool_call_id="2", name="tool_b"),
                AIMessage(content="", tool_calls=[{"id": "3", "name": "tool_a", "args": {}}]),
                ToolMessage(content="a2", tool_call_id="3", name="tool_a"),
            ]
        }
        agent_node(state)
        assert mock_invoke.call_args[0][0] is False

    @patch("agent.nodes._invoke_with_retry")
    def test_loop_detection_is_scoped_to_current_turn(self, mock_invoke):
        mock_invoke.return_value = AIMessage(content="Normal response")
        call = [{"id": "1", "name": "carrier_sql_query", "args": {"query": "SELECT 1"}}]
        state = {
            "messages": [
                HumanMessage(content="turn 1"),
                AIMessage(content="", tool_calls=call),
                ToolMessage(content="r1", tool_call_id="1", name="carrier_sql_query"),
                AIMessage(content="answer 1"),
                HumanMessage(content="turn 2"),
                AIMessage(content="", tool_calls=call),
                ToolMessage(content="r2", tool_call_id="1", name="carrier_sql_query"),
            ]
        }
        agent_node(state)
        # Only 1 tool call in turn 2 -> normal tool-bound invocation (is_tool_bound=True)
        assert mock_invoke.call_args[0][0] is True


class TestRetrievalHelpers:
    def test_sanitize_fts5_query_strips_stopwords_and_keeps_hazard_digits(self):
        expr = sanitize_fts5_query("Find carriers for hazmat Class 3 and 8!")
        assert expr == '"hazmat" OR "Class" OR "3" OR "8"'
        assert sanitize_fts5_query("...") is None

    def test_reciprocal_rank_fusion_boosts_overlap_and_deduplicates(self):
        bm25 = [
            {"dot_number": "100", "carrier_name": "A"},
            {"dot_number": "200", "carrier_name": "B"},
        ]
        dense = [
            {"dot_number": "200", "carrier_name": "B"},
            {"dot_number": "300", "carrier_name": "C"},
        ]
        fused = reciprocal_rank_fusion(bm25, dense, k=60, top_n=3)
        dots = [item["dot_number"] for item in fused]
        assert dots[0] == "200"
        assert set(dots) == {"100", "200", "300"}


class TestSQLCommentsAndOrGuard:
    def test_strip_sql_comments_preserves_quoted_literals(self):
        sql = (
            "-- leading comment\n"
            "SELECT * FROM carriers /* inline */ "
            "WHERE notes = 'keep -- dashes and /* stars */' -- trailing"
        )
        cleaned = _strip_sql_comments(sql)
        assert "'keep -- dashes and /* stars */'" in cleaned
        assert "leading comment" not in cleaned
        assert "inline" not in cleaned
        assert "trailing" not in cleaned

    @patch("agent.tools.query_carriers_sql", return_value="No matching records found in the SQL database.")
    def test_zero_row_relaxation_skips_top_level_or(self, mock_sql):
        query = (
            "SELECT * FROM carriers WHERE hq_state = 'ZZ' "
            "OR hq_state = 'YY' AND safety_rating = 'satisfactory'"
        )
        res = carrier_sql_query.invoke({"query": query})
        assert "0 rows returned" in res
        assert mock_sql.call_count == 1

    def test_has_top_level_set_operator_ignores_quotes_comments_and_parens(self):
        assert not _has_top_level_set_operator(
            "SELECT * FROM carriers WHERE notes = 'UNION INTERSECT EXCEPT' "
            "-- UNION\n/* EXCEPT */ AND id IN (SELECT id FROM carriers UNION SELECT id FROM carriers)"
        )
        assert not _has_top_level_set_operator('SELECT * FROM carriers WHERE "UNION" = 1')
        assert _has_top_level_set_operator(
            "SELECT * FROM carriers WHERE hq_state = 'ZZ' UNION SELECT * FROM carriers WHERE hq_state = 'CA'"
        )
        assert _has_top_level_set_operator(
            "SELECT * FROM carriers WHERE hq_state = 'ZZ' INTERSECT SELECT * FROM carriers WHERE hq_state = 'CA'"
        )
        assert _has_top_level_set_operator(
            "SELECT * FROM carriers WHERE hq_state = 'ZZ' EXCEPT SELECT * FROM carriers WHERE hq_state = 'CA'"
        )

    @pytest.mark.parametrize("set_op", ["UNION", "UNION ALL", "INTERSECT", "EXCEPT"])
    @patch("agent.tools.query_carriers_sql", return_value="No matching records found in the SQL database.")
    def test_zero_row_relaxation_skips_compound_queries(self, mock_sql, set_op):
        query = (
            "SELECT * FROM carriers WHERE hq_state = 'ZZ' AND safety_rating = 'satisfactory' "
            f"{set_op} SELECT * FROM carriers WHERE hq_state = 'CA'"
        )
        res = carrier_sql_query.invoke({"query": query})
        assert "0 rows returned" in res
        assert mock_sql.call_count == 1


class TestSessionCacheAndFailover:
    def test_session_cache_hashes_keys_and_enforces_maxsize_and_ttl(self, monkeypatch):
        reset_active_models()
        monkeypatch.setattr(agent_nodes, "SESSION_CACHE_MAXSIZE", 2)
        monkeypatch.setattr(agent_nodes, "SESSION_CACHE_TTL_SECONDS", 10.0)

        now = [1000.0]
        monkeypatch.setattr(agent_nodes.time, "time", lambda: now[0])

        try:
            with patch("agent.nodes.create_model_instance", side_effect=lambda **kw: (MagicMock(), MagicMock())) as mock_create:
                get_active_models({"provider": "groq", "model": "m1", "api_key": "secret-key-1"})
                assert all("secret-key-1" not in str(k) for k in _session_cache)

                # Cache hit within TTL
                get_active_models({"provider": "groq", "model": "m1", "api_key": "secret-key-1"})
                assert mock_create.call_count == 1

                # Exceed maxsize=2 -> oldest evicted
                get_active_models({"provider": "groq", "model": "m2", "api_key": "secret-key-2"})
                get_active_models({"provider": "groq", "model": "m3", "api_key": "secret-key-3"})
                assert len(_session_cache) == 2

                # Advance time past TTL -> expired entry evicted and recreated
                now[0] = 1020.0
                get_active_models({"provider": "groq", "model": "m3", "api_key": "secret-key-3"})
                assert mock_create.call_count == 4
        finally:
            reset_active_models()

    def test_dual_failover_429_fails_fast_without_retry_loop(self):
        reset_active_models()
        rate_err = RateLimitError(
            message="rate limited",
            response=MagicMock(status_code=429, headers={}),
            body=None,
        )
        primary_llm = MagicMock()
        primary_llm.invoke.side_effect = rate_err
        sibling_llm = MagicMock()
        sibling_llm.invoke.side_effect = rate_err

        with (
            patch("agent.nodes.get_active_models", return_value=(primary_llm, primary_llm)),
            patch("agent.nodes.switch_to_sibling", return_value=(sibling_llm, sibling_llm)),
            pytest.raises(_DualFailoverExhaustedError),
        ):
            _invoke_with_retry(False, [HumanMessage(content="hi")])

        assert primary_llm.invoke.call_count == 1
        assert sibling_llm.invoke.call_count == 1


class TestModelFactory:
    def test_resolve_api_key_prefers_user_key_and_handles_missing(self, monkeypatch):
        monkeypatch.setattr(config, "GROQ_API_KEY", None)
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        assert resolve_api_key("groq", "  user-key  ") == "user-key"
        assert resolve_api_key("groq", None) is None
        assert resolve_api_key("unknown_provider", None) is None

    def test_create_model_instance_rejects_missing_key_and_bad_provider(self, monkeypatch):
        monkeypatch.setattr(config, "GROQ_API_KEY", None)
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        with pytest.raises(ValueError, match="GROQ_API_KEY is missing"):
            create_model_instance(provider="groq", api_key=None)
        with pytest.raises(ValueError, match="Unsupported LLM provider"):
            create_model_instance(provider="invalid_provider")


class TestFMCSAAuthorityMocked:
    @pytest.mark.parametrize(
        ("carrier_payload", "expected_marker"),
        [
            ({"legalName": "Safe Co", "statusCode": "A", "safetyRating": "Satisfactory"}, "PASS"),
            ({"legalName": "Dead Co", "statusCode": "I", "safetyRating": "Satisfactory"}, "FAIL — DO NOT DISPATCH"),
            ({"legalName": "Bad Co", "statusCode": "A", "safetyRating": "Unsatisfactory"}, "FAIL — DO NOT DISPATCH"),
            ({"legalName": "Warn Co", "statusCode": "A", "safetyRating": "Conditional"}, "WARNING — Supervisory Review Required"),
        ],
    )
    def test_fmcsa_live_api_status_gating(self, monkeypatch, carrier_payload, expected_marker):
        monkeypatch.setattr(config, "FMCSA_WEB_KEY", "test-fmcsa-key")
        body = json.dumps({"content": {"carrier": carrier_payload}}).encode("utf-8")
        mock_resp = MagicMock()
        mock_resp.read.return_value = body
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = lambda s, *a: None

        with (
            patch("agent.tools.fetch_carrier_by_dot", return_value=None),
            patch("urllib.request.urlopen", return_value=mock_resp),
        ):
            out = check_fmcsa_authority.invoke({"dot_number": "1234567"})
        assert expected_marker in out

    def test_fmcsa_live_api_failure_falls_back_to_local_db(self, monkeypatch):
        monkeypatch.setattr(config, "FMCSA_WEB_KEY", "secret-fmcsa-key")
        local_row = {
            "carrier_name": "Fallback Trucking",
            "mc_number": "654321",
            "hq_state": "OH",
            "years_operating": 10,
            "safety_rating": "unsatisfactory",
        }
        with (
            patch("agent.tools.fetch_carrier_by_dot", return_value=local_row),
            patch("urllib.request.urlopen", side_effect=OSError("network down")),
        ):
            out = check_fmcsa_authority.invoke({"dot_number": "1234567"})
        assert "DEMONSTRATION REGISTRY FALLBACK" in out
        assert "FAIL — DO NOT DISPATCH" in out


class TestFeedbackUtils:
    def test_save_and_load_feedback_migrates_legacy_json_array(self, tmp_path):
        import os

        fb_file = tmp_path / "feedback.json"
        legacy = [{"timestamp": "2026-01-01T00:00:00Z", "query": "q0", "response": "r0", "feedback": "up"}]
        fb_file.write_text(json.dumps(legacy), encoding="utf-8")

        with patch("rag.utils.os.replace", wraps=os.replace) as mock_replace:
            save_feedback("q1", "r1", "down", filepath=str(fb_file))
        assert mock_replace.call_count == 1
        assert list(tmp_path.glob(".feedback_*.tmp")) == []

        records = load_feedback(filepath=str(fb_file))
        assert len(records) == 2
        assert records[0]["query"] == "q0"
        assert records[1]["query"] == "q1"
        assert records[1]["feedback"] == "down"
        # Verify file was migrated to JSONL (each line is a standalone JSON object)
        lines = fb_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        assert all(line.startswith("{") for line in lines)

    def test_save_feedback_accepts_bare_filename(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        save_feedback("q_bare", "r_bare", "up", filepath="bare_feedback.json")

        fb_file = tmp_path / "bare_feedback.json"
        assert fb_file.exists()
        records = load_feedback(filepath="bare_feedback.json")
        assert len(records) == 1
        assert records[0]["query"] == "q_bare"
        assert records[0]["feedback"] == "up"


class TestRerankerEmbeddingReuse:
    def test_rerank_cosine_reuses_precomputed_embeddings_for_partial_pool(self):
        import numpy as np

        from rag.reranker import rerank_documents

        mock_embed = MagicMock()
        mock_embed.encode.return_value = np.array([[0.0, 1.0]], dtype=np.float32)

        with patch("rag.reranker.get_embed_model", return_value=mock_embed):
            ranked = rerank_documents(
                query="cold chain",
                documents=["precomputed doc", "bm25-only doc"],
                metadatas=[{"id": 1}, {"id": 2}],
                top_k=2,
                doc_embeddings=[np.array([1.0, 0.0], dtype=np.float32), None],
                query_embedding=np.array([1.0, 0.0], dtype=np.float32),
                force_cosine=True,
            )

        mock_embed.encode.assert_called_once_with(["bm25-only doc"], convert_to_numpy=True)
        assert ranked[0]["document"] == "precomputed doc"
        assert ranked[0]["score"] > ranked[1]["score"]


class TestWebSearchFallbacks:
    def test_tavily_primary_returns_formatted_results(self, monkeypatch):
        from types import SimpleNamespace

        from agent.tools import web_search

        monkeypatch.setattr(config, "TAVILY_API_KEY", "test-tavily-key")
        mock_client = MagicMock()
        mock_client.search.return_value = {
            "results": [{"title": "Spot Rate", "url": "https://example.com", "content": "$2.20/mi"}]
        }
        monkeypatch.setitem(sys.modules, "tavily", SimpleNamespace(TavilyClient=MagicMock(return_value=mock_client)))

        out = web_search.invoke({"query": "dry van spot rate"})
        assert "Title: Spot Rate" in out
        assert "https://example.com" in out
        assert "$2.20/mi" in out

    def test_tavily_error_falls_back_to_ddgs_text_and_news(self, monkeypatch):
        from types import SimpleNamespace

        from agent.tools import web_search

        monkeypatch.setattr(config, "TAVILY_API_KEY", "test-tavily-key")
        bad_tavily = MagicMock(side_effect=RuntimeError("tavily down"))
        monkeypatch.setitem(sys.modules, "tavily", SimpleNamespace(TavilyClient=bad_tavily))

        mock_ddgs_ctx = MagicMock()
        mock_ddgs_ctx.text.return_value = []
        mock_ddgs_ctx.news.return_value = [
            {"source": "FreightNews", "title": "Reefer Update", "url": "https://news.example", "body": "Rates up"}
        ]
        mock_ddgs_cls = MagicMock()
        mock_ddgs_cls.return_value.__enter__ = lambda s: mock_ddgs_ctx
        mock_ddgs_cls.return_value.__exit__ = lambda s, *a: None

        with patch("agent.tools.DDGS", mock_ddgs_cls):
            out = web_search.invoke({"query": "reefer rates"})

        assert "Source: FreightNews" in out
        assert "Title: Reefer Update" in out

    def test_ddgs_failure_returns_graceful_error(self, monkeypatch):
        from agent.tools import web_search

        monkeypatch.setattr(config, "TAVILY_API_KEY", None)
        with patch("agent.tools.DDGS", side_effect=OSError("network blocked")):
            out = web_search.invoke({"query": "spot rate"})
        assert "temporarily unavailable" in out


class TestSQLiteReadOnlyAndFTSSync:
    def test_setup_idempotency_mode_ro_and_fts5_triggers(self, tmp_path, monkeypatch):
        import sqlite3

        from rag.retriever import (
            fetch_carrier_by_dot,
            query_carriers_sql,
            retrieve_carriers_bm25,
        )
        from rag.setup_sqlite import setup_sqlite

        db_file = tmp_path / "carriers.db"
        json_file = tmp_path / "carriers.json"
        carriers = [
            {
                "carrier_name": "Alpha Cold Logistics",
                "dot_number": "1111111",
                "mc_number": "222222",
                "hq_state": "OH",
                "service_regions": ["Midwest"],
                "equipment_types": ["reefer"],
                "cargo_specializations": ["pharmaceuticals"],
                "safety_rating": "satisfactory",
                "years_operating": 12,
                "contact_email": "ops@alpha.test",
                "notes": "Cold chain GDP compliant with -20°C telemetry.",
            },
            {
                "carrier_name": "Beta Flatbed Co",
                "dot_number": "3333333",
                "mc_number": "444444",
                "hq_state": "TX",
                "service_regions": ["Southwest"],
                "equipment_types": ["flatbed"],
                "cargo_specializations": ["building materials"],
                "safety_rating": "conditional",
                "years_operating": 5,
                "contact_email": "ops@beta.test",
                "notes": "Heavy steel tarps and Moffett forklift.",
            },
        ]
        json_file.write_text(json.dumps(carriers), encoding="utf-8")
        monkeypatch.setattr(config, "DB_PATH", str(db_file))
        monkeypatch.setattr(config, "CARRIERS_JSON_PATH", str(json_file))

        setup_sqlite()
        # Idempotent second call should not fail or duplicate rows
        setup_sqlite(force=False)

        # Engine-level ?mode=ro rejects writes even if query_carriers_sql is called directly
        err_out = query_carriers_sql("DELETE FROM carriers")
        assert "SQLite Error" in err_out

        # fetch_carrier_by_dot
        rec = fetch_carrier_by_dot("1111111")
        assert rec is not None and rec["carrier_name"] == "Alpha Cold Logistics"
        assert fetch_carrier_by_dot("9999999") is None

        # FTS5 initial match + UPDATE trigger + DELETE trigger
        assert len(retrieve_carriers_bm25("Moffett")) == 1
        with contextlib.closing(sqlite3.connect(str(db_file))) as conn, conn:
            conn.execute("UPDATE carriers SET notes = 'Cryogenic liquid nitrogen specialist' WHERE dot_number = '3333333'")
        assert len(retrieve_carriers_bm25("Cryogenic")) == 1
        assert len(retrieve_carriers_bm25("Moffett")) == 0

        with contextlib.closing(sqlite3.connect(str(db_file))) as conn, conn:
            conn.execute("DELETE FROM carriers WHERE dot_number = '3333333'")
        assert len(retrieve_carriers_bm25("Cryogenic")) == 0

    def test_sql_progress_handler_aborts_runaway_recursive_cte(self, tmp_path, monkeypatch):
        import sqlite3
        import time

        from rag import retriever
        from rag.retriever import query_carriers_sql

        db_file = tmp_path / "carriers.db"
        with contextlib.closing(sqlite3.connect(str(db_file))) as conn, conn:
            conn.execute("CREATE TABLE carriers (id INTEGER PRIMARY KEY, carrier_name TEXT)")
        monkeypatch.setattr(config, "DB_PATH", str(db_file))
        monkeypatch.setattr(retriever, "_SQL_QUERY_TIMEOUT_SECONDS", 0.05)

        t0 = time.monotonic()
        out = query_carriers_sql(
            "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM r WHERE x < 100000000) "
            "SELECT COUNT(*) AS cnt FROM r"
        )
        elapsed = time.monotonic() - t0
        assert elapsed < 1.5
        assert "SQLite Error" in out
        assert "interrupted" in out.lower()

    def test_sql_authorizer_rejects_pragma_attach_and_blob_dos_but_allows_carrier_queries(self, tmp_path, monkeypatch):
        from rag.retriever import query_carriers_sql
        from rag.setup_sqlite import setup_sqlite

        db_file = tmp_path / "carriers.db"
        json_file = tmp_path / "carriers.json"
        carriers = [
            {
                "carrier_name": f"Carrier {i}",
                "dot_number": f"{1000000 + i}",
                "mc_number": f"{200000 + i}",
                "hq_state": "OH",
                "service_regions": ["Midwest"],
                "equipment_types": ["dry van"],
                "cargo_specializations": ["general freight"],
                "safety_rating": "satisfactory",
                "years_operating": 5,
                "contact_email": f"ops{i}@test.local",
                "notes": "Reliable dry van carrier.",
            }
            for i in range(30)
        ]
        json_file.write_text(json.dumps(carriers), encoding="utf-8")
        monkeypatch.setattr(config, "DB_PATH", str(db_file))
        monkeypatch.setattr(config, "CARRIERS_JSON_PATH", str(json_file))
        setup_sqlite()

        for blocked_sql in [
            "SELECT * FROM pragma_table_list",
            "PRAGMA table_info(carriers)",
            "SELECT * FROM sqlite_master",
            "ATTACH DATABASE ':memory:' AS x",
            "SELECT length(randomblob(100))",
            "SELECT length(zeroblob(100))",
        ]:
            out = query_carriers_sql(blocked_sql)
            assert "SQLite Error" in out, f"Expected rejection for: {blocked_sql}"
            assert "carriers_fts_data" not in out

        assert "Carrier Name: Carrier 0" in query_carriers_sql(
            "SELECT * FROM carriers WHERE EXISTS (SELECT 1 FROM json_each(service_regions) WHERE value = 'Midwest') LIMIT 1"
        )
        assert "Carrier Name: Carrier 0" in query_carriers_sql(
            "SELECT c.carrier_name FROM carriers c JOIN carriers_fts f ON c.id = f.rowid WHERE carriers_fts MATCH 'Reliable' LIMIT 1"
        )
        bounded_out = query_carriers_sql("SELECT carrier_name FROM carriers ORDER BY id")
        assert bounded_out.count("Carrier Name:") == 25
        assert "truncated to 25 rows" in bounded_out

    def test_ro_sqlite_uri_encodes_percent_and_spaces_read_only(self, tmp_path, monkeypatch):
        import sqlite3

        from rag.retriever import (
            _ro_sqlite_uri,
            fetch_carrier_by_dot,
            query_carriers_sql,
        )

        db_dir = tmp_path / "dir with space"
        db_dir.mkdir()
        db_file = db_dir / "fiq%20test.db"
        with contextlib.closing(sqlite3.connect(str(db_file))) as conn, conn:
            conn.execute(
                "CREATE TABLE carriers ("
                "carrier_name TEXT, dot_number TEXT, mc_number TEXT, "
                "hq_state TEXT, safety_rating TEXT, years_operating INTEGER)"
            )
            conn.execute(
                "INSERT INTO carriers VALUES (?, ?, ?, ?, ?, ?)",
                ("Encoded DB Carrier", "1234567", "7654321", "OH", "satisfactory", 8),
            )

        uri = _ro_sqlite_uri(str(db_file))
        assert uri.startswith("file:///")
        assert uri.endswith("?mode=ro")
        assert "dir%20with%20space" in uri
        assert "fiq%2520test.db" in uri

        monkeypatch.setattr(config, "DB_PATH", str(db_file))
        rec = fetch_carrier_by_dot("1234567")
        assert rec is not None and rec["carrier_name"] == "Encoded DB Carrier"
        assert "SQLite Error" in query_carriers_sql("DELETE FROM carriers")


class TestCrossEncoderFallback:
    def test_cross_encoder_failure_cools_down_then_retries_and_falls_back_to_cosine(self, monkeypatch):
        import numpy as np

        from rag import reranker

        now = [1000.0]
        monkeypatch.setattr(reranker.time, "monotonic", lambda: now[0])
        monkeypatch.setattr(reranker, "_CROSS_ENCODER", None)
        monkeypatch.setattr(reranker, "_CROSS_ENCODER_FAILED_AT", 0.0)

        mock_embed = MagicMock()
        mock_embed.encode.return_value = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
        recovered_ce = MagicMock()

        with (
            patch.object(
                reranker,
                "_FastCrossEncoderWrapper",
                side_effect=[RuntimeError("onnx load failed"), recovered_ce],
            ) as mock_ce,
            patch("rag.reranker.get_embed_model", return_value=mock_embed),
        ):
            ranked = reranker.rerank_documents(
                query="target",
                documents=["doc low", "doc high"],
                metadatas=[{"id": 1}, {"id": 2}],
                top_k=2,
                query_embedding=np.array([1.0, 0.0], dtype=np.float32),
            )
            assert reranker._CROSS_ENCODER_FAILED_AT == 1000.0
            assert ranked[0]["document"] == "doc high"

            # Lookup within cooldown must short-circuit without retrying constructor
            now[0] = 1000.0 + reranker._CROSS_ENCODER_RETRY_COOLDOWN_SECONDS - 1.0
            assert reranker.get_cross_encoder() is None
            assert mock_ce.call_count == 1

            # Lookup after cooldown expires must retry and clear failure timestamp on success
            now[0] = 1000.0 + reranker._CROSS_ENCODER_RETRY_COOLDOWN_SECONDS + 1.0
            assert reranker.get_cross_encoder() is recovered_ce
            assert mock_ce.call_count == 2
            assert reranker._CROSS_ENCODER_FAILED_AT == 0.0


class TestFailoverCooldownAndConsecutiveGuardrail:
    def test_three_consecutive_same_tool_different_args_triggers_guardrail(self):
        state = {
            "messages": [
                HumanMessage(content="search carriers"),
                AIMessage(content="", tool_calls=[{"id": "1", "name": "carrier_sql_query", "args": {"query": "SELECT 1"}}]),
                ToolMessage(content="r1", tool_call_id="1", name="carrier_sql_query"),
                AIMessage(content="", tool_calls=[{"id": "2", "name": "carrier_sql_query", "args": {"query": "SELECT 2"}}]),
                ToolMessage(content="r2", tool_call_id="2", name="carrier_sql_query"),
                AIMessage(content="", tool_calls=[{"id": "3", "name": "carrier_sql_query", "args": {"query": "SELECT 3"}}]),
                ToolMessage(content="r3", tool_call_id="3", name="carrier_sql_query"),
            ]
        }
        with patch("agent.nodes._invoke_with_retry", return_value=AIMessage(content="Done")) as mock_invoke:
            out = agent_node(state)
        assert out["messages"][0].content == "Done"
        assert mock_invoke.call_args[0][0] is False

    def test_failover_cooldown_restores_primary_model(self, monkeypatch):
        from agent.nodes import switch_to_sibling

        reset_active_models()
        now = [2000.0]
        monkeypatch.setattr(agent_nodes.time, "time", lambda: now[0])
        monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
        monkeypatch.setattr(config, "AGENT_MODEL", "qwen/qwen3.8-27b")

        try:
            with patch("agent.nodes.create_model_instance", side_effect=lambda **kw: (MagicMock(), MagicMock())) as mock_create:
                get_active_models()
                switch_to_sibling("qwen/qwen3.8-27b")
                assert mock_create.call_count == 2

                # Advance past FAILOVER_COOLDOWN_SECONDS (300s) -> restores primary model
                now[0] += agent_nodes.FAILOVER_COOLDOWN_SECONDS + 5.0
                get_active_models()
                assert mock_create.call_count == 3
                assert mock_create.call_args_list[-1].kwargs["model_name"] == "qwen/qwen3.8-27b"
        finally:
            reset_active_models()

    def test_session_failover_does_not_mutate_configurable_and_persists_cooldown(self, monkeypatch):
        from agent.nodes import SIBLING_MODEL_MAP, switch_to_sibling

        reset_active_models()
        now = [3000.0]
        monkeypatch.setattr(agent_nodes.time, "time", lambda: now[0])

        assert SIBLING_MODEL_MAP["groq"]("Qwen/Qwen3.8-27b") == "openai/gpt-oss-120b"
        assert SIBLING_MODEL_MAP["openai"]("GPT-4o-Mini") == "gpt-4o"

        cfg = {"provider": "groq", "model": "qwen/qwen3.8-27b", "api_key": "k1"}
        try:
            with patch(
                "agent.nodes.create_model_instance",
                side_effect=lambda **kw: (kw["model_name"], kw["model_name"]),
            ):
                switch_to_sibling("Qwen/Qwen3.8-27b", configurable=cfg)
                assert cfg == {"provider": "groq", "model": "qwen/qwen3.8-27b", "api_key": "k1"}

                # Fresh configurable dict simulating next Streamlit turn routes to sibling within cooldown
                fresh_cfg = {"provider": "groq", "model": "qwen/qwen3.8-27b", "api_key": "k1"}
                assert get_active_models(fresh_cfg) == ("openai/gpt-oss-120b", "openai/gpt-oss-120b")

                # Different API key is isolated from the redirect
                other_cfg = {"provider": "groq", "model": "qwen/qwen3.8-27b", "api_key": "k2"}
                assert get_active_models(other_cfg) == ("qwen/qwen3.8-27b", "qwen/qwen3.8-27b")

                # Advancing past FAILOVER_COOLDOWN_SECONDS restores primary model
                now[0] += agent_nodes.FAILOVER_COOLDOWN_SECONDS + 1.0
                assert get_active_models(fresh_cfg) == ("qwen/qwen3.8-27b", "qwen/qwen3.8-27b")
        finally:
            reset_active_models()


class TestUISecurityAndResilienceGuardrails:
    def test_redact_secrets_strips_env_and_session_keys(self):
        secrets = [
            "gsk_groq_secret_123",
            "sk-openai-secret-456",
            "tvly-tavily-secret-789",
            "fmcsa-web-secret-000",
            "session-override-key-xyz",
            "short",
            "short-longer-secret",
            None,
            "",
            "   ",
        ]
        msg = (
            "Failed auth: groq=gsk_groq_secret_123 openai=sk-openai-secret-456 "
            "tavily=tvly-tavily-secret-789 fmcsa=fmcsa-web-secret-000 "
            "session=session-override-key-xyz nested=short-longer-secret"
        )
        redacted = _redact_secrets(msg, secrets)
        for secret in (
            "gsk_groq_secret_123",
            "sk-openai-secret-456",
            "tvly-tavily-secret-789",
            "fmcsa-web-secret-000",
            "session-override-key-xyz",
            "short-longer-secret",
        ):
            assert secret not in redacted
        assert redacted.count("[REDACTED]") == 6

    @pytest.mark.parametrize(
        "bad_key",
        [
            None,
            "",
            "   ",
            "your_groq_api_key_here",
            "your_openai_api_key_here",
            "your_tavily_api_key_here",
            "your_fmcsa_web_key_here",
            "  YOUR_GROQ_API_KEY_HERE  ",
        ],
    )
    def test_is_configured_key_rejects_empty_and_placeholders(self, bad_key):
        assert is_configured_key(bad_key) is False

    @pytest.mark.parametrize(
        "valid_key",
        ["gsk_live_example_123456", "sk-proj-abc123", "tvly-real-key-99"],
    )
    def test_is_configured_key_accepts_realistic_keys(self, valid_key):
        assert is_configured_key(valid_key) is True

    def test_retrieve_carriers_semantic_falls_back_to_bm25_on_embed_error(self, caplog):
        from rag import retriever

        bm25_cands = [
            {"dot_number": "101", "document": "Carrier One DOT 101", "metadata": {"dot_number": "101"}},
            {"dot_number": "102", "document": "Carrier Two DOT 102", "metadata": {"dot_number": "102"}},
            {"dot_number": "103", "document": "Carrier Three DOT 103", "metadata": {"dot_number": "103"}},
        ]
        with (
            caplog.at_level("WARNING", logger="rag.retriever"),
            patch("rag.retriever.os.path.exists", return_value=True),
            patch("rag.retriever.retrieve_carriers_bm25", return_value=bm25_cands),
            patch("rag.retriever.get_embed_model", side_effect=OSError("model offline")),
        ):
            out = retriever.retrieve_carriers_semantic("cold chain", k=2)

        assert out == ["Carrier One DOT 101", "Carrier Two DOT 102"]
        assert any("BM25" in rec.message for rec in caplog.records)

    def test_retrieve_carriers_semantic_falls_back_to_bm25_on_chroma_error(self):
        import numpy as np

        from rag import retriever

        bm25_cands = [{"dot_number": "201", "document": "Carrier Chroma Fallback", "metadata": {"dot_number": "201"}}]
        mock_embed = MagicMock()
        mock_embed.encode.return_value = np.array([1.0, 0.0], dtype=np.float32)

        with (
            patch("rag.retriever.os.path.exists", return_value=True),
            patch("rag.retriever.retrieve_carriers_bm25", return_value=bm25_cands),
            patch("rag.retriever.get_embed_model", return_value=mock_embed),
            patch("rag.retriever.get_chroma_collection", side_effect=RuntimeError("chroma corrupt")),
        ):
            out = retriever.retrieve_carriers_semantic("reefer", k=3)

        assert out == ["Carrier Chroma Fallback"]

    def test_retrieve_carriers_semantic_resets_and_retries_stale_chroma_collection(self):
        import numpy as np

        from rag import retriever

        class NotFoundError(Exception):
            pass

        stale_collection = MagicMock()
        stale_collection.count.side_effect = NotFoundError("Collection [carriers] does not exist")

        fresh_collection = MagicMock()
        fresh_collection.count.return_value = 1
        fresh_collection.query.return_value = {
            "documents": [["Fresh Carrier DOT 301"]],
            "metadatas": [[{"dot_number": "301", "carrier_name": "Fresh Co", "hq_state": "TX", "safety_rating": "satisfactory"}]],
            "embeddings": [[[1.0, 0.0]]],
        }

        mock_embed = MagicMock()
        mock_embed.encode.return_value = np.array([1.0, 0.0], dtype=np.float32)

        with (
            patch("rag.retriever.os.path.exists", return_value=True),
            patch("rag.retriever.retrieve_carriers_bm25", return_value=[]),
            patch("rag.retriever.get_embed_model", return_value=mock_embed),
            patch("rag.retriever.get_chroma_collection", side_effect=[stale_collection, fresh_collection]) as mock_get_col,
            patch("rag.retriever.reset_chroma_collection", wraps=retriever.reset_chroma_collection) as mock_reset,
            patch(
                "rag.retriever.rerank_documents",
                side_effect=lambda q, docs, metas, top_k, **kw: [
                    {"document": docs[0], "score": 1.0, "metadata": metas[0]}
                ],
            ),
        ):
            out = retriever.retrieve_carriers_semantic("flatbed", k=3)

        assert out == ["Fresh Carrier DOT 301"]
        assert mock_reset.call_count == 1
        assert mock_get_col.call_count == 2

    def test_fast_cross_encoder_predict_handles_mixed_queries_in_order(self):
        from rag.reranker import _FastCrossEncoderWrapper

        wrapper = object.__new__(_FastCrossEncoderWrapper)
        mock_model = MagicMock()
        score_map = {
            ("q1", "d1"): 0.25,
            ("q1", "d3"): 0.75,
            ("q2", "d2"): 0.90,
        }
        mock_model.rerank.side_effect = lambda q, docs: [score_map[(q, d)] for d in docs]
        wrapper._model = mock_model

        scores = wrapper.predict([["q1", "d1"], ["q2", "d2"], ["q1", "d3"]])
        assert scores.tolist() == pytest.approx([0.25, 0.90, 0.75])
        assert mock_model.rerank.call_count == 2
        assert wrapper.predict([]).tolist() == []


class TestCIAndConfigHygiene:
    def test_pyproject_dependencies_match_requirements_txt(self):
        from pathlib import Path

        import tomllib

        root = Path(__file__).resolve().parent.parent
        with (root / "pyproject.toml").open("rb") as f:
            pyproject = tomllib.load(f)

        pyproject_deps = pyproject["project"]["dependencies"]
        req_lines = [
            line.strip()
            for line in (root / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        assert sorted(pyproject_deps) == sorted(req_lines)
        assert not any(dep.startswith(("langchain>=", "langchain==", "langchain-community")) for dep in pyproject_deps)
        viz_extra = pyproject["project"]["optional-dependencies"]["viz"]
        assert any(dep.startswith("matplotlib") for dep in viz_extra)

    def test_sync_to_hf_workflow_shares_ignores_and_protects_feedback(self):
        import ast
        import fnmatch
        from pathlib import Path

        import yaml

        wf_path = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "sync_to_hf.yml"
        workflow = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        steps = workflow["jobs"]["sync-to-hub"]["steps"]
        upload_step = next(s for s in steps if s.get("name") == "Upload to Hugging Face (xet)")
        run_script = upload_step["run"]
        py_source = run_script.split("python - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]

        tree = ast.parse(py_source)
        assignments = {}
        upload_ignore_expr = None
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in {"IGNORE_PATTERNS", "PROTECTED_PATHS"}:
                    assignments[name] = ast.literal_eval(node.value)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "upload_folder":
                for kw in node.keywords:
                    if kw.arg == "ignore_patterns":
                        upload_ignore_expr = ast.unparse(kw.value)

        ignore_patterns = assignments["IGNORE_PATTERNS"]
        protected_paths = assignments["PROTECTED_PATHS"]

        assert upload_ignore_expr == "IGNORE_PATTERNS"
        for required_ignore in (".env", "scratch/*", "report.json", "comment.md", "scenarios/*"):
            assert required_ignore in ignore_patterns
        assert "data/feedback.json" in protected_paths
        assert "is_ignored(rel_path)" in py_source
        assert "is_ignored(p)" in py_source

        def _is_ignored(path: str) -> bool:
            return any(fnmatch.fnmatch(path, pat) for pat in ignore_patterns)

        for excluded in (".env", "scratch/out.png", "report.json", "comment.md", "scenarios/case.json", "tests/test_unit.py", ".github/workflows/verify.yml", "agent/__pycache__/x.pyc"):
            assert _is_ignored(excluded), f"Expected ignored: {excluded}"
        for synced in ("app.py", "data/carriers.json"):
            assert not _is_ignored(synced), f"Expected synced: {synced}"

    def test_agent_node_handles_tool_call_missing_name(self):
        ai_missing = AIMessage(content="")
        object.__setattr__(ai_missing, "tool_calls", [{"id": "c1", "args": {}}])
        ai_empty = AIMessage(content="")
        object.__setattr__(ai_empty, "tool_calls", [{"id": "c2", "name": "", "args": {}}])
        state = {
            "messages": [
                HumanMessage(content="check carrier"),
                ai_missing,
                ToolMessage(content="out1", tool_call_id="c1", name=""),
                ai_empty,
                ToolMessage(content="out2", tool_call_id="c2", name=""),
            ]
        }
        with patch("agent.nodes._invoke_with_retry", return_value=AIMessage(content="ok")) as mock_invoke:
            out = agent_node(state)
        assert out["messages"][0].content == "ok"
        assert mock_invoke.call_args[0][0] is True

    @pytest.mark.parametrize(
        ("raw_value", "expected"),
        [("", 950), ("abc", 950), ("0", 1), ("-5", 1), ("512", 512)],
    )
    def test_config_reload_bounds_max_output_tokens_without_makedirs(self, monkeypatch, raw_value, expected):
        import importlib
        import os

        prev = os.environ.get("MAX_OUTPUT_TOKENS")
        monkeypatch.setenv("MAX_OUTPUT_TOKENS", raw_value)
        try:
            with patch("os.makedirs") as mock_makedirs:
                importlib.reload(config)
            assert config.MAX_OUTPUT_TOKENS == expected  # noqa: SIM300 — MAX_OUTPUT_TOKENS is a reloaded module setting
            mock_makedirs.assert_not_called()
        finally:
            if prev is None:
                monkeypatch.delenv("MAX_OUTPUT_TOKENS", raising=False)
            else:
                monkeypatch.setenv("MAX_OUTPUT_TOKENS", prev)
            importlib.reload(config)


class TestEvalIntegrityAndDocSync:
    def test_docs_match_cross_encoder_model_and_benchmark_metrics(self):
        from pathlib import Path

        root = Path(__file__).resolve().parent.parent
        bench = json.loads((root / "data" / "benchmark_results.json").read_text(encoding="utf-8"))
        model_name = config.CROSS_ENCODER_MODEL_NAME
        legacy_model = "cross-encoder/ms-marco-MiniLM-L-6-v2"

        agents_md = (root / "AGENTS.md").read_text(encoding="utf-8")
        readme_md = (root / "README.md").read_text(encoding="utf-8")
        adr001_md = (root / "docs" / "adr" / "ADR-001-sql-vs-vector-routing.md").read_text(encoding="utf-8")
        adr002_md = (root / "docs" / "adr" / "ADR-002-neural-cross-encoder-reranking.md").read_text(encoding="utf-8")

        for doc_name, doc_text in (
            ("AGENTS.md", agents_md),
            ("README.md", readme_md),
            ("ADR-002", adr002_md),
        ):
            assert model_name in doc_text, f"{doc_name} missing {model_name}"
            assert legacy_model not in doc_text, f"{doc_name} still cites legacy {legacy_model}"

        qual_vec_h1 = f"{bench['categories']['Qualitative']['ChromaDB Base Vector']['hit@1']:.3f}"
        qual_vec_mrr = f"{bench['categories']['Qualitative']['ChromaDB Base Vector']['mrr']:.3f}"
        assert f"{qual_vec_h1} ({qual_vec_mrr})" in readme_md

        cosine_lat = f"{bench['overall']['Reranked Search (Cosine)']['latency_ms']:.2f}"
        ce_lat = f"{bench['overall']['Reranked Hybrid (Cross-Encoder)']['latency_ms']:.2f}"
        cosine_mrr = f"{bench['overall']['Reranked Search (Cosine)']['mrr']:.3f}"
        sqlite_lat = f"{bench['overall']['SQLite Exact Query']['latency_ms']:.2f}"
        for expected in (f"{cosine_lat} ms", f"{ce_lat} ms", cosine_mrr, f"{sqlite_lat} ms"):
            assert expected in adr002_md, f"ADR-002 missing benchmark value {expected}"

        sqlite_approx = f"~{float(sqlite_lat):.1f} ms"
        assert "~5 ms" not in readme_md
        assert "~5 ms" not in adr001_md
        assert sqlite_approx in readme_md
        assert sqlite_approx in adr001_md

    def test_eval_fails_loudly_on_empty_targets(self, tmp_path, monkeypatch):
        import sqlite3

        from tests import evaluate_retrieval

        with pytest.raises(ValueError, match="non-empty"):
            evaluate_retrieval.calculate_metrics(["1234567"], [])

        db_file = tmp_path / "empty_carriers.db"
        with contextlib.closing(sqlite3.connect(str(db_file))) as conn, conn:
            conn.execute("CREATE TABLE carriers (dot_number TEXT)")

        monkeypatch.setattr(config, "DB_PATH", str(db_file))
        monkeypatch.setattr(
            evaluate_retrieval,
            "EVAL_CASES",
            [{"category": "Structured", "query": "empty query", "sql": "SELECT dot_number FROM carriers"}],
        )
        with pytest.raises(ValueError, match="Empty ground-truth targets"):
            evaluate_retrieval.resolve_ground_truth_targets()

    def test_eval_scripts_default_no_write_and_tag_oracle(self):
        from tests import evaluate_agent_trajectories, evaluate_retrieval

        assert "SQLite Exact Query" in evaluate_retrieval.ORACLE_STRATEGIES
        ret_defaults = evaluate_retrieval.parse_args([])
        assert ret_defaults.write is False and ret_defaults.output is None
        assert evaluate_retrieval.parse_args(["--write"]).write is True
        assert evaluate_retrieval.parse_args(["--output", "tmp.json"]).output == "tmp.json"

        traj_defaults = evaluate_agent_trajectories.parse_args([])
        assert traj_defaults.write is False and traj_defaults.output is None and traj_defaults.delay == 4.0
        assert evaluate_agent_trajectories.parse_args(["--write"]).write is True
        assert evaluate_agent_trajectories.parse_args(["--output", "tmp.json"]).output == "tmp.json"
        assert evaluate_agent_trajectories.parse_args(["--delay", "0"]).delay == 0.0


class TestAuditCoverageAdditions:
    def test_security_handles_non_string_inputs(self):
        assert is_configured_key(123) is False  # type: ignore[arg-type]
        assert is_configured_key(True) is False  # type: ignore[arg-type]
        assert _redact_secrets(RuntimeError("boom gsk_abc123456"), ["gsk_abc123456"]) == "boom [REDACTED]"

    def test_bind_tools_safely_fallbacks(self):
        from agent.models import bind_tools_safely

        llm_no_parallel = MagicMock()
        llm_no_parallel.bind_tools.side_effect = [TypeError("unsupported kwarg"), "bound-ok"]
        assert bind_tools_safely(llm_no_parallel) == "bound-ok"
        assert llm_no_parallel.bind_tools.call_count == 2

        llm_broken = MagicMock()
        llm_broken.bind_tools.side_effect = [ValueError("bad"), RuntimeError("boom")]
        assert bind_tools_safely(llm_broken) is llm_broken

    def test_reranker_empty_zero_norm_and_runtime_exception_fallback(self):
        import numpy as np

        from rag import reranker

        assert reranker.rerank_documents("q", []) == []

        bad_ce = MagicMock()
        bad_ce.predict.side_effect = RuntimeError("onnx runtime crash")
        mock_embed = MagicMock()
        mock_embed.encode.return_value = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)

        with (
            patch("rag.reranker.get_cross_encoder", return_value=bad_ce),
            patch("rag.reranker.get_embed_model", return_value=mock_embed),
        ):
            ranked = reranker.rerank_documents(
                query="cold chain",
                documents=["zero vec doc", "match doc"],
                metadatas=[{"id": 1}, {"id": 2}],
                top_k=2,
                query_embedding=np.array([1.0, 0.0], dtype=np.float32),
            )
        assert ranked[0]["document"] == "match doc"
        assert ranked[1]["score"] == 0.0

    def test_hybrid_cosine_backfills_bm25_embeddings_regardless_of_chroma_order(self):
        import numpy as np

        from rag import retriever

        bm25_cands = [
            {"dot_number": "10", "document": "BM25 Ten", "metadata": {"dot_number": "10"}},
            {"dot_number": "20", "document": "BM25 Twenty", "metadata": {"dot_number": "20"}},
        ]
        mock_embed = MagicMock()
        mock_embed.encode.return_value = np.array([1.0, 0.0], dtype=np.float32)

        mock_col = MagicMock()
        mock_col.get.return_value = {
            "ids": ["20", "10"],
            "embeddings": [np.array([1.0, 0.0], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32)],
        }

        with (
            patch("rag.retriever.retrieve_carriers_bm25", return_value=bm25_cands),
            patch("rag.retriever._fetch_dense_candidates", return_value=[]),
            patch("rag.retriever.get_chroma_collection", return_value=mock_col),
            patch("rag.retriever.get_embed_model", return_value=mock_embed),
        ):
            ranked = retriever.retrieve_carriers_hybrid_ranked("cold", k=2, force_cosine=True)

        assert ranked[0]["metadata"]["dot_number"] == "20"
        assert ranked[0]["score"] > ranked[1]["score"]
        mock_embed.encode.assert_called_once()

    def test_query_carriers_sql_missing_db_and_truncates_notes(self, tmp_path, monkeypatch):
        import sqlite3

        from rag.retriever import query_carriers_sql

        monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "missing.db"))
        assert "not initialized" in query_carriers_sql("SELECT 1")

        db_file = tmp_path / "notes.db"
        long_note = "A" * 150
        with contextlib.closing(sqlite3.connect(str(db_file))) as conn, conn:
            conn.execute("CREATE TABLE carriers (carrier_name TEXT, notes TEXT)")
            conn.executemany(
                "INSERT INTO carriers VALUES (?, ?)",
                [(f"C{i}", long_note) for i in range(4)],
            )
        monkeypatch.setattr(config, "DB_PATH", str(db_file))
        out = query_carriers_sql("SELECT carrier_name, notes FROM carriers")
        assert "..." in out
        assert long_note not in out

    def test_rag_utils_format_helpers(self):
        from rag.utils import format_carrier_document, format_message_content

        doc = format_carrier_document({
            "carrier_name": "Test Co",
            "service_regions": '["Midwest", "South"]',
            "equipment_types": ["reefer"],
            "cargo_specializations": "[not-json",
        })
        assert "Service Regions: Midwest, South" in doc
        assert "Equipment: reefer" in doc
        assert "Specializations: [not-json" in doc

        assert format_message_content([{"type": "text", "text": "hi "}, {"type": "image"}, "there"]) == "hi there"
        assert format_message_content(42) == "42"

    def test_windowed_messages_backward_walk_and_extract_model_name(self):
        from types import SimpleNamespace

        from agent.nodes import _extract_model_name

        msgs = [
            HumanMessage(content="turn 1"),
            AIMessage(content="a1"),
            ToolMessage(content="t1", tool_call_id="1", name="t"),
            ToolMessage(content="t2", tool_call_id="2", name="t"),
            AIMessage(content="a2"),
        ]
        windowed = get_windowed_messages(msgs, max_messages=3)
        assert isinstance(windowed[0], HumanMessage)
        assert windowed[0].content == "turn 1"

        assert _extract_model_name(None) == ""
        assert _extract_model_name(SimpleNamespace(bound=SimpleNamespace(model_name="m-bound"))) == "m-bound"
        assert _extract_model_name(SimpleNamespace(model="m-raw")) == "m-raw"

    def test_invoke_with_retry_primary_429_switches_to_sibling_and_succeeds(self):
        rate_err = RateLimitError(
            message="rate limited",
            response=MagicMock(status_code=429, headers={}),
            body=None,
        )
        primary = MagicMock()
        primary.invoke.side_effect = rate_err
        sibling = MagicMock()
        sibling.invoke.return_value = AIMessage(content="from sibling")

        with (
            patch("agent.nodes.get_active_models", return_value=(primary, primary)),
            patch("agent.nodes.switch_to_sibling", return_value=(sibling, sibling)),
        ):
            out = _invoke_with_retry(False, [HumanMessage(content="hi")])

        assert out.content == "from sibling"
        assert primary.invoke.call_count == 1
        assert sibling.invoke.call_count == 1

    def test_tools_semantic_cte_fmcsa_edge_cases_and_nmfc_tiers(self, monkeypatch):
        from agent.tools import carrier_semantic_search

        with patch("agent.tools.retrieve_carriers_semantic", return_value=["P1", "P2"]):
            assert carrier_semantic_search.invoke({"query": "reefer"}) == "P1\n\n---\n\nP2"
        with patch("agent.tools.retrieve_carriers_semantic", return_value=[]):
            assert "No carrier profiles matched" in carrier_semantic_search.invoke({"query": "none"})

        with patch("agent.tools.query_carriers_sql", return_value="row") as mock_sql:
            res = carrier_sql_query.invoke({"query": "WITH c AS (SELECT * FROM carriers) SELECT * FROM c"})
        assert res == "row"
        assert mock_sql.called

        assert "Error:" in check_fmcsa_authority.invoke({"dot_number": "abc"})
        monkeypatch.setattr(config, "FMCSA_WEB_KEY", None)
        with patch("agent.tools.fetch_carrier_by_dot", return_value=None):
            assert "UNVERIFIED / RECORD NOT FOUND" in check_fmcsa_authority.invoke({"dot_number": "9999999"})

        assert "Standard NMFC Freight Class: 50" in freight_class_calculator.invoke({
            "weight_lbs": 60.0, "length_in": 12.0, "width_in": 12.0, "height_in": 12.0
        })
        assert "Standard NMFC Freight Class: 77.5" in freight_class_calculator.invoke({
            "weight_lbs": 14.0, "length_in": 12.0, "width_in": 12.0, "height_in": 12.0
        })
        assert "Standard NMFC Freight Class: 500" in freight_class_calculator.invoke({
            "weight_lbs": 0.5, "length_in": 12.0, "width_in": 12.0, "height_in": 12.0
        })
        assert "fixed NMFC Class 250 overrides" in freight_class_calculator.invoke({
            "weight_lbs": 20.0, "length_in": 12.0, "width_in": 12.0, "height_in": 12.0,
            "cargo_description": "pallet of plastic cups",
        })

    def test_retriever_missing_db_and_cross_encoder_single_query_fast_path(self, tmp_path, monkeypatch):
        from rag.reranker import _FastCrossEncoderWrapper
        from rag.retriever import fetch_carrier_by_dot, retrieve_carriers_bm25

        monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "absent.db"))
        assert fetch_carrier_by_dot("1234567") is None
        assert retrieve_carriers_bm25("reefer") == []

        wrapper = object.__new__(_FastCrossEncoderWrapper)
        mock_model = MagicMock()
        mock_model.rerank.return_value = [0.4, 0.9]
        wrapper._model = mock_model
        scores = wrapper.predict([["q1", "d1"], ["q1", "d2"]])
        assert scores.tolist() == pytest.approx([0.4, 0.9])
        mock_model.rerank.assert_called_once_with("q1", ["d1", "d2"])

    def test_ingest_chroma_skips_when_count_matches_and_batches_upserts(self, tmp_path, monkeypatch):
        from rag.ingest_chroma import ingest_chroma

        carriers = [
            {
                "carrier_name": f"C{i}", "dot_number": str(1000 + i), "mc_number": str(2000 + i),
                "hq_state": "OH", "service_regions": ["Midwest"], "equipment_types": ["dry van"],
                "cargo_specializations": ["general freight"], "safety_rating": "satisfactory",
                "years_operating": 5, "contact_email": f"c{i}@t.local", "notes": "n",
            }
            for i in range(130)
        ]
        json_file = tmp_path / "carriers.json"
        json_file.write_text(json.dumps(carriers), encoding="utf-8")
        monkeypatch.setattr(config, "CARRIERS_JSON_PATH", str(json_file))
        monkeypatch.setattr(config, "CHROMA_PATH", str(tmp_path / "chroma"))

        mock_col = MagicMock()
        mock_col.count.return_value = 130
        mock_client = MagicMock()
        mock_client.get_collection.return_value = mock_col
        mock_client.get_or_create_collection.return_value = mock_col

        import numpy as np

        mock_embed = MagicMock()
        mock_embed.encode.return_value = np.zeros((130, 2), dtype=np.float32)
        with (
            patch("rag.ingest_chroma.chromadb.PersistentClient", return_value=mock_client),
            patch("rag.ingest_chroma.get_embed_model", return_value=mock_embed),
        ):
            # Idempotent skip path
            ingest_chroma(force=False)
            mock_col.upsert.assert_not_called()

            # Force re-ingest should batch 130 items into 2 upserts (128 + 2)
            ingest_chroma(force=True)
        assert mock_col.upsert.call_count == 2
        assert len(mock_col.upsert.call_args_list[0].kwargs["ids"]) == 128
        assert len(mock_col.upsert.call_args_list[1].kwargs["ids"]) == 2
