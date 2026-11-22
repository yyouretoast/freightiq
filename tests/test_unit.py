"""Fast, offline unit tests for FreightIQ guardrails, SQL parsing, and retrieval helpers."""

import json
import sys
from unittest.mock import MagicMock, patch

import pytest
from groq import RateLimitError
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

try:
    import ddgs  # noqa: F401
except ImportError:
    sys.modules.setdefault("ddgs", MagicMock())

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
    _split_sql_and_conditions,
    _strip_sql_comments,
    _strip_trailing_sql_clauses,
    carrier_sql_query,
    check_fmcsa_authority,
    freight_class_calculator,
)
from rag.retriever import reciprocal_rank_fusion, sanitize_fts5_query
from rag.utils import load_feedback, save_feedback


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


class TestSessionCacheAndFailover:
    def test_session_cache_hashes_keys_and_enforces_maxsize_and_ttl(self, monkeypatch):
        reset_active_models()
        monkeypatch.setattr(agent_nodes, "SESSION_CACHE_MAXSIZE", 2)
        monkeypatch.setattr(agent_nodes, "SESSION_CACHE_TTL_SECONDS", 10.0)

        now = [1000.0]
        monkeypatch.setattr(agent_nodes.time, "time", lambda: now[0])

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
        fb_file = tmp_path / "feedback.json"
        legacy = [{"timestamp": "2026-01-01T00:00:00Z", "query": "q0", "response": "r0", "feedback": "up"}]
        fb_file.write_text(json.dumps(legacy), encoding="utf-8")

        save_feedback("q1", "r1", "down", filepath=str(fb_file))
        records = load_feedback(filepath=str(fb_file))

        assert len(records) == 2
        assert records[0]["query"] == "q0"
        assert records[1]["query"] == "q1"
        assert records[1]["feedback"] == "down"
        # Verify file was migrated to JSONL (each line is a standalone JSON object)
        lines = fb_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        assert all(line.startswith("{") for line in lines)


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
        with sqlite3.connect(str(db_file)) as conn:
            conn.execute("UPDATE carriers SET notes = 'Cryogenic liquid nitrogen specialist' WHERE dot_number = '3333333'")
        assert len(retrieve_carriers_bm25("Cryogenic")) == 1
        assert len(retrieve_carriers_bm25("Moffett")) == 0

        with sqlite3.connect(str(db_file)) as conn:
            conn.execute("DELETE FROM carriers WHERE dot_number = '3333333'")
        assert len(retrieve_carriers_bm25("Cryogenic")) == 0


class TestCrossEncoderFallback:
    def test_cross_encoder_failure_caches_flag_and_falls_back_to_cosine(self, monkeypatch):
        import numpy as np

        from rag import reranker

        monkeypatch.setattr(reranker, "_CROSS_ENCODER", None)
        monkeypatch.setattr(reranker, "_CROSS_ENCODER_FAILED", False)

        mock_embed = MagicMock()
        mock_embed.encode.return_value = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)

        with (
            patch.object(reranker, "_FastCrossEncoderWrapper", side_effect=RuntimeError("onnx load failed")) as mock_ce,
            patch("rag.reranker.get_embed_model", return_value=mock_embed),
        ):
            ranked = reranker.rerank_documents(
                query="target",
                documents=["doc low", "doc high"],
                metadatas=[{"id": 1}, {"id": 2}],
                top_k=2,
                query_embedding=np.array([1.0, 0.0], dtype=np.float32),
            )
            # Second lookup must short-circuit via _CROSS_ENCODER_FAILED without retrying constructor
            assert reranker.get_cross_encoder() is None
            assert mock_ce.call_count == 1

        assert reranker._CROSS_ENCODER_FAILED is True
        assert ranked[0]["document"] == "doc high"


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

        with patch("agent.nodes.create_model_instance", side_effect=lambda **kw: (MagicMock(), MagicMock())) as mock_create:
            get_active_models()
            switch_to_sibling("qwen/qwen3.8-27b")
            assert mock_create.call_count == 2

            # Advance past FAILOVER_COOLDOWN_SECONDS (300s) -> restores primary model
            now[0] += agent_nodes.FAILOVER_COOLDOWN_SECONDS + 5.0
            get_active_models()
            assert mock_create.call_count == 3
            assert mock_create.call_args_list[-1].kwargs["model_name"] == "qwen/qwen3.8-27b"

        reset_active_models()
