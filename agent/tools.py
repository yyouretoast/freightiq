import logging
import math
import os
import re

from ddgs import DDGS
from langchain_core.tools import tool

import config
from rag.retriever import (
    fetch_carrier_by_dot,
    query_carriers_sql,
    retrieve_carriers_semantic,
)
from utils.security import _redact_secrets

logger = logging.getLogger(__name__)

_FREIGHT_EXCEPTIONS = {
    "insulation": 150,
    "bulk mail": 70,
    "raw mail": 70,
    "ping pong balls": 500,
    "plastic cups": 250,
}
_FREIGHT_NEGATIONS = frozenset({"no", "not", "non", "without", "except", "free"})
_EXCEPTION_PATTERNS = tuple(
    (keyword, ex_class, re.compile(rf"\b{re.escape(keyword)}\b"))
    for keyword, ex_class in _FREIGHT_EXCEPTIONS.items()
)
_NON_WORD_RE = re.compile(r"[^\w]")
_AND_SEP_RE = re.compile(r"\s+AND\s+", re.IGNORECASE)
_TRAILING_CLAUSE_RE = re.compile(r"(ORDER\s+BY|GROUP\s+BY|LIMIT)\b", re.IGNORECASE)
_OR_KW_RE = re.compile(r"OR\b", re.IGNORECASE)
_SET_OP_RE = re.compile(r"(UNION|INTERSECT|EXCEPT)\b", re.IGNORECASE)
_PROTECTED_COND_RE = re.compile(
    r"\b(safety_rating|hazardous\s+materials|hazmat|class\s+[389]|spill\s+kits)\b",
    re.IGNORECASE,
)


def _is_protected_condition(cond: str) -> bool:
    return bool(_PROTECTED_COND_RE.search(cond))

@tool
def carrier_semantic_search(query: str) -> str:
    """
    Search the carrier database using natural language and vector similarity.
    Returns the top-k most semantically relevant carrier profiles for the given query.
    """
    results = retrieve_carriers_semantic(query, k=config.SEMANTIC_RETRIEVAL_K)
    return "\n\n---\n\n".join(results) if results else "No carrier profiles matched your semantic query."

def _split_sql_and_conditions(where_clause: str) -> list[str]:
    """
    Splits WHERE clause on top-level 'AND' keywords without splitting inside
    single-quoted string literals, parenthesis-grouped expressions, or
    BETWEEN ... AND ... ranges.
    """
    parts = []
    current = []
    in_quotes = False
    paren_depth = 0
    between_pending = False
    i = 0
    n = len(where_clause)
    while i < n:
        ch = where_clause[i]
        if ch == "'":
            if in_quotes and i + 1 < n and where_clause[i+1] == "'":
                current.append("''")
                i += 2
                continue
            in_quotes = not in_quotes
            current.append(ch)
            i += 1
        elif not in_quotes and ch == '(':
            paren_depth += 1
            current.append(ch)
            i += 1
        elif not in_quotes and ch == ')':
            paren_depth = max(0, paren_depth - 1)
            current.append(ch)
            i += 1
        elif not in_quotes and paren_depth == 0:
            if where_clause[i:i+7].upper() == "BETWEEN" and (i == 0 or not where_clause[i-1].isalnum()) and (i+7 >= n or not where_clause[i+7].isalnum()):
                between_pending = True
                current.append(where_clause[i:i+7])
                i += 7
            else:
                and_match = _AND_SEP_RE.match(where_clause, i)
                if and_match:
                    if between_pending:
                        between_pending = False
                        current.append(where_clause[i:and_match.end()])
                        i = and_match.end()
                    else:
                        part_str = "".join(current).strip()
                        if part_str:
                            parts.append(part_str)
                        current = []
                        i = and_match.end()
                else:
                    current.append(ch)
                    i += 1
        else:
            current.append(ch)
            i += 1
    last_str = "".join(current).strip()
    if last_str:
        parts.append(last_str)
    return parts

def _find_top_level_where(sql: str) -> tuple[int, int]:
    """
    Finds the start and end indices of the top-level 'WHERE' keyword (depth 0, outside quotes).
    Returns (start_idx, end_idx) or (-1, -1) if no top-level WHERE exists.
    """
    in_quotes = False
    paren_depth = 0
    n = len(sql)
    i = 0
    while i < n:
        ch = sql[i]
        if ch == "'":
            if in_quotes and i + 1 < n and sql[i+1] == "'":
                i += 2
                continue
            in_quotes = not in_quotes
            i += 1
        elif not in_quotes and ch == '(':
            paren_depth += 1
            i += 1
        elif not in_quotes and ch == ')':
            paren_depth = max(0, paren_depth - 1)
            i += 1
        elif not in_quotes and paren_depth == 0:
            if sql[i:i+5].upper() == "WHERE" and (i == 0 or not sql[i-1].isalnum()) and (i+5 >= n or not sql[i+5].isalnum()):
                return i, i + 5
            i += 1
        else:
            i += 1
    return -1, -1

def _strip_trailing_sql_clauses(where_clause: str) -> tuple[str, str]:
    """
    Extracts the WHERE clause conditions and trailing clauses (ORDER BY, GROUP BY, LIMIT),
    guaranteeing that keywords inside single-quoted string literals are never matched.
    Returns (clean_where_conditions, trailing_clauses).
    """
    in_quotes = False
    paren_depth = 0
    n = len(where_clause)
    i = 0
    split_pos = n
    trailing = ""
    while i < n:
        ch = where_clause[i]
        if ch == "'":
            if in_quotes and i + 1 < n and where_clause[i+1] == "'":
                i += 2
                continue
            in_quotes = not in_quotes
            i += 1
        elif not in_quotes and ch == '(':
            paren_depth += 1
            i += 1
        elif not in_quotes and ch == ')':
            paren_depth = max(0, paren_depth - 1)
            i += 1
        elif not in_quotes and paren_depth == 0:
            match = _TRAILING_CLAUSE_RE.match(where_clause, i)
            if match and (i == 0 or where_clause[i-1].isspace()):
                split_pos = i
                trailing = where_clause[i:].strip()
                break
            i += 1
        else:
            i += 1
    return where_clause[:split_pos].strip(), trailing

def _strip_sql_comments(sql: str) -> str:
    """Strip SQL `--` and `/* ... */` comments outside single-quoted string literals."""
    out = []
    in_quotes = False
    n = len(sql)
    i = 0
    while i < n:
        ch = sql[i]
        if ch == "'":
            if in_quotes and i + 1 < n and sql[i + 1] == "'":
                out.append("''")
                i += 2
                continue
            in_quotes = not in_quotes
            out.append(ch)
            i += 1
        elif not in_quotes and sql[i:i + 2] == "--":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            if i < n and sql[i] == "\n":
                out.append("\n")
                i += 1
        elif not in_quotes and sql[i:i + 2] == "/*":
            i += 2
            while i < n and sql[i:i + 2] != "*/":
                i += 1
            i = i + 2 if i < n else n
            out.append(" ")
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _has_top_level_or(where_clause: str) -> bool:
    """Return True if an unparenthesized top-level OR exists outside quotes."""
    in_quotes = False
    paren_depth = 0
    n = len(where_clause)
    i = 0
    while i < n:
        ch = where_clause[i]
        if ch == "'":
            if in_quotes and i + 1 < n and where_clause[i + 1] == "'":
                i += 2
                continue
            in_quotes = not in_quotes
            i += 1
        elif not in_quotes and ch == "(":
            paren_depth += 1
            i += 1
        elif not in_quotes and ch == ")":
            paren_depth = max(0, paren_depth - 1)
            i += 1
        elif not in_quotes and paren_depth == 0:
            if (
                _OR_KW_RE.match(where_clause, i)
                and (i == 0 or not where_clause[i - 1].isalnum())
            ):
                return True
            i += 1
        else:
            i += 1
    return False


def _has_top_level_set_operator(sql: str) -> bool:
    """Return True if a top-level UNION, INTERSECT, or EXCEPT exists outside quotes, comments, and parens."""
    cleaned = _strip_sql_comments(sql)
    in_quote = None
    paren_depth = 0
    n = len(cleaned)
    i = 0
    while i < n:
        ch = cleaned[i]
        if in_quote is not None:
            if ch == in_quote:
                if i + 1 < n and cleaned[i + 1] == in_quote:
                    i += 2
                    continue
                in_quote = None
            i += 1
        elif ch in ("'", '"'):
            in_quote = ch
            i += 1
        elif ch == "(":
            paren_depth += 1
            i += 1
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
            i += 1
        elif paren_depth == 0:
            if (
                _SET_OP_RE.match(cleaned, i)
                and (i == 0 or not (cleaned[i - 1].isalnum() or cleaned[i - 1] == "_"))
            ):
                return True
            i += 1
        else:
            i += 1
    return False


@tool
def carrier_sql_query(query: str) -> str:
    """
    Execute a read-only SQL SELECT query on the 'carriers' table.
    
    Columns:
    - id (INTEGER)
    - carrier_name (TEXT)
    - dot_number (TEXT)
    - mc_number (TEXT)
    - hq_state (TEXT) — use exact match: hq_state = 'OH'
    - service_regions (TEXT — JSON array, e.g. '["Midwest", "Southwest"]')
    - equipment_types (TEXT — JSON array, e.g. '["dry van", "flatbed"]')
    - cargo_specializations (TEXT — JSON array, e.g. '["hazardous materials"]')
    - safety_rating (TEXT — 'satisfactory', 'conditional', or 'unsatisfactory')
    - years_operating (INTEGER)
    - contact_email (TEXT)
    - notes (TEXT)
    
    For JSON array columns use json_each() for exact matching, or LIKE for partial:
    - Exact:   EXISTS (SELECT 1 FROM json_each(service_regions) WHERE value = 'Midwest')
    - Partial: service_regions LIKE '%Midwest%'
    
    Examples:
    - SELECT * FROM carriers WHERE hq_state = 'OH' AND safety_rating = 'satisfactory'
    - SELECT * FROM carriers WHERE EXISTS (SELECT 1 FROM json_each(service_regions) WHERE value = 'Midwest') AND EXISTS (SELECT 1 FROM json_each(equipment_types) WHERE value = 'flatbed') AND EXISTS (SELECT 1 FROM json_each(cargo_specializations) WHERE value = 'hazardous materials')
    - SELECT * FROM carriers WHERE hq_state = 'FL' AND EXISTS (SELECT 1 FROM json_each(cargo_specializations) WHERE value = 'fresh produce')
    """
    # Security: Only allow SELECT and WITH queries, reject anything else
    # Strip single-line and multi-line SQL comments (outside quotes) before AST check and wrapping
    clean = _strip_sql_comments(query).strip().rstrip(";").strip()
    upper_clean = clean.upper()
    if not upper_clean.startswith(("SELECT", "WITH")):
        return "Error: Only SELECT queries are permitted on the carriers database."
    
    # Enforce an upper bound of 25 rows via subquery wrapping
    # Guarantees limit enforcement regardless of inner clauses, aliases, or string content
    wrapped_query = f"SELECT * FROM ({clean}) AS _bounded_carriers LIMIT 25"  # noqa: S608 — validated SELECT/WITH, executed via ?mode=ro + SQLite authorizer

    res = query_carriers_sql(wrapped_query)
    if res == "No matching records found in the SQL database.":
        # Check if query had multiple AND clauses in top-level WHERE (skip compound queries)
        w_start, w_end = (-1, -1) if _has_top_level_set_operator(clean) else _find_top_level_where(clean)
        if w_start >= 0:
            where_clause = clean[w_end:].strip()
            where_conditions, trailing = _strip_trailing_sql_clauses(where_clause)
            if not _has_top_level_or(where_conditions):
                and_parts = _split_sql_and_conditions(where_conditions)

                # Safety and compliance constraints must NEVER be dropped during zero-row relaxation
                relaxable_indices = [i for i, p in enumerate(and_parts) if not _is_protected_condition(p)]

                if len(relaxable_indices) >= 1 and len(and_parts) > 1:
                    # Drop the last non-compliance condition while strictly preserving safety/hazmat constraints
                    drop_idx = relaxable_indices[-1]
                    dropped_part = and_parts[drop_idx]
                    kept_parts = [p for i, p in enumerate(and_parts) if i != drop_idx]
                    relaxed_where = " AND ".join(kept_parts)
                    prefix = clean[:w_start].strip()
                    suffix = f" {trailing}" if trailing else ""
                    relaxed_sql = f"{prefix} WHERE {relaxed_where}{suffix}"
                    relaxed_wrapped = f"SELECT * FROM ({relaxed_sql}) AS _bounded_carriers LIMIT 5"  # noqa: S608 — validated SELECT/WITH, executed via ?mode=ro + SQLite authorizer
                    relaxed_res = query_carriers_sql(relaxed_wrapped)
                    if relaxed_res and not relaxed_res.startswith("No matching") and not relaxed_res.startswith("SQLite Error"):
                        return (
                            "Notice: 0 carriers matched all strict query constraints.\n"
                            f"Relaxed partial search (omitting non-compliance constraint '{dropped_part.strip()}'):\n\n{relaxed_res}\n\n"
                            "Note: These relaxed results do not satisfy the omitted constraint. You may also invoke carrier_semantic_search for broader similarity."
                        )
        return (
            "No matching records found in the SQL database. 0 rows returned."
        )
    return res


@tool
def web_search(query: str) -> str:
    """
    Query the web for current freight rates, market trends, external carrier news, 
    and real-time logistics or shipping industry data.
    """
    # Try Tavily Search first if API key is present
    if getattr(config, "TAVILY_API_KEY", None):
        try:
            from tavily import TavilyClient
            tavily = TavilyClient(api_key=config.TAVILY_API_KEY)
            response = tavily.search(query=query, max_results=3, search_depth="basic", timeout=10)
            tavily_results = response.get("results", [])
            if tavily_results:
                formatted = []
                for r in tavily_results:
                    title = r.get("title", "")
                    url = r.get("url", "")
                    content = r.get("content", "")
                    formatted.append(f"Title: {title}\nLink: {url}\nContent: {content}".strip())
                return "\n\n".join(formatted)
        except Exception as e:
            logger.warning(f"Tavily search failed ({e}), falling back to DDGS.")

    try:
        results = []
        with DDGS(timeout=10) as ddgs:
            try:
                results = list(ddgs.text(query, max_results=3))
            except Exception as e:
                logger.debug(f"DDGS text search failed, falling back to news: {e}")
            if not results:
                results = list(ddgs.news(query, max_results=3))
        if not results:
            return "No web search results found for this query."
        formatted = []
        for r in results:
            title = r.get("title", "")
            url = r.get("href") or r.get("url") or ""
            body = r.get("body") or r.get("snippet") or ""
            source = r.get("source") or ""
            prefix = f"Source: {source}\n" if source else ""
            formatted.append(f"{prefix}Title: {title}\nLink: {url}\nContent: {body}".strip())
        return "\n\n".join(formatted)
    except Exception as e:
        logger.error(f"Web search error: {e}")
        return "Error: Web search temporarily unavailable due to upstream network limits."

@tool
def freight_class_calculator(weight_lbs: float, length_in: float, width_in: float, height_in: float, cargo_description: str = "") -> str:
    """
    Calculate the NMFC freight class based on shipment weight in pounds, dimensions in inches, and optional cargo description.
    Maps density (lbs/cubic foot) to standard NMFC class, or resolves fixed class exceptions (e.g. insulation).
    """
    for val in (weight_lbs, length_in, width_in, height_in):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
            return "Error: All inputs (weight, length, width, height) must be positive, finite numerical values greater than zero."
        
    cubic_inches = length_in * width_in * height_in
    cubic_feet = cubic_inches / 1728.0
    if not math.isfinite(cubic_feet) or cubic_feet <= 0:
        return "Error: Computed shipment volume must be a positive, finite numerical value."
    density = weight_lbs / cubic_feet
    if not math.isfinite(density) or density <= 0:
        return "Error: Computed shipment density must be a positive, finite numerical value."
    
    applied_exception = None
    if cargo_description:
        desc_lower = cargo_description.lower()
        for keyword, ex_class, pattern in _EXCEPTION_PATTERNS:
            for m in pattern.finditer(desc_lower):
                preceding = desc_lower[:m.start()].rstrip()
                preceding_words = [_NON_WORD_RE.sub("", w) for w in preceding.split()]
                recent_words = set(preceding_words[-3:]) if preceding_words else set()
                if not (recent_words & _FREIGHT_NEGATIONS):
                    applied_exception = (keyword, ex_class)
                    break
            if applied_exception:
                break
    
    if density >= 50:
        freight_class = 50
    elif density >= 35:
        freight_class = 55
    elif density >= 30:
        freight_class = 60
    elif density >= 22.5:
        freight_class = 65
    elif density >= 15:
        freight_class = 70
    elif density >= 13.5:
        freight_class = 77.5
    elif density >= 12:
        freight_class = 85
    elif density >= 10.5:
        freight_class = 92.5
    elif density >= 9:
        freight_class = 100
    elif density >= 8:
        freight_class = 110
    elif density >= 7:
        freight_class = 125
    elif density >= 6:
        freight_class = 150
    elif density >= 5:
        freight_class = 175
    elif density >= 4:
        freight_class = 200
    elif density >= 3:
        freight_class = 250
    elif density >= 2:
        freight_class = 300
    elif density >= 1:
        freight_class = 400
    else:
        freight_class = 500
        
    if applied_exception:
        keyword, ex_class = applied_exception
        return (
            f"Shipment Dimensions: {length_in}x{width_in}x{height_in} inches\n"
            f"Volume: {cubic_feet:.2f} cubic feet\n"
            f"Weight: {weight_lbs} lbs\n"
            f"Calculated Density: {density:.2f} lb/ft³\n"
            f"Density-Based NMFC Class (pre-exception): {freight_class}\n"
            f"LTL EXCEPTION RULE APPLIED: Cargo contains '{keyword}' — fixed NMFC Class {ex_class} overrides density calculation."
        )

    return (
        f"Shipment Dimensions: {length_in}x{width_in}x{height_in} inches\n"
        f"Volume: {cubic_feet:.2f} cubic feet\n"
        f"Weight: {weight_lbs} lbs\n"
        f"Calculated Density: {density:.2f} lb/ft³\n"
        f"Standard NMFC Freight Class: {freight_class}"
    )

@tool
def check_fmcsa_authority(dot_number: str) -> str:
    """
    Verify carrier USDOT safety compliance, operating authority (Active/Revoked), 
    and registration status via FMCSA QCMobile API with internal database fallback.
    """
    clean_dot = "".join(filter(str.isdigit, str(dot_number)))
    if not clean_dot:
        return "Error: Please provide a valid USDOT number containing digits."

    # 1. Query structured carrier record directly from SQLite (prevents text-dump regex injection)
    local_row = fetch_carrier_by_dot(clean_dot)

    # 2. Attempt live query to public FMCSA QCMobile endpoint if key is provided
    fmcsa_key = getattr(config, "FMCSA_WEB_KEY", None) or os.getenv("FMCSA_WEB_KEY")
    if fmcsa_key:
        try:
            import json
            import urllib.request
            url = f"https://mobile.fmcsa.dot.gov/qc/services/carriers/{clean_dot}?webKey={fmcsa_key}"
            if not url.startswith("https://"):
                raise ValueError("FMCSA endpoint must use HTTPS.")
            req = urllib.request.Request(url, headers={"User-Agent": "FreightIQ/1.0", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=3.0) as resp:  # noqa: S310 — scheme explicitly restricted to https:// above
                data = json.loads(resp.read().decode("utf-8"))
                carrier_data = data.get("content", {}).get("carrier", {})
                if carrier_data:
                    legal_name = carrier_data.get("legalName", "N/A")
                    status = carrier_data.get("statusCode", "")
                    status_str = "ACTIVE (Authorized for Property & Interstate Operations)" if status == "A" else "INACTIVE / SUSPENDED / REVOKED"
                    safety = carrier_data.get("safetyRating") or "Not Rated / Unrated"

                    if status != "A":
                        verif_status = "FAIL — DO NOT DISPATCH (Operating authority is INACTIVE or REVOKED)"
                    elif safety.lower() == "unsatisfactory":
                        verif_status = "FAIL — DO NOT DISPATCH (Federal Safety Audit: Unsatisfactory Compliance)"
                    elif safety.lower() == "conditional":
                        verif_status = "WARNING — Supervisory Review Required (Federal Safety Audit: Conditional Compliance)"
                    else:
                        verif_status = "PASS (Active Operating Authority Verified)"

                    name_discrepancy = ""
                    if local_row and local_row["carrier_name"].lower() not in legal_name.lower():
                        name_discrepancy = f"\nNotice: Local registry name ('{local_row['carrier_name']}') differs from federal registration ('{legal_name}'). Simulated demonstration IDs may collide with active motor carriers."

                    return (
                        f"=== FMCSA QCMOBILE VERIFICATION FOR USDOT #{clean_dot} ===\n"
                        f"Legal Entity Name: {legal_name}\n"
                        f"Operating Authority Status: {status_str}\n"
                        f"Federal Safety Rating: {safety}\n"
                        f"BIPD & Cargo Insurance: Basic endpoint does not provide policy limits. Verify BMC-91X filing directly on SAFER.\n"
                        f"FreightIQ Verification: {verif_status}{name_discrepancy}"
                    )
        except Exception as e:
            safe_err = _redact_secrets(str(e), [fmcsa_key])
            logger.debug(f"Live FMCSA request fallback: {safe_err}")

    # 3. Fallback to local verified database record
    if local_row:
        carrier_name = local_row["carrier_name"]
        mc_number = local_row["mc_number"]
        hq_state = local_row["hq_state"]
        years_operating = local_row["years_operating"]
        safety_rating = str(local_row["safety_rating"]).lower().strip()

        if safety_rating == "unsatisfactory":
            audit_str = "Unsatisfactory Compliance (CRITICAL VIOLATIONS DETECTED)"
            verif_status = "FAIL — DO NOT DISPATCH (Carrier has an Unsatisfactory Federal Safety Rating)"
        elif safety_rating == "conditional":
            audit_str = "Conditional Compliance (DEFICIENCIES NOTED)"
            verif_status = "WARNING — Supervisory Review Required (Conditional Safety Rating)"
        elif safety_rating == "satisfactory":
            audit_str = "Satisfactory Compliance"
            verif_status = "PASS (Simulated Registry: Satisfactory Safety Rating)"
        else:
            audit_str = "Unrated / Record Pending"
            verif_status = "CONDITIONAL (Verify active certificate directly on SAFER)"

        return (
            f"=== FMCSA REGISTRY RECORD FOR USDOT #{clean_dot} (DEMONSTRATION REGISTRY FALLBACK) ===\n"
            f"Carrier Registry Profile:\n"
            f"Carrier Name: {carrier_name}\n"
            f"MC Number: {mc_number}\n"
            f"HQ State: {hq_state}\n"
            f"Years Operating: {years_operating}\n"
            f"Safety Rating: {safety_rating}\n"
            f"Operating Authority Status: Profile verified in internal demonstration registry. Real-time federal authority filings must be verified directly on SAFER (safer.fmcsa.dot.gov).\n"
            f"Federal Safety Audit: {audit_str}\n"
            f"BIPD Insurance Status: Insurance limits are not stored in the local registry database. Active BMC-91X filing verification on SAFER is required prior to dispatch.\n"
            f"Environment Note: Simulated demonstration carrier record. Live production verification requires external FMCSA credentials.\n"
            f"FreightIQ Verification: {verif_status}"
        )
    return (
        f"=== FMCSA VERIFICATION FOR USDOT #{clean_dot} ===\n"
        f"Verification Status: UNVERIFIED / RECORD NOT FOUND\n"
        f"Details: USDOT #{clean_dot} was not found in local verified carrier records, "
        f"and the external FMCSA registry service is currently unreachable.\n"
        f"FreightIQ Verification: UNVERIFIED (Verify operating authority directly on safer.fmcsa.dot.gov before dispatch)"
    )

tools = [carrier_semantic_search, carrier_sql_query, web_search, freight_class_calculator, check_fmcsa_authority]
