"""
PhD Research Assistant — FastAPI Backend
Uses Semantic Scholar API for paper search and Claude for AI-powered summaries and reports.
Persists all requests to SQLite with token tracking.
"""

import os
import re
import math
import json
import asyncio
import sqlite3
import hashlib
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Any, Optional

import httpx
import anthropic
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(title="PhD Research Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Fail fast if no API key
if not os.environ.get("ANTHROPIC_API_KEY"):
    import sys
    print("ERROR: ANTHROPIC_API_KEY environment variable is not set.", file=sys.stderr)
    print("       Export it before starting: export ANTHROPIC_API_KEY=sk-ant-...", file=sys.stderr)
    sys.exit(1)

# ---------------------------------------------------------------------------
# Configuration via environment variables
# ---------------------------------------------------------------------------
APP_SUBTITLE = os.environ.get("APP_SUBTITLE", "powered by Claude")
DB_PATH      = os.path.join(os.path.dirname(__file__), "requests.db")

# ---------------------------------------------------------------------------
# SQLite — persistence
# ---------------------------------------------------------------------------
def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS requests (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                query         TEXT    NOT NULL,
                action        TEXT    NOT NULL,      -- 'search' | 'summarize' | 'report'
                timestamp     TEXT    NOT NULL,
                input_tokens  INTEGER DEFAULT 0,
                output_tokens INTEGER DEFAULT 0,
                n_papers      INTEGER DEFAULT 0
            )
        """)
        conn.commit()


def _log_request(query: str, action: str,
                 input_tokens: int = 0, output_tokens: int = 0,
                 n_papers: int = 0) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """INSERT INTO requests
               (query, action, timestamp, input_tokens, output_tokens, n_papers)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (query.strip(), action, ts, input_tokens, output_tokens, n_papers),
        )
        conn.commit()


async def log_request(query: str, action: str,
                      input_tokens: int = 0, output_tokens: int = 0,
                      n_papers: int = 0) -> None:
    """Non-blocking wrapper — runs SQLite write on a thread."""
    await asyncio.to_thread(
        _log_request, query, action, input_tokens, output_tokens, n_papers
    )


init_db()

# ---------------------------------------------------------------------------
# Conference/Venue Rankings  (CORE 2023 approximation)
# ---------------------------------------------------------------------------
VENUE_RANKINGS: Dict[str, List[str]] = {
    "A*": [
        "neurips", "nips", "icml", "iclr", "cvpr", "iccv", "acl", "emnlp",
        "sigmod", "vldb", "icde",
        "osdi", "sosp", "nsdi", "usenix atc", "fast", "asplos",
        "stoc", "focs", "soda",
        "sigcomm", "mobicom", "infocom",
        "pldi", "popl", "icse", "fse",
        "ccs", "ndss", "usenix security", "ieee s&p",
        "chi", "uist",
        "sc supercomputing", "isca", "micro", "hpca",
        "sigir", "www", "kdd",
        "aaai", "ijcai", "ppopp",
    ],
    "A": [
        "eccv", "bmvc",
        "naacl", "aistats", "uai",
        "icra", "iros", "rss", "corl",
        "eurosys", "middleware", "conext", "ipdps",
        "interspeech", "icassp",
        "sensys", "ipsn",
        "colt", "spaa",
        "ase", "saner", "msr", "icpc", "wcre", "icsme",
        "dsn", "srds", "issre",
        "edbt",
        "ecmlpkdd", "ecml", "pkdd",
        "mm", "acm mm",
    ],
    "B": [
        "wsdm", "pakdd", "coling", "eacl", "ecir", "cikm", "icdm", "sdm",
        "icdcs", "bigdata", "ccgrid", "hpdc", "cloud", "dexa", "dasfaa",
    ],
    "C": [
        "nca", "iscc", "closer", "informatica",
    ],
}

JOURNAL_KEYWORDS = [
    "journal", "transactions", "letters", "nature", "science", "plos",
    "magazine", "review", "frontiers", "peerj", "ieee access",
    "communications", "acm computing surveys", "pattern recognition",
    "neural networks", "information sciences", "expert systems",
]


def get_conference_rank(venue: str) -> str:
    if not venue:
        return "Unknown"
    vl = venue.lower()
    for rank, venues in VENUE_RANKINGS.items():
        if any(v in vl for v in venues):
            return rank
    if any(w in vl for w in JOURNAL_KEYWORDS):
        return "Journal"
    return "Unranked"


# ---------------------------------------------------------------------------
# Semantic Scoring (TF-IDF cosine similarity, title-weighted)
# ---------------------------------------------------------------------------
_STOP_WORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "not", "no", "this", "that", "these",
    "those", "it", "we", "they", "he", "she", "you", "i", "as", "from",
    "which", "who", "what", "when", "where", "how", "all", "any", "our",
    "their", "its", "about", "than", "into", "through", "during", "before",
    "after", "between", "over", "each", "more", "most", "also", "very",
    "just", "such", "use", "using", "used", "paper", "proposed", "present",
    "results", "show", "based", "new", "approach", "method", "methods",
    "system", "model", "data", "information", "different", "two", "one",
    "three", "first", "second", "third", "study", "work", "both", "then",
    "thus", "here", "there", "while", "however", "whereas", "whether",
    "therefore", "moreover", "furthermore", "additionally",
}


def _tokenize(text: str) -> Counter:
    tokens = re.findall(r"\b[a-z][a-z0-9]*\b", text.lower())
    return Counter(t for t in tokens if t not in _STOP_WORDS and len(t) > 2)


def compute_raw_score(query: str, title: str, abstract: str) -> float:
    q_vec = _tokenize(query)
    if not q_vec:
        return 0.5
    doc: Counter = Counter()
    for term, cnt in _tokenize(title).items():
        doc[term] += cnt * 5
    for term, cnt in _tokenize(abstract or "").items():
        doc[term] += cnt
    if not doc:
        return 0.0
    common = set(q_vec) & set(doc)
    if not common:
        return 0.0
    dot   = sum(q_vec[t] * doc[t] for t in common)
    q_mag = math.sqrt(sum(v ** 2 for v in q_vec.values()))
    d_mag = math.sqrt(sum(v ** 2 for v in doc.values()))
    return 0.0 if (q_mag == 0 or d_mag == 0) else dot / (q_mag * d_mag)


def normalize_scores(papers: List[Dict]) -> None:
    if not papers:
        return
    scores = [p["score"] for p in papers]
    lo, hi = min(scores), max(scores)
    if hi <= lo:
        for p in papers:
            p["score"] = 1.0 if hi > 0 else 0.0
    else:
        for p in papers:
            p["score"] = round((p["score"] - lo) / (hi - lo), 3)


# ---------------------------------------------------------------------------
# Pydantic request models
# ---------------------------------------------------------------------------
class SearchRequest(BaseModel):
    query: str
    n_papers: int = 20
    year_start: int = 2015
    year_end: int = 2025
    min_citations: int = 0
    conference_ranks: List[str] = ["A*", "A", "B", "C", "Journal", "Unranked", "Unknown"]


class SummarizeRequest(BaseModel):
    title: str
    abstract: str
    query: str


class ReportRequest(BaseModel):
    query: str
    papers: List[Dict[str, Any]]


# ---------------------------------------------------------------------------
# In-memory result cache (TTL = 5 min)
# ---------------------------------------------------------------------------
_CACHE: Dict[str, tuple] = {}   # key → (expires_at: datetime, data: List[Dict])
_CACHE_TTL_S = 300              # 5 minutes


def _cache_key(query: str, year_start: int, year_end: int, limit: int) -> str:
    raw = f"{query.lower().strip()}|{year_start}|{year_end}|{limit}"
    return hashlib.md5(raw.encode()).hexdigest()


def _cache_get(key: str) -> Optional[List[Dict]]:
    entry = _CACHE.get(key)
    if entry and datetime.now() < entry[0]:
        return entry[1]
    _CACHE.pop(key, None)
    return None


def _cache_set(key: str, data: List[Dict]) -> None:
    _CACHE[key] = (datetime.now() + timedelta(seconds=_CACHE_TTL_S), data)


# ---------------------------------------------------------------------------
# Semantic Scholar API
# ---------------------------------------------------------------------------
SS_BASE    = "https://api.semanticscholar.org/graph/v1/paper/search"
SS_FIELDS  = (
    "title,abstract,year,citationCount,venue,authors,"
    "externalIds,openAccessPdf,fieldsOfStudy,publicationDate"
)
SS_API_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "")


async def _fetch_from_semantic_scholar(
    query: str, year_start: int, year_end: int, limit: int
) -> Optional[List[Dict]]:
    """
    Try Semantic Scholar. Returns None on rate-limit (caller should fallback).
    Raises HTTPException on other errors.
    """
    params: Dict[str, Any] = {
        "query":  query,
        "fields": SS_FIELDS,
        "limit":  min(limit, 100),
        "offset": 0,
        "year":   f"{year_start}-{year_end}",
    }
    headers: Dict[str, str] = {
        "User-Agent": "PhDResearchAssistant/2.0 (educational, non-commercial)"
    }
    if SS_API_KEY:
        headers["x-api-key"] = SS_API_KEY

    async with httpx.AsyncClient(timeout=30.0) as client:
        for attempt in range(3):
            resp = await client.get(SS_BASE, params=params, headers=headers)

            if resp.status_code == 200:
                return resp.json().get("data", [])

            if resp.status_code == 429:
                # Respect Retry-After if present, else exponential back-off
                retry_after = resp.headers.get("Retry-After")
                wait = float(retry_after) if retry_after else (2 ** attempt) * 2
                wait = min(wait, 10)  # cap at 10 s per attempt
                await asyncio.sleep(wait)
                continue

            raise HTTPException(
                status_code=resp.status_code,
                detail=f"Semantic Scholar error {resp.status_code}: {resp.text[:300]}",
            )

    return None   # all retries exhausted → signal caller to use fallback


# ---------------------------------------------------------------------------
# arXiv API fallback
# ---------------------------------------------------------------------------
ARXIV_BASE = "https://export.arxiv.org/api/query"
ARXIV_NS   = {
    "atom":   "http://www.w3.org/2005/Atom",
    "arxiv":  "http://arxiv.org/schemas/atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
}


async def _fetch_from_arxiv(
    query: str, year_start: int, year_end: int, limit: int
) -> List[Dict]:
    """
    Fallback to arXiv API (free, no key needed, generous limits).
    Returns papers in the same shape as Semantic Scholar results.
    """
    params: Dict[str, Any] = {
        "search_query": f"all:{query}",
        "start":        0,
        "max_results":  min(limit, 100),
        "sortBy":       "relevance",
        "sortOrder":    "descending",
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(ARXIV_BASE, params=params)
        if resp.status_code != 200:
            return []

    try:
        root = ET.fromstring(resp.text)
    except ET.ParseError:
        return []

    papers: List[Dict] = []
    for entry in root.findall("atom:entry", ARXIV_NS):
        raw_title = entry.findtext("atom:title",   "", ARXIV_NS) or ""
        abstract  = entry.findtext("atom:summary", "", ARXIV_NS) or ""
        published = entry.findtext("atom:published", "", ARXIV_NS)[:4]
        id_url    = entry.findtext("atom:id", "", ARXIV_NS) or ""
        arxiv_id  = id_url.split("/abs/")[-1].split("v")[0]

        # Apply year filter
        try:
            year = int(published)
            if not (year_start <= year <= year_end):
                continue
        except ValueError:
            year = ""

        authors = [
            a.findtext("atom:name", "", ARXIV_NS) or ""
            for a in entry.findall("atom:author", ARXIV_NS)
        ]
        categories = [
            c.get("term", "") for c in entry.findall("atom:category", ARXIV_NS)
        ]

        papers.append({
            "paperId":       arxiv_id,
            "title":         raw_title.strip().replace("\n", " "),
            "abstract":      abstract.strip(),
            "year":          year,
            "citationCount": 0,           # arXiv has no citation count
            "venue":         "arXiv",
            "authors":       [{"name": a} for a in authors],
            "externalIds":   {"ArXiv": arxiv_id},
            "openAccessPdf": {"url": f"https://arxiv.org/pdf/{arxiv_id}"},
            "fieldsOfStudy": categories[:3],
        })

    return papers


# ---------------------------------------------------------------------------
# Unified fetch: Semantic Scholar → arXiv fallback → cache
# ---------------------------------------------------------------------------
async def _fetch_papers(query: str, year_start: int, year_end: int, limit: int) -> List[Dict]:
    """
    1. Check in-memory cache.
    2. Try Semantic Scholar (with API key if configured).
    3. On rate-limit → fall back to arXiv automatically.
    4. Cache the result.
    """
    key     = _cache_key(query, year_start, year_end, limit)
    cached  = _cache_get(key)
    if cached is not None:
        return cached

    # Try Semantic Scholar
    data = await _fetch_from_semantic_scholar(query, year_start, year_end, limit)
    source = "semantic_scholar"

    if data is None:
        # Rate-limited after all retries → fall back to arXiv
        data   = await _fetch_from_arxiv(query, year_start, year_end, limit)
        source = "arxiv"

    _cache_set(key, data)
    # Attach source tag so the frontend can show a notice
    for p in data:
        p["_source"] = source

    return data


# ---------------------------------------------------------------------------
# Routes — config
# ---------------------------------------------------------------------------
@app.get("/api/config")
def get_config():
    """Expose server-side config (subtitle, …) to the frontend."""
    return {"subtitle": APP_SUBTITLE}


# ---------------------------------------------------------------------------
# Routes — search
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def index():
    path = os.path.join(os.path.dirname(__file__), "index.html")
    with open(path, encoding="utf-8") as f:
        return f.read()


@app.post("/api/search")
async def search_papers(req: SearchRequest):
    raw = await _fetch_papers(
        req.query, req.year_start, req.year_end,
        limit=min(req.n_papers * 5, 100),
    )

    processed: List[Dict] = []
    for p in raw:
        citations = p.get("citationCount") or 0
        if citations < req.min_citations:
            continue
        venue = (p.get("venue") or "").strip()
        rank  = get_conference_rank(venue)
        if req.conference_ranks and rank not in req.conference_ranks:
            continue

        title    = p.get("title") or ""
        abstract = p.get("abstract") or ""
        score    = compute_raw_score(req.query, title, abstract)

        authors  = [a.get("name", "") for a in (p.get("authors") or [])[:6]]
        ext      = p.get("externalIds") or {}
        oa       = p.get("openAccessPdf") or {}

        processed.append({
            "id":        p.get("paperId", ""),
            "title":     title,
            "abstract":  abstract,
            "year":      p.get("year") or "",
            "venue":     venue,
            "rank":      rank,
            "citations": citations,
            "authors":   authors,
            "doi":       ext.get("DOI", ""),
            "arxiv_id":  ext.get("ArXiv", ""),
            "pdf_url":   oa.get("url", ""),
            "fields":    p.get("fieldsOfStudy") or [],
            "score":     score,
            "summary":   None,
        })

    normalize_scores(processed)
    processed.sort(key=lambda x: x["score"], reverse=True)
    result = processed[: req.n_papers]

    # Identify which source was actually used (SS or arXiv fallback)
    source = result[0].get("_source", "semantic_scholar") if result else "semantic_scholar"
    for p in result:
        p.pop("_source", None)   # clean internal tag before sending to client

    await log_request(req.query, "search", n_papers=len(result))

    return {"papers": result, "total": len(processed), "source": source}


# ---------------------------------------------------------------------------
# Routes — summarize (streaming)
# ---------------------------------------------------------------------------
@app.post("/api/summarize")
async def summarize_paper(req: SummarizeRequest):

    async def _stream():
        ai     = anthropic.AsyncAnthropic()
        prompt = (
            f'You are assisting a PhD student researching: **"{req.query}"**\n\n'
            f"**Paper title:** {req.title}\n\n"
            f"**Abstract:**\n{req.abstract or 'No abstract available.'}\n\n"
            "Provide a concise structured analysis in markdown:\n\n"
            "**Methodology** — What research methods or techniques does this paper use?\n\n"
            "**Approach & Contributions** — Key algorithmic, theoretical, or empirical contributions?\n\n"
            "**Tools & Datasets** — Frameworks, libraries, benchmarks, or datasets used?\n\n"
            "**Key Findings** — Main results and novel claims?\n\n"
            f'**Relevance to "{req.query}"** — How does this work relate to the research topic?\n\n'
            "Keep each section to 2–3 sharp sentences. Be direct and analytical."
        )

        input_tokens = output_tokens = 0
        async with ai.messages.stream(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            async for text in stream.text_stream:
                yield f"data: {json.dumps({'text': text})}\n\n"

            # Capture usage after stream completes
            final = await stream.get_final_message()
            if final and final.usage:
                input_tokens  = final.usage.input_tokens
                output_tokens = final.usage.output_tokens

        # Persist + notify frontend of token usage
        await log_request(req.query, "summarize", input_tokens, output_tokens)
        yield f"data: {json.dumps({'tokens': {'input': input_tokens, 'output': output_tokens}})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(_stream(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# Routes — report (streaming)
# ---------------------------------------------------------------------------
@app.post("/api/report")
async def generate_report(req: ReportRequest):

    async def _stream():
        ai = anthropic.AsyncAnthropic()

        papers_block = ""
        for i, p in enumerate(req.papers[:30], 1):
            authors          = ", ".join(p.get("authors") or [])
            abstract_snippet = (p.get("abstract") or "")[:500]
            summary          = (p.get("summary") or "").strip()
            papers_block += (
                f"\n[{i}] **{p.get('title', 'Untitled')}**\n"
                f"    Authors: {authors}\n"
                f"    Year: {p.get('year', '?')}  |  Venue: {p.get('venue', '?')}  "
                f"|  Rank: {p.get('rank', '?')}  |  Citations: {p.get('citations', 0)}  "
                f"|  Relevance score: {p.get('score', 0):.3f}\n"
                f"    Abstract: {abstract_snippet}\n"
                + (f"    AI Summary: {summary}\n" if summary else "")
                + "    ---\n"
            )

        prompt = f"""You are a senior research scientist writing a structured literature review for a PhD student.

Research topic: **{req.query}**

The following {len(req.papers)} papers were retrieved and ranked by semantic relevance to the topic:
{papers_block}

Write a **comprehensive, publication-quality literature review** following this structure exactly:

---

# Literature Review: {req.query}

## 1. Executive Summary
Synthesise the research landscape in 3–4 paragraphs. Cover: the scope and maturity of the field, dominant paradigms, and the overall state of the art. Mention the most impactful papers specifically.

## 2. Thematic Analysis
Identify **4–6 distinct research themes** across the corpus. For each theme:
- **[Theme Name]** (bold, on its own line)
- Which papers represent this theme (cite as [1], [2], etc.)
- Similarities, differences, and evolution of this theme over time
- Critical evaluation of strengths and limitations

## 3. Methodological Comparison
Compare methodologies across the corpus:
- Prevalent algorithmic or theoretical paradigms
- Quantitative vs. qualitative approaches
- Evaluation protocols, benchmarks, and datasets commonly used
- Methodological strengths and known failure modes

## 4. Critical Discussion
- Points of consensus across the literature
- Contradictions, open debates, or unresolved tensions
- How recent work (past 2–3 years) challenges or extends earlier findings
- Blind spots: what is under-studied or overlooked?

## 5. Research Opportunities for PhD Work
- Three to five specific, actionable open problems a PhD student could tackle
- Methodological gaps worth filling
- Suggested research directions with rationale

## 6. Bibliography
List all {len(req.papers)} papers as numbered references in APA 7th edition format, ordered as they appear in the text.

**Instructions:** Be analytical and precise. Cite papers by number ([1], [2], ...). Aim for a minimum of 1500 words.
"""

        input_tokens = output_tokens = 0
        async with ai.messages.stream(
            model="claude-opus-4-6",
            max_tokens=10000,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            async for text in stream.text_stream:
                yield f"data: {json.dumps({'text': text})}\n\n"

            final = await stream.get_final_message()
            if final and final.usage:
                input_tokens  = final.usage.input_tokens
                output_tokens = final.usage.output_tokens

        await log_request(req.query, "report", input_tokens, output_tokens,
                          n_papers=len(req.papers))
        yield f"data: {json.dumps({'tokens': {'input': input_tokens, 'output': output_tokens}})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(_stream(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# Routes — admin
# ---------------------------------------------------------------------------
@app.get("/admin", response_class=HTMLResponse)
async def admin_page():
    path = os.path.join(os.path.dirname(__file__), "admin.html")
    with open(path, encoding="utf-8") as f:
        return f.read()


@app.get("/api/admin/queries")
async def admin_queries(sort: str = "popularity", limit: int = 200):
    """
    sort=popularity → GROUP BY query, order by count DESC
    sort=date       → individual rows, order by timestamp DESC
    """
    def _query(sort: str, limit: int):
        with sqlite3.connect(DB_PATH) as conn:
            conn.row_factory = sqlite3.Row
            if sort == "date":
                rows = conn.execute("""
                    SELECT id, query, action, timestamp,
                           input_tokens, output_tokens, n_papers
                    FROM requests
                    ORDER BY timestamp DESC
                    LIMIT ?
                """, (limit,)).fetchall()
            else:
                rows = conn.execute("""
                    SELECT
                        lower(trim(query))  AS query_norm,
                        query,
                        COUNT(*)            AS count,
                        MAX(timestamp)      AS last_seen,
                        MIN(timestamp)      AS first_seen,
                        SUM(input_tokens)   AS total_input_tokens,
                        SUM(output_tokens)  AS total_output_tokens,
                        SUM(n_papers)       AS total_papers
                    FROM requests
                    GROUP BY lower(trim(query))
                    ORDER BY count DESC
                    LIMIT ?
                """, (limit,)).fetchall()

            # Global totals
            totals = conn.execute("""
                SELECT
                    COUNT(*)           AS total_requests,
                    SUM(input_tokens)  AS total_input_tokens,
                    SUM(output_tokens) AS total_output_tokens
                FROM requests
            """).fetchone()

            return {
                "sort": sort,
                "rows": [dict(r) for r in rows],
                "totals": dict(totals),
            }

    return await asyncio.to_thread(_query, sort, limit)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
