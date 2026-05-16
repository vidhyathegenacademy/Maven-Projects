"""
Build the organizational knowledge graph and provide the helpers GraphRAG
needs: entity linking, k-hop subgraph expansion, and subgraph -> text.

Two entity linkers live here:
  - llm_link_entities: asks the LLM to extract entity names + relation types
    from the query, then fuzzy-matches names to node IDs. This is the primary.
  - heuristic_link_entities: regex over node names + a small topic map.
    Cheap, deterministic, used as a safety net when the LLM misses everything.
"""

from __future__ import annotations

import difflib
import re
from typing import Iterable, List, Dict, Any, Optional, Tuple

import networkx as nx
from pydantic import BaseModel, Field

from data.mock_data import all_nodes, RELATIONSHIPS


# Canonical relation vocabulary — kept in one place so the LLM prompt, the
# subgraph filter, and the data file stay in sync.
RELATION_TYPES = ["WORKED_ON", "USED_TOOL", "AUTHORED", "ABOUT",
                  "HAS_SKILL", "APPROVED", "DECISION_FOR"]


# ============================================================================
# Graph construction
# ============================================================================

def build_graph() -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    for node in all_nodes():
        g.add_node(node["id"], **node)
    for src, dst, rel, attrs in RELATIONSHIPS:
        g.add_edge(src, dst, key=rel, relation=rel, **(attrs or {}))
    return g


def node_display_name(attrs: Dict[str, Any]) -> str:
    return attrs.get("name") or attrs.get("title") or attrs["id"]


# ============================================================================
# Entity linking
# ============================================================================

class _ExtractedQuery(BaseModel):
    """Structured output schema for the LLM entity extractor."""
    entities: List[str] = Field(
        default_factory=list,
        description="Names of people, projects, tools, skills, documents, or decisions "
                    "mentioned or strongly implied by the query. Use the most specific "
                    "name you can infer (e.g. 'Q3 2025 SOC2 Compliance Audit' rather "
                    "than just 'audit').",
    )
    relations: List[str] = Field(
        default_factory=list,
        description=f"Relation types the question asks about. Must be a subset of: "
                    f"{', '.join(RELATION_TYPES)}.",
    )


def _fuzzy_match(name: str, candidates: List[Tuple[str, str]], cutoff: float = 0.6) -> Optional[str]:
    """Match an LLM-extracted name to a node ID via case-insensitive substring then difflib."""
    name_l = name.lower().strip()
    if not name_l:
        return None
    # Exact / substring match first.
    for nid, label in candidates:
        if name_l == label.lower() or name_l in label.lower() or label.lower() in name_l:
            return nid
    # Fallback: closest-match by character n-gram similarity.
    labels = [label for _, label in candidates]
    best = difflib.get_close_matches(name, labels, n=1, cutoff=cutoff)
    if best:
        return next(nid for nid, label in candidates if label == best[0])
    return None


def llm_link_entities(g: nx.MultiDiGraph, query: str, llm) -> Tuple[List[str], List[str]]:
    """
    Ask the LLM to extract entities + relations, then resolve entity names to
    node IDs in our graph. Returns (seed_ids, relation_filter).
    """
    extractor = llm.with_structured_output(_ExtractedQuery)
    prompt = (
        "Extract the entities and relation types this organizational question is asking about.\n"
        f"Allowed relations: {', '.join(RELATION_TYPES)}.\n\n"
        f"Question: {query}"
    )
    try:
        result = extractor.invoke(prompt)
    except Exception:
        return [], []

    candidates = [(nid, node_display_name(attrs)) for nid, attrs in g.nodes(data=True)]
    seeds: List[str] = []
    for name in result.entities:
        nid = _fuzzy_match(name, candidates)
        if nid and nid not in seeds:
            seeds.append(nid)

    relations = [r for r in result.relations if r in RELATION_TYPES]
    return seeds, relations


# Topic shortcuts for the heuristic fallback. These map common ways people
# refer to a project ("the audit", "pricing") to the canonical node ID.
_TOPIC_MAP = {
    "compliance audit": "proj_audit_q3",
    "soc2":             "proj_audit_q3",
    "audit":            "proj_audit_q3",
    "pricing model":    "proj_pricing",
    "pricing":          "proj_pricing",
    "recommendation":   "proj_ml_recs",
    "ml engine":        "proj_ml_recs",
    "zero trust":       "proj_zerotrust",
    "zero-trust":       "proj_zerotrust",
    "mfa":              "proj_zerotrust",
}


def heuristic_link_entities(g: nx.MultiDiGraph, query: str) -> List[str]:
    """Regex over node names + topic-keyword map. Used only as a fallback."""
    q = query.lower()
    matched: List[str] = []
    for nid, attrs in g.nodes(data=True):
        label = node_display_name(attrs)
        if re.search(r"\b" + re.escape(label.lower()) + r"\b", q):
            matched.append(nid)
    for kw, nid in _TOPIC_MAP.items():
        if kw in q and nid not in matched:
            matched.append(nid)
    return matched


# ============================================================================
# Subgraph expansion
# ============================================================================

def expand_subgraph(
    g: nx.MultiDiGraph,
    seed_ids: Iterable[str],
    hops: int = 2,
    relation_filter: Optional[List[str]] = None,
) -> nx.MultiDiGraph:
    """
    BFS expansion in both directions from `seed_ids`, optionally restricted to
    a set of relation types. Returns a new MultiDiGraph containing only the
    visited nodes and edges.
    """
    seed_set = set(seed_ids)
    visited = set(seed_set)
    frontier = set(seed_set)
    sub = nx.MultiDiGraph()
    for s in seed_set:
        if s in g.nodes:
            sub.add_node(s, **g.nodes[s])

    for _ in range(hops):
        next_frontier = set()
        for node in frontier:
            for _, dst, key, data in g.out_edges(node, keys=True, data=True):
                if relation_filter and data.get("relation") not in relation_filter:
                    continue
                sub.add_node(dst, **g.nodes[dst])
                sub.add_edge(node, dst, key=key, **data)
                if dst not in visited:
                    next_frontier.add(dst)
            for src, _, key, data in g.in_edges(node, keys=True, data=True):
                if relation_filter and data.get("relation") not in relation_filter:
                    continue
                sub.add_node(src, **g.nodes[src])
                sub.add_edge(src, node, key=key, **data)
                if src not in visited:
                    next_frontier.add(src)
        visited |= next_frontier
        frontier = next_frontier
        if not frontier:
            break

    return sub


# ============================================================================
# Subgraph -> text (for LLM context)
# ============================================================================

def serialize_subgraph(sub: nx.MultiDiGraph) -> str:
    if sub.number_of_nodes() == 0:
        return "(no matching subgraph)"

    lines: List[str] = ["### Entities"]
    for nid, attrs in sub.nodes(data=True):
        label = node_display_name(attrs)
        kind = attrs.get("kind", "?")
        extras = []
        for k in ("role", "team", "status", "category", "type", "date", "summary", "rationale"):
            if attrs.get(k):
                extras.append(f"{k}={attrs[k]}")
        extra_str = f" — {'; '.join(extras)}" if extras else ""
        lines.append(f"- [{kind}] {label}{extra_str}")

    lines += ["", "### Relationships"]
    for src, dst, key, data in sub.edges(keys=True, data=True):
        s = node_display_name(sub.nodes[src])
        d = node_display_name(sub.nodes[dst])
        rel = data.get("relation", key)
        edge_attrs = {k: v for k, v in data.items() if k != "relation"}
        attr_str = f" {edge_attrs}" if edge_attrs else ""
        lines.append(f"- {s} —{rel}→ {d}{attr_str}")

    return "\n".join(lines)


if __name__ == "__main__":
    from llm import get_llm
    g = build_graph()
    print(f"Graph: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges")
    seeds, rels = llm_link_entities(g, "Who worked on the last compliance audit?", get_llm())
    print("LLM seeds:", seeds)
    print("LLM relations:", rels)
