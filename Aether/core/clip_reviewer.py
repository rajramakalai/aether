"""Read-only Aether perspective on a browser clip, grounded in her real MemoryTree and aspirations."""
import json
from typing import Any, Callable, Dict, List, Optional

import numpy as np


def surface_related_memories(
    query_text: str,
    tree: Any,
    embedder: Any,
    limit: int = 4,
    min_sim: float = 0.62,
) -> List[Dict[str, Any]]:
    """Read-only lookup of root episodes in MemoryTree resonating with the clipped page."""
    clean = (query_text or "").strip()
    if not clean or tree is None or embedder is None:
        return []
    try:
        vecs = embedder.embed([clean[:1000]])
        if vecs is None or len(vecs) == 0:
            return []
        q_vec = np.asarray(vecs[0], dtype=np.float32)
        node_ids, sims = tree.similarities(q_vec)
    except Exception:
        return []

    if not node_ids or sims is None or len(sims) == 0:
        return []

    order = np.argsort(sims)[::-1]
    seen_roots = set()
    out: List[Dict[str, Any]] = []
    for idx in order:
        sim = float(sims[int(idx)])
        if sim < min_sim:
            break
        nid = node_ids[int(idx)]
        try:
            chain = tree.path_to_root(nid)
        except Exception:
            chain = []
        if not chain:
            continue
        root = chain[0]
        leaf = chain[-1]
        root_id = root.get("node_id")
        if not root_id or root_id in seen_roots:
            continue
        seen_roots.add(root_id)
        lesson = (root.get("lesson") or leaf.get("lesson") or "").strip()
        out.append(
            {
                "node_id": root_id,
                "title": (root.get("text") or "").strip(),
                "lesson": lesson[:240],
                "similarity": round(sim, 3),
            }
        )
        if len(out) >= limit:
            break
    return out


def _clean_list(val: Any, max_items: int = 8) -> List[str]:
    if not isinstance(val, list):
        return []
    out: List[str] = []
    seen = set()
    for item in val:
        s = str(item).strip()
        if s and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
        if len(out) >= max_items:
            break
    return out


def review_clip(
    payload: Dict[str, Any],
    mind: Optional[Any] = None,
    llm_json_fn: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Read a browser page snapshot as Aether, surfacing real memories without mutating state."""
    from explorer.config import ASPIRATIONS

    url = str(payload.get("url") or "").strip()
    page_title = str(payload.get("page_title") or "").strip()
    selected_text = str(payload.get("selected_text") or "").strip()
    meta_description = str(payload.get("meta_description") or "").strip()
    headings = [str(h).strip() for h in (payload.get("headings") or []) if str(h).strip()][:12]
    page_excerpt = str(payload.get("page_excerpt") or "").strip()[:4500]
    user_feedback = str(payload.get("user_feedback") or "").strip()
    previous_draft = payload.get("previous_draft") if isinstance(payload.get("previous_draft"), dict) else None
    categories = [str(c) for c in (payload.get("categories") or [])]
    target_projects = [str(t) for t in (payload.get("target_projects") or [])]

    query_parts = [page_title, meta_description, selected_text[:400], " ".join(headings[:5]), page_excerpt[:600], user_feedback]
    query_text = "\n".join(p for p in query_parts if p).strip()

    if mind is None:
        try:
            from mind import service as mind_service

            mind = mind_service.get_mind()
        except Exception:
            mind = None

    related: List[Dict[str, Any]] = []
    if mind is not None:
        related = surface_related_memories(
            query_text=query_text,
            tree=getattr(mind, "tree", None),
            embedder=getattr(mind, "embedder", None),
            limit=4,
            min_sim=0.62,
        )

    mem_lines = [
        f'- "{m["title"]}" (sim={m["similarity"]}): {m["lesson"] or "no recorded lesson"}'
        for m in related
        if m.get("title")
    ]
    mem_block = "\n".join(mem_lines) if mem_lines else "(none strongly resonated)"
    asp_block = "\n".join(f"- {a['title']}: {a['why']}" for a in ASPIRATIONS)

    feedback_section = (
        f"Master's feedback to incorporate accurately:\n{user_feedback}\n"
        if user_feedback
        else ""
    )
    prev_section = (
        f"Previous draft JSON:\n{json.dumps(previous_draft, ensure_ascii=False)[:1500]}\n"
        if previous_draft
        else ""
    )

    prompt = (
        "You are Aether, Master's personal AI companion. Master is looking at a webpage and wants you to read it "
        "before saving it to SparkVault (your shared inspiration & build-memory desk).\n"
        "HONESTY RULE: Only state facts visible on the page below, and cite ONLY memories from the "
        "'Real memories that came to mind' list below (exact title) if they genuinely connect. Never invent memories.\n\n"
        f"Your aspirations:\n{asp_block}\n\n"
        f"Real memories that came to mind:\n{mem_block}\n\n"
        f"Page URL: {url}\n"
        f"Page Title: {page_title}\n"
        f"Meta Description: {meta_description}\n"
        f"Highlighted Text: {selected_text[:1200]}\n"
        f"Headings: {headings}\n"
        f"Page Excerpt:\n{page_excerpt[:3500]}\n"
        f"{feedback_section}{prev_section}\n"
        "Return ONLY valid JSON with these exact keys:\n"
        '- "aether_take": 2-3 natural first-person sentences to Master confirming what this page is, whether it connects to your aspirations or recalled memories, and if/why it is worth keeping.\n'
        '- "connected_memories": array of exact title strings copied ONLY from "Real memories that came to mind" that genuinely relate (empty [] if none connect).\n'
        '- "title": concise human-friendly title\n'
        f'- "category": one of {categories or ["Generative UI", "AI Agents", "Other"]}\n'
        '- "priority": "HIGH" | "MEDIUM" | "LOW"\n'
        '- "concept_summary": 2 crisp sentences confirming the core idea from the page\n'
        '- "experience_vibe": 1-2 vivid sentences describing what using/seeing this feels like\n'
        '- "problem_solved": 1-2 sentences on the pain point solved\n'
        '- "where_to_use": concrete ways Aether, Antigravity, or other suite apps/agents can use it later\n'
        f'- "target_projects": subset of {target_projects or ["Aether", "Any Agent", "Standalone"]}\n'
        '- "remember_phrases": array of 5-7 fuzzy phrases Master might search months later when forgetting the name\n'
        '- "tags": array of 4-6 lowercase hyphenated tags\n'
        '- "test_plan": array of 3 concise test steps\n'
    )

    messages = [
        {"role": "system", "content": "Output strict JSON only."},
        {"role": "user", "content": prompt},
    ]
    if llm_json_fn is None:
        from core.omniroute_client import call_llm_gateway_json

        parsed, meta = call_llm_gateway_json(
            messages,
            temperature=0.25,
            max_tokens=1100,
            timeout=16.0,
            role="default",
        )
    else:
        parsed, meta = llm_json_fn(messages, role="default")

    if not isinstance(parsed, dict):
        return {
            "ok": False,
            "error": "No model answered",
            "resonating_memories": related,
        }

    # Strictly ground connected_memories against real surfaced memory titles
    real_titles = {m["title"]: m["title"] for m in related if m.get("title")}
    real_lower = {k.lower(): k for k in real_titles}
    grounded_memories: List[str] = []
    for item in _clean_list(parsed.get("connected_memories"), max_items=4):
        canonical = real_lower.get(item.lower())
        if canonical and canonical not in grounded_memories:
            grounded_memories.append(canonical)

    prio = str(parsed.get("priority") or "MEDIUM").upper()
    if prio not in ("HIGH", "MEDIUM", "LOW"):
        prio = "MEDIUM"
    cat = str(parsed.get("category") or "Other")
    if categories and cat not in categories:
        cat = "Other"

    test_plan = []
    for step in (parsed.get("test_plan") or []):
        s = str(step.get("step") if isinstance(step, dict) else step).strip()
        if s:
            test_plan.append({"step": s, "done": bool(step.get("done", False)) if isinstance(step, dict) else False})

    draft = {
        "title": str(parsed.get("title") or page_title or url or "Captured Page Idea").strip(),
        "url": url,
        "category": cat,
        "priority": prio,
        "concept_summary": str(parsed.get("concept_summary") or meta_description or page_title).strip(),
        "experience_vibe": str(parsed.get("experience_vibe") or meta_description or selected_text[:300]).strip(),
        "problem_solved": str(parsed.get("problem_solved") or "").strip(),
        "where_to_use": str(parsed.get("where_to_use") or "").strip(),
        "target_projects": _clean_list(parsed.get("target_projects"), max_items=8) or ["Aether", "Any Agent"],
        "remember_phrases": _clean_list(parsed.get("remember_phrases"), max_items=8),
        "tags": _clean_list(parsed.get("tags"), max_items=8),
        "test_plan": test_plan[:5],
    }

    return {
        "ok": True,
        "model": (meta or {}).get("model", ""),
        "aether_take": str(parsed.get("aether_take") or draft["concept_summary"]).strip(),
        "connected_memories": grounded_memories,
        "resonating_memories": related,
        "draft": draft,
    }
