"""
features/semantic.py
─────────────────────
Constructs the semantic (text) bucket for each node type.

Rules
-----
* Skill / Occupation  : uses the full taxonomy path
  e.g. "Hard Skills -> Programming & Scripting -> Python"
* All other types     : concatenate relevant text fields into a sentence.
* Missing fields are silently omitted.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)


def _join(*parts: Optional[str], sep: str = ". ") -> str:
    """Join non-empty, non-None parts."""
    return sep.join(p.strip() for p in parts if p and str(p).strip())


# ── per-type text builders ────────────────────────────────────────────────────

# def _student_text(r: dict) -> str:
#     name   = r.get("name", "")
#     major  = r.get("major", "")
#     degree = r.get("degree_level", "")
#     return _join(
#         f"Student named {name}" if name else "Student",
#         f"studying {major}" if major else None,
#         f"{degree} degree" if degree else None,
#     )


# def _job_text(r: dict) -> str:
#     title  = r.get("title", "")
#     desc   = r.get("description", "")
#     loc    = r.get("location", "")
#     exp    = r.get("experience_level", "")
#     return _join(
#         f"Job title: {title}" if title else "Job posting",
#         f"Location: {loc}" if loc else None,
#         f"Experience level: {exp}" if exp else None,
#         desc if desc else None,
#     )


# def _company_text(r: dict) -> str:
#     name     = r.get("name", "")
#     industry = r.get("industry", "")
#     loc      = r.get("location", "")
#     size     = r.get("size", "")
#     return _join(
#         f"Company: {name}" if name else "Company",
#         f"Industry: {industry}" if industry else None,
#         f"Located in {loc}" if loc else None,
#         f"Size: {size}" if size else None,
#     )


# def _skill_text(r: dict) -> str:
#     """Build taxonomy path: Category -> Group -> Skill name."""
#     name     = r.get("name", "")
#     group    = r.get("group_name", "")
#     category = r.get("category_name", "")

#     if category and group:
#         return f"{category} -> {group} -> {name}"
#     elif group:
#         return f"{group} -> {name}"
#     else:
#         return name or "Skill"
#     # base = f"Skill: {name}."
#     # if category and group:
#     #     # return f"{category} -> {group} -> {name}"
#     #     return f"{base} This belongs to the {group} group under {category}."
#     # elif group:
#     #     # return f"{group} -> {name}"
#     #     return f"{base} This belongs to the {group} group."
#     # return name or "Skill"


# def _occupation_text(r: dict) -> str:
#     """Build taxonomy path: Grandparent -> Parent -> Occupation name."""
#     name        = r.get("name", "")
#     parent      = r.get("parent_name") or r.get("parent", "")
#     grandparent = r.get("grandparent_name", "")

#     if grandparent and parent:
#         return f"{grandparent} -> {parent} -> {name}"
#     elif parent:
#         return f"{parent} -> {name}"
#     else:
#         return name or "Occupation"

#     # base = f"Occupation: {name}."
#     # if grandparent and parent:
#     #     # return f"{grandparent} -> {parent} -> {name}"
#     #     return f"{base} This is a specialization of {parent}, part of the {grandparent} job family."
#     # elif parent:
#     #     # return f"{parent} -> {name}"
#     #     return f"{base} This is a specialization of {parent}."
#     # return name or "Occupation"


# def _project_text(r: dict) -> str:
#     title = r.get("title", "")
#     desc  = r.get("description", "")
#     return _join(
#         f"Project: {title}" if title else "Project",
#         desc if desc else None,
#     )


# def _course_text(r: dict) -> str:
#     title    = r.get("title", "")
#     desc     = r.get("description", "")
#     provider = r.get("provider", "")
#     return _join(
#         f"Course: {title}" if title else "Course",
#         f"Provider: {provider}" if provider else None,
#         desc if desc else None,
#     )


# def _diploma_text(r: dict) -> str:
#     title  = r.get("title", "")
#     desc   = r.get("description", "")
#     issuer = r.get("issuer", "")
#     return _join(
#         f"Diploma: {title}" if title else "Diploma",
#         f"Issued by {issuer}" if issuer else None,
#         desc if desc else None,
#     )

def _is_valid(val) -> bool:
    """Helper to catch None, empty strings, and literal 'None'/'N/A' strings."""
    if not val:
        return False
    if isinstance(val, str) and val.strip().lower() in ["none", "null", "n/a", "missing", ""]:
        return False
    return True

def _student_text(r: dict) -> str:
    parts = []
    if _is_valid(name := r.get("name")):
        parts.append(f"Student: {name}")
    if _is_valid(about_me := r.get("about_me")):
        parts.append(f"About me: {about_me}")
    # if _is_valid(major := r.get("major")):
    #     parts.append(f"Major: {major}")
    # if _is_valid(degree := r.get("degree_level")):
    #     parts.append(f"Degree Level: {degree}")

    
    return "\n".join(parts) if parts else "Student Profile"

def _job_text(r: dict) -> str:
    parts = []
    if _is_valid(title := r.get("title")):
        parts.append(f"Role: {title}")
    if _is_valid(desc := r.get("description")):
        parts.append(f"Description: {desc}")
    if _is_valid(exp := r.get("experience_level")):
        parts.append(f"Experience: {exp}")
    # Location is often noise for skill-matching, but if kept, format cleanly
    # if _is_valid(loc := r.get("location")):
    #     parts.append(f"Location: {loc}")
    
        
    return "\n".join(parts) if parts else "Job Posting"

def _company_text(r: dict) -> str:
    parts = []
    if _is_valid(name := r.get("name")):
        parts.append(f"Company: {name}")
    # if _is_valid(industry := r.get("industry")):
    #     parts.append(f"Industry: {industry}")
    if _is_valid(size := r.get("size")):
        parts.append(f"Size: {size}")
        
    return "\n".join(parts) if parts else "Company Profile"

def _skill_text(r: dict) -> str:
    """Uses natural language hierarchical tagging instead of arrows."""
    name = r.get("name", "")
    group = r.get("group_name", "")
    category = r.get("category_name", "")

    parts = []
    if _is_valid(name): parts.append(f"Skill: {name}")
    if _is_valid(group): parts.append(f"Sub-group: {group}")
    # if _is_valid(category): parts.append(f"Category: {category}")

    return " | ".join(parts) if parts else "Skill Node"

def _occupation_text(r: dict) -> str:
    name = r.get("name", "")
    parent = r.get("parent_name") or r.get("parent", "")
    grandparent = r.get("grandparent_name", "")

    parts = []
    if _is_valid(name): parts.append(f"Occupation: {name}")
    if _is_valid(parent): parts.append(f"Specialization: {parent}")
    if _is_valid(grandparent): parts.append(f"Job Family: {grandparent}")
    

    return " | ".join(parts) if parts else "Occupation Node"

def _project_text(r: dict) -> str:
    parts = []
    if _is_valid(title := r.get("title")):
        parts.append(f"Project: {title}")
    if _is_valid(desc := r.get("description")):
        parts.append(f"Details: {desc}")
        
    return "\n".join(parts) if parts else "Project Portfolio"

def _course_text(r: dict) -> str:
    parts = []
    if _is_valid(title := r.get("title")):
        parts.append(f"Course: {title}")
    if _is_valid(desc := r.get("description")):
        parts.append(f"Curriculum: {desc}")
    if _is_valid(provider := r.get("provider")):
        parts.append(f"Provider: {provider}")

    return "\n".join(parts) if parts else "Educational Course"

def _diploma_text(r: dict) -> str:
    parts = []
    if _is_valid(title := r.get("title")):
        parts.append(f"Diploma: {title}")
    if _is_valid(desc := r.get("description")):
        parts.append(f"Details: {desc}")
    if _is_valid(issuer := r.get("issuer")):
        parts.append(f"Issuer: {issuer}")
        
    return "\n".join(parts) if parts else "Academic Diploma"


# ── dispatcher ────────────────────────────────────────────────────────────────

_TEXT_BUILDERS = {
    "Student":    _student_text,
    "Job":        _job_text,
    "Company":    _company_text,
    "Skill":      _skill_text,
    "Occupation": _occupation_text,
    "Project":    _project_text,
    "Course":     _course_text,
    "Diploma":    _diploma_text,
}


def build_semantic_texts(
    nodes: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, List[str]]:
    """
    Returns {node_type: [text_string, ...]} — one string per node,
    ready to be embedded.
    """
    result: Dict[str, List[str]] = {}
    for ntype, rows in nodes.items():
        builder = _TEXT_BUILDERS.get(ntype)
        if builder is None:
            result[ntype] = [ntype] * len(rows)
            continue
        texts = [builder(r) for r in rows]
        result[ntype] = texts
        log.info(
            "Built %d semantic texts for %s. Sample: %s",
            len(texts), ntype,
            texts[0][:80] if texts else "(empty)",
        )
    return result