"""verdict_list.md: a readable view of verdicts.json for the reviewer."""

from .models import VerdictSet

LIST_NAME = "verdict_list.md"

LABEL_TEXT = {
    "supported": "supported",
    "refuted": "refuted",
    "not_enough_evidence": "not enough evidence",
    "conflicting": "conflicting evidence",
}


def verdict_list(vs: VerdictSet) -> str:
    lines = [
        "# Suggested labels",
        "",
        "Each label below is a suggestion from code rules over the evidence listed with it. "
        "A person makes the call.",
        "",
    ]
    if vs.source.url:
        lines += [f"- **Video:** {vs.source.url}"]
    if vs.media_id:
        lines += [f"- **Media ID:** `{vs.media_id}`"]
    lines += [f"- **Verifier:** {vs.verifier_version}", ""]
    if vs.warnings:
        lines += ["## Run warnings", ""] + [f"- {w}" for w in vs.warnings] + [""]

    if vs.account:
        a = vs.account
        lines += ["## Account check", ""]
        lines.append("- **Result:** " + (
            "a link or address in the post is on a regulator warning list" if a.listed else
            "possible matches, to check by hand" if a.evidence else "nothing found on the lists"))
        if a.checked:
            lines.append(f"- **Checked:** {', '.join(a.checked)}")
        for i, e in enumerate(a.evidence, 1):
            lines.append(f"{i}. *{e.stance}*: {e.answer}")
            if e.url:
                lines.append(f"   - Source: {e.url}")
        lines += [f"- {n}" for n in a.notes] + [""]

    for v in vs.verdicts:
        lines += [
            f"## {v.claim_id}. {v.claim_text_en}",
            "",
            f"- **Suggested label:** {LABEL_TEXT[v.suggested_label]} "
            f"({v.confidence} confidence, rule `{v.rule_fired}`)",
            f"- **Route:** {v.route} (steps run: {', '.join(v.steps_run) or 'none'})",
        ]
        if v.model:
            lines.append(f"- **Model:** {v.model}, prompt {v.prompt_version}")
        if v.evidence:
            lines += ["", "**Evidence**", ""]
            for i, e in enumerate(v.evidence, 1):
                source = ", ".join(p for p in [e.publisher, e.published] if p)
                lines.append(f"{i}. *{e.stance}*, tier {e.tier}, {e.kind}: {e.answer}")
                if e.quote:
                    lines.append(f"   - Quote: “{e.quote}”")
                if e.url:
                    lines.append(f"   - Source: {e.url}" + (f" ({source})" if source else ""))
        if v.notes:
            lines += ["", "**Notes**", ""] + [f"- {n}" for n in v.notes]
        lines.append("")

    if vs.skipped:
        lines += ["## Not verified", ""]
        lines += [f"- {s.claim_id}: {s.reason}" for s in vs.skipped] + [""]
    if vs.errors:
        lines += ["## Errors", ""] + [f"- {e}" for e in vs.errors] + [""]
    return "\n".join(lines)
