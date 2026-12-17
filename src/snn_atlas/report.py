"""Render one or more case results or recorded traces."""
import json


def render(results, fmt="terminal"):
    if fmt == "json":
        return json.dumps(results, indent=2, allow_nan=False)
    if fmt not in ("terminal", "markdown"):
        raise ValueError("unknown report format")
    md = fmt == "markdown"
    blocks = []
    for result in results:
        lines = [("## " if md else "") + result["title"]]
        for stage in ("before", "after", "observed"):
            if stage not in result:
                continue
            row = result[stage]
            flags = ", ".join(row["flags"]) or "ok"
            values = "  ".join(f"{k}={v:.5g}" for k, v in row["metrics"].items())
            lines.append(("- " if md else "") + f"{stage} [{flags}]  {values}".rstrip())
        if "fix" in result:
            lines.insert(2, ("- " if md else "") + result["fix"])
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)
