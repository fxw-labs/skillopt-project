"""Skill document management — read, write, and apply edits."""

from __future__ import annotations

from pathlib import Path


SLOW_UPDATE_START = "<!-- SLOW_UPDATE_START -->"
SLOW_UPDATE_END = "<!-- SLOW_UPDATE_END -->"


def read_skill(path: Path | str | None) -> str:
    """Read a skill document."""
    if path is None:
        return ""
    path = Path(path)
    if not path.exists():
        return ""
    return path.read_text()


def write_skill(path: Path | str, content: str) -> None:
    """Write a skill document."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def apply_edit(content: str, patches: list[dict], mode: str = "patch") -> str:
    """Apply edit patches to a skill document.

    Args:
        content: Current skill document content.
        patches: List of edit patch dicts.
        mode: Update mode — 'patch' (apply individual edits) or 'rewrite'.

    Returns:
        Updated skill document content.
    """
    if not patches:
        return content

    if mode == "full_rewrite_minibatch":
        return _full_rewrite(content, patches)

    for patch in patches:
        operation = patch.get("operation", "add")
        section = patch.get("section", "")
        new_content = patch.get("content", "")

        if operation == "add":
            content = _add_content(content, section, new_content)
        elif operation == "modify":
            content = _modify_content(content, section, new_content)
        elif operation == "remove":
            content = _remove_content(content, section)

    return content


def _add_content(content: str, section: str, new_text: str) -> str:
    """Add new content to a section."""
    if section == "append" or section not in content:
        # Append before slow update region
        idx = content.find(SLOW_UPDATE_START)
        if idx >= 0:
            return content[:idx] + new_text + "\n\n" + content[idx:]
        return content + "\n\n" + new_text

    # Find the section and append after its header
    lines = content.split("\n")
    result = []
    found = False
    for line in lines:
        result.append(line)
        if found and line.startswith("#"):
            # Insert before the next section header
            result.insert(-1, new_text)
            found = False
        if section in line and line.startswith("#"):
            found = True

    if found:
        result.append(new_text)

    return "\n".join(result)


def _modify_content(content: str, section: str, new_text: str) -> str:
    """Modify existing section content."""
    lines = content.split("\n")
    result = []
    in_section = False

    for i, line in enumerate(lines):
        if line.startswith("#") and section in line:
            in_section = True
            result.append(line)
            result.append(new_text)
            continue

        if in_section and line.startswith("#"):
            in_section = False

        if not in_section:
            result.append(line)

    return "\n".join(result)


def _remove_content(content: str, section: str) -> str:
    """Remove a section's content."""
    lines = content.split("\n")
    result = []
    in_section = False

    for line in lines:
        if line.startswith("#") and section in line:
            in_section = True
            continue

        if in_section and line.startswith("#"):
            in_section = False

        if not in_section:
            result.append(line)

    return "\n".join(result)


def _full_rewrite(content: str, patches: list[dict]) -> str:
    """Full rewrite mode — reconstruct the entire document from patches."""
    parts = []
    for patch in patches:
        parts.append(patch.get("content", ""))
    return "\n\n".join(parts)
