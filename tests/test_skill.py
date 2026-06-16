"""Tests for skill document operations."""

from pathlib import Path

from skillopt.optimizer.skill import (
    read_skill,
    write_skill,
    apply_edit,
    SLOW_UPDATE_START,
    SLOW_UPDATE_END,
)
from skillopt.optimizer.slow_update import (
    inject_empty_slow_update_field,
    extract_slow_update_field,
    replace_slow_update_field,
)


def test_read_write_skill(tmp_path):
    path = tmp_path / "skill.md"
    write_skill(path, "# Test Skill\n\nHello world")
    content = read_skill(path)
    assert content == "# Test Skill\n\nHello world"


def test_read_nonexistent():
    content = read_skill(Path("/nonexistent"))
    assert content == ""


def test_apply_add():
    content = "# Skill\n\n## Rules\n- Rule 1"
    patches = [{"section": "Rules", "operation": "add", "content": "- Rule 2"}]
    result = apply_edit(content, patches)
    assert "- Rule 2" in result


def test_apply_remove():
    content = "# Skill\n\n## Rules\n- Rule 1\n\n## Other\n- Thing"
    patches = [{"section": "Rules", "operation": "remove", "content": ""}]
    result = apply_edit(content, patches)
    assert "Rules" not in result
    assert "Other" in result


def test_slow_update_field():
    content = "# Skill\n\nRules here.\n\n"
    content = inject_empty_slow_update_field(content)
    assert SLOW_UPDATE_START in content
    assert SLOW_UPDATE_END in content

    guidance = extract_slow_update_field(content)
    assert guidance == ""

    content = replace_slow_update_field(content, "New guidance text")
    guidance = extract_slow_update_field(content)
    assert guidance == "New guidance text"
