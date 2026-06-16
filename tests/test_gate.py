"""Tests for the validation gate."""

from pathlib import Path

from skillopt.evaluation.gate import evaluate_gate


def test_gate_reject_when_no_improvement(tmp_path):
    """Gate should reject when candidate doesn't improve."""
    candidate = tmp_path / "candidate.md"
    candidate.write_text("# Skill\n\nContent A")

    current = tmp_path / "current.md"
    current.write_text("# Skill\n\nContent A")

    config = {
        "evaluation.gate_metric": "hard",
        "env.name": "searchqa",
        "env.split_dir": str(tmp_path),
    }

    # Create empty split for testing
    (tmp_path / "val").mkdir()
    (tmp_path / "val" / "items.json").write_text("[]")

    result = evaluate_gate(candidate, current, None, config)
    assert result["decision"] == "reject"
