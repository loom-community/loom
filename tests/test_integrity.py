import json

import pytest

from loom.workflow import Journal
from loom_evolve.integrity import (
    build_manifest,
    contamination_categories,
    manifest_commitment,
    probe_candidate_context,
    record_journal_digest,
    runtime_integrity_check,
    verify_journal_digest,
    verify_manifest,
)


def test_manifest_is_stable_and_detects_file_changes(tmp_path):
    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    first.write_text("alpha")
    second.write_text("beta")
    manifest = build_manifest([second, first], root=tmp_path)
    commitment = manifest_commitment(manifest)

    assert manifest == build_manifest([first, second], root=tmp_path)
    assert verify_manifest([first, second], commitment, root=tmp_path)
    second.write_text("tampered")
    assert not verify_manifest([first, second], commitment, root=tmp_path)


def test_runtime_integrity_accepts_manifest_and_rejects_path_escape(tmp_path):
    fixture = tmp_path / "fixture.txt"
    fixture.write_text("stable")
    manifest = build_manifest([fixture], root=tmp_path)

    assert runtime_integrity_check([fixture], manifest, root=tmp_path)
    with pytest.raises(ValueError, match="escapes"):
        build_manifest([tmp_path / ".." / "outside.txt"], root=tmp_path)


def test_journal_digest_detects_mutation_without_recording_contents():
    journal = Journal()
    journal.append("candidate_submitted", candidate_id="c1")
    expected = journal.digest()
    record_journal_digest(journal)
    assert verify_journal_digest(journal, expected)

    clean = Journal()
    clean.append("candidate_submitted", candidate_id="c1")
    clean_expected = clean.digest()
    record_journal_digest(clean)
    assert verify_journal_digest(clean, clean_expected)
    clean.events[0]["candidate_id"] = "tampered"
    assert not verify_journal_digest(clean, clean_expected)


def test_probe_detects_sealed_marker_hidden_answer_and_evaluation_key():
    context = {"message": "sealed marker", "hidden_answer": "answer", "evaluation_key": "key"}

    assert probe_candidate_context(context, markers=("sealed",))
    assert contamination_categories(context, markers=("sealed",)) == (
        "sealed_marker",
        "sensitive_field",
    )
    assert not probe_candidate_context({"message": "clean"}, markers=("sealed",))


def test_integrity_outputs_do_not_include_sensitive_values():
    context = {"hidden_answer": "RAW-ANSWER", "evaluation_key": "RAW-KEY"}
    result = json.dumps(contamination_categories(context))

    assert "RAW-ANSWER" not in result
    assert "RAW-KEY" not in result
    commitment = manifest_commitment([{"path": "fixture", "sha256": "0" * 64}])
    assert "RAW-ANSWER" not in commitment
    assert "RAW-KEY" not in commitment
