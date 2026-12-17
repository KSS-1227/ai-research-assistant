from types import SimpleNamespace
from unittest.mock import Mock, patch

from core.citation_validation import citation_numbers, validate_citations


def test_grouped_and_unknown_labels():
    assert citation_numbers("Evidence [Paper 1, Paper 3] and [Paper 2, 4]") == [1, 3, 2, 4]
    synthesis = SimpleNamespace(key_findings=["Fact [Paper 1, Paper 9]", "Uncited fact"])
    check = validate_citations(synthesis, {1: "First", 2: "Second"})
    assert check.invalid_citations == [9]
    assert check.missing_citation_count == 1
    assert check.cited_claim_count == 1
    assert not check.valid


def test_valid_labels_and_non_claim_fields():
    synthesis = SimpleNamespace(key_findings=["Fact [Paper 1]"], recommended_papers=["A title"])
    assert validate_citations(synthesis, {1: "First"}).valid


def test_missing_and_malformed_labels():
    synthesis = SimpleNamespace(key_findings=["Fact [Paper X]", "Another fact"])
    check = validate_citations(synthesis, {1: "First"})
    assert check.missing_citation_count == 2
    assert not check.valid


def test_verification_reports_missing_and_unknown_labels():
    from agents.verification_agent import VerificationAgent

    embedder = Mock()
    agent = VerificationAgent(embedder=embedder)
    synthesis = SimpleNamespace(key_findings=["Uncited", "Fact [Paper 7]"])
    with patch("agents.verification_agent.logfire") as telemetry:
        report = agent._verify({"synthesis": synthesis, "citation_map": {1: "First"},
                                "papers": []})["verification"]
    assert not report.citations_valid
    assert report.to_dict()["missing_citation_count"] == 1
    assert report.invalid_citations == [7]
    embedder.embed_documents.assert_not_called()
    assert telemetry.info.call_args_list[0].args[0] == "citation_validation"
