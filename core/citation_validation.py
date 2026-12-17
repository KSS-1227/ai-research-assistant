"""Deterministic checks for source labels in generated research claims."""

import re
from dataclasses import dataclass

CLAIM_FIELDS = (
    "key_findings", "methodology_insights", "technical_contributions",
    "comparative_analysis", "practical_implications", "limitations", "performance_metrics",
)
# Accept [Paper 1], [Paper 1, Paper 2] and [Paper 1, 2].
CITATION_PATTERN = re.compile(r"\[Paper\s+(\d+(?:\s*,\s*(?:Paper\s+)?\d+)*)\]", re.I)


@dataclass
class CitationCheck:
    invalid_citations: list
    missing_citation_count: int
    cited_claim_count: int

    @property
    def valid(self):
        return not self.invalid_citations and self.missing_citation_count == 0


def citation_numbers(text):
    return [int(n) for match in CITATION_PATTERN.finditer(text)
            for n in re.findall(r"\d+", match.group(1))]


def validate_citations(synthesis, citation_map):
    """Check labels on claim fields; titles and research gaps are excluded."""
    invalid = set()
    missing = cited = 0
    for field in CLAIM_FIELDS:
        for claim in getattr(synthesis, field, []) or []:
            numbers = citation_numbers(claim)
            if not numbers:
                missing += 1
            else:
                cited += 1
                invalid.update(n for n in numbers if n not in citation_map)
    return CitationCheck(sorted(invalid), missing, cited)
