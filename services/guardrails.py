"""Deterministic local eligibility checks for extracted project artifacts."""

from enum import Enum
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from services.openai_service import (
    CambridgeSyllabus,
    LinkedQuestionBank,
    MarkScheme,
    QuestionBank,
    SyllabusComponent,
    parse_cambridge_filename,
)


SyllabusYearCompatibility = Literal[
    "in_range",
    "historical_out_of_range",
    "future_out_of_range",
    "unknown",
]


class GuardrailIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: Literal["info", "warning", "error"]
    code: str
    message: str
    source: str | None = None
    path: str | None = None
    blocking: bool


class SyllabusCompatibilityResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    syllabus_code_match: bool
    year_compatibility: SyllabusYearCompatibility
    component_found: bool
    component_number: str | None
    candidate_route: str | None
    allowed_curriculum_levels: list[str] = Field(default_factory=list)
    allowed_assessment_objectives: list[str] = Field(default_factory=list)


class GuardrailResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["pass", "pass_with_warnings", "fail"]
    allowed: bool
    errors: int
    warnings: int
    infos: int
    issues: list[GuardrailIssue]
    operation: str
    compatibility: SyllabusCompatibilityResult | None = None


class SourceOfTruth(str, Enum):
    SYLLABUS_CONTENT = "CambridgeSyllabus"
    QUESTION_WORDING = "QuestionBank"
    MARKING = "MarkScheme"
    STRUCTURAL_ASSOCIATION = "LinkedQuestionBank"


SOURCE_OF_TRUTH_PRECEDENCE = {
    "syllabus_content": SourceOfTruth.SYLLABUS_CONTENT,
    "question_wording": SourceOfTruth.QUESTION_WORDING,
    "marking": SourceOfTruth.MARKING,
    "structural_association": SourceOfTruth.STRUCTURAL_ASSOCIATION,
}


def authoritative_source_for(domain: str) -> SourceOfTruth | None:
    return SOURCE_OF_TRUTH_PRECEDENCE.get(domain)


def _result(
    operation: str,
    issues: list[GuardrailIssue],
    compatibility: SyllabusCompatibilityResult | None = None,
) -> GuardrailResult:
    blocking = any(issue.blocking for issue in issues)
    errors = sum(issue.severity == "error" for issue in issues)
    warnings = sum(issue.severity == "warning" for issue in issues)
    infos = sum(issue.severity == "info" for issue in issues)
    status = "fail" if blocking else "pass_with_warnings" if warnings else "pass"
    return GuardrailResult(
        status=status,
        allowed=not blocking,
        errors=errors,
        warnings=warnings,
        infos=infos,
        issues=issues,
        operation=operation,
        compatibility=compatibility,
    )


def _artifact_validation_issues(
    *,
    question_bank: QuestionBank | None = None,
    mark_scheme: MarkScheme | None = None,
    linked_question_bank: LinkedQuestionBank | None = None,
    syllabus: CambridgeSyllabus | None = None,
) -> list[GuardrailIssue]:
    issues: list[GuardrailIssue] = []
    if question_bank and question_bank.validation and question_bank.validation.status == "fail":
        issues.append(
            GuardrailIssue(
                severity="error",
                code="QUESTION_BANK_VALIDATION_FAILED",
                message="QuestionBank validation failed.",
                source="question_bank",
                blocking=True,
            )
        )
    if mark_scheme and mark_scheme.validation and mark_scheme.validation.status == "fail":
        issues.append(
            GuardrailIssue(
                severity="error",
                code="MARK_SCHEME_VALIDATION_FAILED",
                message="MarkScheme validation failed.",
                source="mark_scheme",
                blocking=True,
            )
        )
    if syllabus and syllabus.validation and syllabus.validation.status == "fail":
        issues.append(
            GuardrailIssue(
                severity="error",
                code="SYLLABUS_VALIDATION_FAILED",
                message="CambridgeSyllabus validation failed.",
                source="syllabus",
                blocking=True,
            )
        )
    if linked_question_bank and linked_question_bank.summary.status == "fail":
        issues.append(
            GuardrailIssue(
                severity="error",
                code="LINKED_BANK_VALIDATION_FAILED",
                message="LinkedQuestionBank summary failed.",
                source="linked_question_bank",
                blocking=True,
            )
        )
    return issues


def classify_syllabus_year(
    question_year: str | int | None,
    syllabus: CambridgeSyllabus,
) -> SyllabusYearCompatibility:
    try:
        year = int(question_year) if question_year is not None else None
    except (TypeError, ValueError):
        year = None
    if year is None:
        return "unknown"
    if year < syllabus.exam_year_from:
        return "historical_out_of_range"
    if year > syllabus.exam_year_to:
        return "future_out_of_range"
    return "in_range"


def component_for_paper(
    syllabus: CambridgeSyllabus, paper_number: str | None
) -> SyllabusComponent | None:
    if paper_number is None:
        return None
    matches = [
        component
        for component in syllabus.components
        if component.paper_number == str(paper_number)
    ]
    return matches[0] if len(matches) == 1 else None


def is_curriculum_level_allowed_for_component(
    component: SyllabusComponent,
    curriculum_level: Literal["core", "supplement"],
) -> bool:
    if component.candidate_route == "core":
        return curriculum_level == "core"
    if component.candidate_route == "extended":
        return curriculum_level in {"core", "supplement"}
    # Practical routes do not establish theory Core/Supplement scope by themselves.
    return curriculum_level in {"core", "supplement"}


def allowed_curriculum_levels_for_component(
    component: SyllabusComponent,
) -> list[str]:
    if component.candidate_route == "core":
        return ["core"]
    if component.candidate_route == "extended":
        return ["core", "supplement"]
    return []


def allowed_assessment_objectives_for_component(
    component: SyllabusComponent,
) -> list[str]:
    return list(component.assessment_objectives)


def _compatibility(
    syllabus_code: str | None,
    question_year: str | int | None,
    paper_number: str | None,
    syllabus: CambridgeSyllabus,
) -> SyllabusCompatibilityResult:
    component = component_for_paper(syllabus, paper_number)
    return SyllabusCompatibilityResult(
        syllabus_code_match=syllabus_code == syllabus.syllabus_code,
        year_compatibility=classify_syllabus_year(question_year, syllabus),
        component_found=component is not None,
        component_number=component.paper_number if component else paper_number,
        candidate_route=component.candidate_route if component else None,
        allowed_curriculum_levels=(
            allowed_curriculum_levels_for_component(component) if component else []
        ),
        allowed_assessment_objectives=(
            allowed_assessment_objectives_for_component(component) if component else []
        ),
    )


def _compatibility_issues(
    compatibility: SyllabusCompatibilityResult,
    question_year: str | int | None,
    syllabus: CambridgeSyllabus,
) -> list[GuardrailIssue]:
    issues: list[GuardrailIssue] = []
    if not compatibility.syllabus_code_match:
        issues.append(
            GuardrailIssue(
                severity="error",
                code="SYLLABUS_CODE_MISMATCH",
                message="Artifact and syllabus codes do not match exactly.",
                source="compatibility",
                blocking=True,
            )
        )
    if not compatibility.component_found:
        issues.append(
            GuardrailIssue(
                severity="error",
                code="SYLLABUS_COMPONENT_NOT_FOUND",
                message=(
                    f"Paper component '{compatibility.component_number}' is not "
                    "defined by the selected syllabus."
                ),
                source="compatibility",
                blocking=True,
            )
        )
    if compatibility.year_compatibility == "historical_out_of_range":
        issues.append(
            GuardrailIssue(
                severity="warning",
                code="SYLLABUS_YEAR_OUT_OF_RANGE",
                message=(
                    f"Question paper year {question_year} predates the selected "
                    f"syllabus edition {syllabus.exam_year_from}–"
                    f"{syllabus.exam_year_to}. It may be analysed for current-"
                    "syllabus compatibility but must not be treated as historically "
                    "aligned to this syllabus edition."
                ),
                source="compatibility",
                blocking=False,
            )
        )
    elif compatibility.year_compatibility == "future_out_of_range":
        issues.append(
            GuardrailIssue(
                severity="warning",
                code="SYLLABUS_YEAR_OUT_OF_RANGE",
                message=(
                    f"Question paper year {question_year} is later than the selected "
                    f"syllabus edition {syllabus.exam_year_from}–"
                    f"{syllabus.exam_year_to}. Compatibility must be reviewed."
                ),
                source="compatibility",
                blocking=False,
            )
        )
    elif compatibility.year_compatibility == "unknown":
        issues.append(
            GuardrailIssue(
                severity="warning",
                code="SYLLABUS_YEAR_UNKNOWN",
                message="Question-paper year is unavailable; syllabus-year compatibility is unknown.",
                source="compatibility",
                blocking=False,
            )
        )
    return issues


def guard_can_use_syllabus(syllabus: CambridgeSyllabus) -> GuardrailResult:
    return _result(
        "use_syllabus", _artifact_validation_issues(syllabus=syllabus)
    )


def guard_can_link_documents(
    question_bank: QuestionBank,
    mark_scheme: MarkScheme,
) -> GuardrailResult:
    issues = _artifact_validation_issues(
        question_bank=question_bank, mark_scheme=mark_scheme
    )
    question_metadata = parse_cambridge_filename(
        question_bank.paper.original_filename
    )
    question_identity = question_metadata.identity_key if question_metadata else None
    if question_identity is None or question_identity != mark_scheme.paper.identity_key:
        issues.append(
            GuardrailIssue(
                severity="error",
                code="DOCUMENT_IDENTITY_MISMATCH",
                message="Question-paper and mark-scheme identities do not match.",
                source="compatibility",
                blocking=True,
            )
        )
    return _result("link_documents", issues)


def _linked_source_identity_issues(
    linked_bank: LinkedQuestionBank,
) -> list[GuardrailIssue]:
    question_metadata = parse_cambridge_filename(
        linked_bank.question_bank_source_filename
    )
    mark_scheme_metadata = parse_cambridge_filename(
        linked_bank.mark_scheme_source_filename
    )
    identities = {
        question_metadata.identity_key if question_metadata else None,
        mark_scheme_metadata.identity_key if mark_scheme_metadata else None,
        linked_bank.identity_key,
    }
    if None in identities or len(identities) != 1:
        return [
            GuardrailIssue(
                severity="error",
                code="LINKED_SOURCE_IDENTITY_MISMATCH",
                message="Linked source filenames and linked identity are inconsistent.",
                source="linked_question_bank",
                blocking=True,
            )
        ]
    return []


def guard_can_map_to_syllabus(
    linked_question_bank: LinkedQuestionBank,
    syllabus: CambridgeSyllabus,
) -> GuardrailResult:
    issues = _artifact_validation_issues(
        linked_question_bank=linked_question_bank, syllabus=syllabus
    )
    issues.extend(_linked_source_identity_issues(linked_question_bank))
    compatibility = _compatibility(
        linked_question_bank.syllabus_code,
        linked_question_bank.year,
        linked_question_bank.paper_number,
        syllabus,
    )
    issues.extend(
        _compatibility_issues(
            compatibility, linked_question_bank.year, syllabus
        )
    )
    return _result("map_question_to_syllabus", issues, compatibility)


def guard_question_bank_syllabus_compatibility(
    question_bank: QuestionBank,
    syllabus: CambridgeSyllabus,
) -> GuardrailResult:
    issues = _artifact_validation_issues(
        question_bank=question_bank, syllabus=syllabus
    )
    compatibility = _compatibility(
        question_bank.paper.syllabus_code,
        question_bank.paper.year,
        question_bank.paper.paper_number,
        syllabus,
    )
    issues.extend(
        _compatibility_issues(compatibility, question_bank.paper.year, syllabus)
    )

    component = component_for_paper(syllabus, question_bank.paper.paper_number)
    expected_types = {
        "1": {"multiple_choice", "multiple_choice_core"},
        "2": {"multiple_choice", "multiple_choice_extended"},
        "3": {"structured_theory", "theory_core"},
        "4": {"structured_theory", "theory_extended"},
        "5": {"structured_practical", "practical_test"},
        "6": {
            "structured_practical",
            "practical_planning",
            "alternative_to_practical",
        },
    }
    normalized_paper_type = (
        re.sub(
            r"[^a-z0-9]+", "_", question_bank.paper.paper_type.lower()
        ).strip("_")
        if question_bank.paper.paper_type is not None
        else None
    )
    if (
        component is not None
        and question_bank.paper.paper_type is not None
        and question_bank.paper.paper_number in expected_types
        and normalized_paper_type
        not in expected_types[question_bank.paper.paper_number]
    ):
        issues.append(
            GuardrailIssue(
                severity="error",
                code="PAPER_TYPE_MISMATCH",
                message="Extracted paper type is incompatible with its syllabus component.",
                source="compatibility",
                blocking=True,
            )
        )
    return _result("map_question_to_syllabus", issues, compatibility)


FUTURE_GENERATION_REQUIREMENTS = (
    "valid syllabus",
    "selected learning outcomes",
    "component-compatible curriculum level",
    "component-compatible assessment objective",
    "scientific correctness validation",
    "mark consistency",
    "novelty checks",
    "practical safety where relevant",
)
