"""Deterministic generation eligibility for mapped historical questions."""

import json
import re
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from services.guardrails import SyllabusYearCompatibility
from services.openai_service import (
    CambridgeSyllabus,
    LinkedQuestionBank,
    MarkScheme,
    QuestionBank,
    parse_cambridge_filename,
)
from services.syllabus_mapping import QuestionSyllabusMapping


GENERATION_ELIGIBILITY_POLICY_VERSION = "1.0"
ELIGIBILITY_PROCESSED_DIR = Path("data/processed/eligibility")

GenerationEligibilityStatus = Literal["eligible", "needs_review", "excluded"]
MappingStatus = Literal[
    "mapped", "mapped_multiple", "uncertain", "unmapped", "not_compatible", "needs_review"
]
CurrentSyllabusCompatibility = Literal[
    "compatible", "partially_compatible", "not_compatible", "uncertain"
]
GenerationPaperType = Literal[
    "multiple_choice", "structured_theory", "practical", "unknown"
]
CandidateRoute = Literal["core", "extended", "all"]


class GenerationEligibilityReasonCode(str, Enum):
    QUESTION_BANK_VALIDATION_FAILED = "QUESTION_BANK_VALIDATION_FAILED"
    QUESTION_BANK_VALIDATION_MISSING = "QUESTION_BANK_VALIDATION_MISSING"
    MARK_SCHEME_VALIDATION_FAILED = "MARK_SCHEME_VALIDATION_FAILED"
    MARK_SCHEME_VALIDATION_MISSING = "MARK_SCHEME_VALIDATION_MISSING"
    LINKING_VALIDATION_FAILED = "LINKING_VALIDATION_FAILED"
    SYLLABUS_VALIDATION_FAILED = "SYLLABUS_VALIDATION_FAILED"
    SYLLABUS_VALIDATION_MISSING = "SYLLABUS_VALIDATION_MISSING"
    MAPPING_VALIDATION_FAILED = "MAPPING_VALIDATION_FAILED"
    MAPPING_VALIDATION_MISSING = "MAPPING_VALIDATION_MISSING"
    UNSUPPORTED_MVP_COMPONENT = "UNSUPPORTED_MVP_COMPONENT"
    UNKNOWN_PAPER_TYPE = "UNKNOWN_PAPER_TYPE"
    NO_ACCEPTED_MAPPING = "NO_ACCEPTED_MAPPING"
    MAPPING_REQUIRES_REVIEW = "MAPPING_REQUIRES_REVIEW"
    CURRENT_SYLLABUS_NOT_COMPATIBLE = "CURRENT_SYLLABUS_NOT_COMPATIBLE"
    CURRENT_SYLLABUS_COMPATIBILITY_UNCERTAIN = (
        "CURRENT_SYLLABUS_COMPATIBILITY_UNCERTAIN"
    )
    CURRENT_SYLLABUS_PARTIALLY_COMPATIBLE = (
        "CURRENT_SYLLABUS_PARTIALLY_COMPATIBLE"
    )
    SOURCE_EXTRACTION_REQUIRES_REVIEW = "SOURCE_EXTRACTION_REQUIRES_REVIEW"
    LINK_REQUIRES_REVIEW = "LINK_REQUIRES_REVIEW"
    ANSWER_EVIDENCE_INSUFFICIENT = "ANSWER_EVIDENCE_INSUFFICIENT"


REASON_ORDER = tuple(GenerationEligibilityReasonCode)
EXCLUSION_REASONS = frozenset(
    {
        GenerationEligibilityReasonCode.QUESTION_BANK_VALIDATION_FAILED,
        GenerationEligibilityReasonCode.MARK_SCHEME_VALIDATION_FAILED,
        GenerationEligibilityReasonCode.LINKING_VALIDATION_FAILED,
        GenerationEligibilityReasonCode.SYLLABUS_VALIDATION_FAILED,
        GenerationEligibilityReasonCode.MAPPING_VALIDATION_FAILED,
        GenerationEligibilityReasonCode.UNSUPPORTED_MVP_COMPONENT,
        GenerationEligibilityReasonCode.NO_ACCEPTED_MAPPING,
        GenerationEligibilityReasonCode.CURRENT_SYLLABUS_NOT_COMPATIBLE,
    }
)


class QuestionGenerationEligibility(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_ref: str
    question_id: str | None
    eligibility_status: GenerationEligibilityStatus
    reason_codes: list[GenerationEligibilityReasonCode] = Field(default_factory=list)
    primary_outcome_id: str | None
    accepted_outcome_ids: list[str] = Field(default_factory=list)
    mapping_status: MappingStatus
    current_syllabus_compatibility: CurrentSyllabusCompatibility
    component_number: str | None
    paper_type: GenerationPaperType
    candidate_route: CandidateRoute | None
    has_visual_question: bool | None
    has_visual_answer: bool | None


class GenerationEligibilitySummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["pass", "pass_with_warnings", "fail"]
    total_question_refs: int
    eligible_refs: int
    needs_review_refs: int
    excluded_refs: int


class GenerationEligibilityValidationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: Literal["info", "warning", "error"]
    code: str
    message: str
    question_ref: str | None = None
    path: str | None = None


class GenerationEligibilityValidationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["pass", "pass_with_warnings", "fail"]
    errors: int
    warnings: int
    infos: int
    issues: list[GenerationEligibilityValidationIssue]


class QuestionGenerationEligibilityArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy_version: str
    identity_key: str
    question_source_filename: str | None
    mark_scheme_source_filename: str | None
    syllabus_source_filename: str | None
    syllabus_code: str
    syllabus_version: str | None
    component_number: str | None
    year_compatibility: SyllabusYearCompatibility
    entries: list[QuestionGenerationEligibility]
    summary: GenerationEligibilitySummary
    validation: GenerationEligibilityValidationSummary | None = None


class GenerationEligibilityBuildError(ValueError):
    """Raised when upstream artifacts cannot be joined coherently."""


class GenerationEligibilitySaveError(RuntimeError):
    pass


def _normalized_paper_type(*paper_types: str | None) -> GenerationPaperType:
    aliases = {
        "multiple_choice": "multiple_choice",
        "multiple_choice_core": "multiple_choice",
        "multiple_choice_extended": "multiple_choice",
        "structured_theory": "structured_theory",
        "theory_core": "structured_theory",
        "theory_extended": "structured_theory",
        "structured_practical": "practical",
        "practical_test": "practical",
        "practical_planning": "practical",
        "alternative_to_practical": "practical",
    }
    classified = {
        aliases.get(re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_"), "unknown")
        for value in paper_types
        if value is not None
    }
    if not classified or "unknown" in classified or len(classified) != 1:
        return "unknown"
    result = classified.pop()
    if result == "multiple_choice":
        return "multiple_choice"
    if result == "structured_theory":
        return "structured_theory"
    return "practical"


def _ordered_reasons(
    reasons: set[GenerationEligibilityReasonCode],
) -> list[GenerationEligibilityReasonCode]:
    return [reason for reason in REASON_ORDER if reason in reasons]


def _status_for_reasons(
    reasons: set[GenerationEligibilityReasonCode],
) -> GenerationEligibilityStatus:
    if reasons & EXCLUSION_REASONS:
        return "excluded"
    if reasons:
        return "needs_review"
    return "eligible"


def _artifact_reasons(
    question_bank: QuestionBank,
    mark_scheme: MarkScheme,
    linked: LinkedQuestionBank,
    syllabus: CambridgeSyllabus,
    mapping: QuestionSyllabusMapping,
) -> set[GenerationEligibilityReasonCode]:
    reasons: set[GenerationEligibilityReasonCode] = set()
    validations = (
        (
            question_bank.validation,
            GenerationEligibilityReasonCode.QUESTION_BANK_VALIDATION_MISSING,
            GenerationEligibilityReasonCode.QUESTION_BANK_VALIDATION_FAILED,
        ),
        (
            mark_scheme.validation,
            GenerationEligibilityReasonCode.MARK_SCHEME_VALIDATION_MISSING,
            GenerationEligibilityReasonCode.MARK_SCHEME_VALIDATION_FAILED,
        ),
        (
            syllabus.validation,
            GenerationEligibilityReasonCode.SYLLABUS_VALIDATION_MISSING,
            GenerationEligibilityReasonCode.SYLLABUS_VALIDATION_FAILED,
        ),
        (
            mapping.validation,
            GenerationEligibilityReasonCode.MAPPING_VALIDATION_MISSING,
            GenerationEligibilityReasonCode.MAPPING_VALIDATION_FAILED,
        ),
    )
    for validation, missing_reason, failed_reason in validations:
        if validation is None:
            reasons.add(missing_reason)
        elif validation.status == "fail":
            reasons.add(failed_reason)
    if linked.summary.status == "fail":
        reasons.add(GenerationEligibilityReasonCode.LINKING_VALIDATION_FAILED)
    return reasons


def _require_joinable_artifacts(
    question_bank: QuestionBank,
    mark_scheme: MarkScheme,
    linked: LinkedQuestionBank,
    syllabus: CambridgeSyllabus,
    mapping: QuestionSyllabusMapping,
) -> None:
    question_metadata = parse_cambridge_filename(question_bank.paper.original_filename)
    identities = {
        question_metadata.identity_key if question_metadata else None,
        mark_scheme.paper.identity_key,
        linked.identity_key,
        mapping.identity_key,
    }
    if None in identities or len(identities) != 1:
        raise GenerationEligibilityBuildError(
            "Eligibility inputs do not share one canonical artifact identity."
        )
    if not (
        linked.question_bank_source_filename == mapping.question_source_filename
        == question_bank.paper.original_filename
        and linked.mark_scheme_source_filename == mapping.mark_scheme_source_filename
        == mark_scheme.paper.original_filename
        and mapping.syllabus_source_filename == syllabus.source_filename
        and linked.syllabus_code == mapping.syllabus_code == syllabus.syllabus_code
        and linked.paper_number == mapping.component_number
    ):
        raise GenerationEligibilityBuildError(
            "Eligibility input provenance is inconsistent."
        )
    linked_refs = [item.question_ref for item in linked.links]
    mapping_refs = [item.question_ref for item in mapping.links]
    if len(linked_refs) != len(set(linked_refs)) or len(mapping_refs) != len(
        set(mapping_refs)
    ):
        raise GenerationEligibilityBuildError(
            "Eligibility inputs contain duplicate canonical question references."
        )
    if set(linked_refs) != set(mapping_refs):
        raise GenerationEligibilityBuildError(
            "Linked and mapping artifacts have different canonical question references."
        )


def _answer_evidence_is_sufficient(link, paper_type: GenerationPaperType) -> bool:
    if paper_type == "multiple_choice":
        options = link.question_options
        complete_options = options is not None and all(
            isinstance(getattr(options, label, None), str)
            and bool(getattr(options, label).strip())
            for label in "ABCD"
        )
        return bool(complete_options and link.correct_option in {"A", "B", "C", "D"})
    if paper_type == "structured_theory":
        return bool(
            (link.answer_text and link.answer_text.strip())
            or any(point.text.strip() for point in link.mark_points)
        )
    return True


def _summary(
    entries: list[QuestionGenerationEligibility],
    validation: GenerationEligibilityValidationSummary | None = None,
) -> GenerationEligibilitySummary:
    eligible = sum(entry.eligibility_status == "eligible" for entry in entries)
    review = sum(entry.eligibility_status == "needs_review" for entry in entries)
    excluded = sum(entry.eligibility_status == "excluded" for entry in entries)
    status = (
        "fail"
        if validation is not None and validation.status == "fail"
        else "pass_with_warnings"
        if review or excluded
        else "pass"
    )
    return GenerationEligibilitySummary(
        status=status,
        total_question_refs=len(entries),
        eligible_refs=eligible,
        needs_review_refs=review,
        excluded_refs=excluded,
    )


def validate_generation_eligibility(
    artifact: QuestionGenerationEligibilityArtifact,
    linked: LinkedQuestionBank,
    mapping: QuestionSyllabusMapping,
) -> GenerationEligibilityValidationSummary:
    issues: list[GenerationEligibilityValidationIssue] = []

    def add(code: str, message: str, question_ref: str | None = None) -> None:
        issues.append(
            GenerationEligibilityValidationIssue(
                severity="error", code=code, message=message, question_ref=question_ref
            )
        )

    refs = [entry.question_ref for entry in artifact.entries]
    seen: set[str] = set()
    for ref in refs:
        if ref in seen:
            add("DUPLICATE_QUESTION_REF", "Eligibility reference is duplicated.", ref)
        seen.add(ref)
    expected_refs = {item.question_ref for item in linked.links}
    mapping_refs = {item.question_ref for item in mapping.links}
    for ref in sorted((expected_refs | mapping_refs) - set(refs)):
        add("EXPECTED_QUESTION_REF_MISSING", "Expected eligibility reference is missing.", ref)
    for ref in sorted(set(refs) - (expected_refs & mapping_refs)):
        add("UNEXPECTED_QUESTION_REF", "Eligibility reference is unexpected.", ref)

    actual = _summary(artifact.entries)
    if artifact.summary.model_dump(exclude={"status"}) != actual.model_dump(
        exclude={"status"}
    ):
        add("SUMMARY_COUNT_MISMATCH", "Eligibility summary counts do not match entries.")
    if not artifact.policy_version.strip():
        add("POLICY_VERSION_MISSING", "Eligibility policy version is missing.")
    if artifact.policy_version != GENERATION_ELIGIBILITY_POLICY_VERSION:
        add("POLICY_VERSION_UNSUPPORTED", "Eligibility policy version is unsupported.")
    if (
        artifact.identity_key != linked.identity_key
        or artifact.identity_key != mapping.identity_key
        or artifact.question_source_filename != linked.question_bank_source_filename
        or artifact.mark_scheme_source_filename != linked.mark_scheme_source_filename
        or artifact.syllabus_code != linked.syllabus_code
        or artifact.component_number != linked.paper_number
    ):
        add("IDENTITY_MISMATCH", "Eligibility identity or provenance is inconsistent.")

    for entry in artifact.entries:
        if entry.primary_outcome_id is not None and (
            entry.primary_outcome_id not in entry.accepted_outcome_ids
        ):
            add(
                "PRIMARY_OUTCOME_NOT_ACCEPTED",
                "Primary outcome is not in accepted outcome IDs.",
                entry.question_ref,
            )
        expected_status = _status_for_reasons(set(entry.reason_codes))
        if entry.eligibility_status != expected_status:
            add(
                "ELIGIBILITY_STATUS_INCONSISTENT",
                "Eligibility status conflicts with reason-code precedence.",
                entry.question_ref,
            )
        if len(entry.reason_codes) != len(set(entry.reason_codes)):
            add("DUPLICATE_REASON_CODE", "Eligibility reason code is duplicated.", entry.question_ref)
        if entry.reason_codes != _ordered_reasons(set(entry.reason_codes)):
            add("REASON_CODE_ORDER_INVALID", "Eligibility reason-code order is not canonical.", entry.question_ref)
        if entry.eligibility_status == "eligible":
            if (
                not entry.accepted_outcome_ids
                or entry.primary_outcome_id not in entry.accepted_outcome_ids
            ):
                add("ELIGIBLE_MAPPING_MISSING", "Eligible entry lacks an accepted primary mapping.", entry.question_ref)
            if entry.mapping_status not in {"mapped", "mapped_multiple"}:
                add("ELIGIBLE_MAPPING_STATUS_INVALID", "Eligible entry has unresolved mapping status.", entry.question_ref)
            if entry.current_syllabus_compatibility != "compatible":
                add("ELIGIBLE_COMPATIBILITY_INVALID", "Eligible entry is not currently compatible.", entry.question_ref)
            if entry.reason_codes:
                add("ELIGIBLE_HAS_REASON_CODES", "Eligible entry contains blocking/review reasons.", entry.question_ref)

    errors = len(issues)
    return GenerationEligibilityValidationSummary(
        status="fail" if errors else "pass",
        errors=errors,
        warnings=0,
        infos=0,
        issues=issues,
    )


def build_question_generation_eligibility(
    question_bank: QuestionBank,
    mark_scheme: MarkScheme,
    linked: LinkedQuestionBank,
    syllabus: CambridgeSyllabus,
    mapping: QuestionSyllabusMapping,
) -> QuestionGenerationEligibilityArtifact:
    """Build a versioned eligibility artifact without mutating upstream inputs."""
    _require_joinable_artifacts(question_bank, mark_scheme, linked, syllabus, mapping)
    global_reasons = _artifact_reasons(
        question_bank, mark_scheme, linked, syllabus, mapping
    )
    paper_type = _normalized_paper_type(
        question_bank.paper.paper_type, mark_scheme.paper.paper_type
    )
    mapping_by_ref = {item.question_ref: item for item in mapping.links}
    entries: list[QuestionGenerationEligibility] = []

    for source in linked.links:
        mapped = mapping_by_ref[source.question_ref]
        reasons = set(global_reasons)
        if paper_type == "practical":
            reasons.add(GenerationEligibilityReasonCode.UNSUPPORTED_MVP_COMPONENT)
        elif paper_type == "unknown":
            reasons.add(GenerationEligibilityReasonCode.UNKNOWN_PAPER_TYPE)

        accepted_ids = [item.outcome_id for item in mapped.mapped_outcomes]
        primary_valid = mapped.primary_outcome_id in accepted_ids
        if mapped.mapping_status in {"mapped", "mapped_multiple"}:
            if not accepted_ids or not primary_valid:
                reasons.add(GenerationEligibilityReasonCode.NO_ACCEPTED_MAPPING)
        elif mapped.mapping_status in {"needs_review", "uncertain"}:
            reasons.add(GenerationEligibilityReasonCode.MAPPING_REQUIRES_REVIEW)
        else:
            reasons.add(GenerationEligibilityReasonCode.NO_ACCEPTED_MAPPING)

        if mapped.current_syllabus_compatibility == "not_compatible":
            reasons.add(
                GenerationEligibilityReasonCode.CURRENT_SYLLABUS_NOT_COMPATIBLE
            )
        elif mapped.current_syllabus_compatibility == "uncertain":
            reasons.add(
                GenerationEligibilityReasonCode.CURRENT_SYLLABUS_COMPATIBILITY_UNCERTAIN
            )
        elif mapped.current_syllabus_compatibility == "partially_compatible":
            reasons.add(
                GenerationEligibilityReasonCode.CURRENT_SYLLABUS_PARTIALLY_COMPATIBLE
            )
        if mapped.review_reasons:
            reasons.add(GenerationEligibilityReasonCode.MAPPING_REQUIRES_REVIEW)

        if source.question_extraction_status in {"partial", "needs_review"} or (
            source.mark_scheme_extraction_status in {"partial", "needs_review"}
        ):
            reasons.add(
                GenerationEligibilityReasonCode.SOURCE_EXTRACTION_REQUIRES_REVIEW
            )
        if source.link_status == "needs_review":
            reasons.add(GenerationEligibilityReasonCode.LINK_REQUIRES_REVIEW)
        elif source.link_status in {"question_only", "mark_scheme_only", "mark_mismatch"}:
            reasons.add(GenerationEligibilityReasonCode.LINKING_VALIDATION_FAILED)
        if not _answer_evidence_is_sufficient(source, paper_type):
            reasons.add(GenerationEligibilityReasonCode.ANSWER_EVIDENCE_INSUFFICIENT)

        entries.append(
            QuestionGenerationEligibility(
                question_ref=source.question_ref,
                question_id=source.question_id,
                eligibility_status=_status_for_reasons(reasons),
                reason_codes=_ordered_reasons(reasons),
                primary_outcome_id=mapped.primary_outcome_id,
                accepted_outcome_ids=accepted_ids,
                mapping_status=mapped.mapping_status,
                current_syllabus_compatibility=mapped.current_syllabus_compatibility,
                component_number=mapping.component_number,
                paper_type=paper_type,
                candidate_route=mapping.candidate_route,
                has_visual_question=source.has_visual_question,
                has_visual_answer=source.has_visual_answer,
            )
        )

    artifact = QuestionGenerationEligibilityArtifact(
        policy_version=GENERATION_ELIGIBILITY_POLICY_VERSION,
        identity_key=linked.identity_key,
        question_source_filename=linked.question_bank_source_filename,
        mark_scheme_source_filename=linked.mark_scheme_source_filename,
        syllabus_source_filename=syllabus.source_filename,
        syllabus_code=syllabus.syllabus_code,
        syllabus_version=syllabus.syllabus_version,
        component_number=linked.paper_number,
        year_compatibility=mapping.year_compatibility,
        entries=entries,
        summary=_summary(entries),
    )
    artifact.validation = validate_generation_eligibility(artifact, linked, mapping)
    artifact.summary = _summary(entries, artifact.validation)
    return QuestionGenerationEligibilityArtifact.model_validate(artifact.model_dump())


def question_generation_eligibility_json(
    artifact: QuestionGenerationEligibilityArtifact,
) -> str:
    return json.dumps(artifact.model_dump(mode="json"), ensure_ascii=False, indent=2)


def save_question_generation_eligibility(
    artifact: QuestionGenerationEligibilityArtifact,
) -> Path:
    question_stem = Path(artifact.question_source_filename or artifact.identity_key).stem
    question_prefix = re.sub(r"_qp_", "_", question_stem, count=1)
    destination = ELIGIBILITY_PROCESSED_DIR / (
        f"{question_prefix}_generation_eligibility.json"
    )
    try:
        ELIGIBILITY_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            question_generation_eligibility_json(artifact), encoding="utf-8"
        )
    except OSError as exc:
        raise GenerationEligibilitySaveError(
            f"Could not save generation eligibility to {destination}."
        ) from exc
    return destination