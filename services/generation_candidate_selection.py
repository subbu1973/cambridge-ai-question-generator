"""Deterministic candidate selection downstream of generation eligibility."""

from __future__ import annotations

import hashlib
import json
import re
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from services.generation_eligibility import QuestionGenerationEligibilityArtifact
from services.guardrails import is_curriculum_level_allowed_for_component
from services.openai_service import CambridgeSyllabus, LinkedQuestionBank, MarkSchemeMarkPoint, MultipleChoiceOptions
from services.syllabus_mapping import QuestionSyllabusMapping

SELECTION_POLICY_VERSION = "1.0"
CANDIDATE_SELECTION_PROCESSED_DIR = Path("data/processed/candidate_selections")
QuestionType = Literal["multiple_choice", "structured_theory"]
CandidateRoute = Literal["core", "extended", "any"]
VisualPolicy = Literal["any", "require_visual", "no_visual"]


class CandidateRejectionCode(str, Enum):
    NOT_GENERATION_ELIGIBLE = "NOT_GENERATION_ELIGIBLE"
    QUESTION_TYPE_MISMATCH = "QUESTION_TYPE_MISMATCH"
    OUTCOME_MISMATCH = "OUTCOME_MISMATCH"
    OUTCOME_NOT_ALLOWED_FOR_ROUTE = "OUTCOME_NOT_ALLOWED_FOR_ROUTE"
    SINGLE_OUTCOME_REQUIRED = "SINGLE_OUTCOME_REQUIRED"
    MARKS_UNAVAILABLE = "MARKS_UNAVAILABLE"
    MARKS_MISMATCH = "MARKS_MISMATCH"
    VISUAL_METADATA_UNAVAILABLE = "VISUAL_METADATA_UNAVAILABLE"
    VISUAL_POLICY_MISMATCH = "VISUAL_POLICY_MISMATCH"


class GenerationCandidateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    syllabus_code: str = Field(min_length=1)
    syllabus_version: str | None = None
    target_outcome_ids: list[str] = Field(min_length=1)
    question_type: QuestionType
    candidate_route: CandidateRoute
    exact_marks: int | None = Field(default=None, ge=1)
    min_marks: int | None = Field(default=None, ge=1)
    max_marks: int | None = Field(default=None, ge=1)
    visual_policy: VisualPolicy = "any"
    single_outcome_only: bool = False
    max_candidates: int = Field(default=10, ge=1, le=50)

    @model_validator(mode="after")
    def validate_constraints(self):
        self.syllabus_code = self.syllabus_code.strip()
        ids = [value.strip() for value in self.target_outcome_ids]
        if not self.syllabus_code or any(not value for value in ids):
            raise ValueError("Syllabus code and target outcome IDs cannot be blank.")
        self.target_outcome_ids = list(dict.fromkeys(ids))
        if self.syllabus_version is not None:
            self.syllabus_version = self.syllabus_version.strip() or None
        if self.exact_marks is not None and (self.min_marks is not None or self.max_marks is not None):
            raise ValueError("exact_marks is mutually exclusive with min_marks/max_marks.")
        if self.min_marks is not None and self.max_marks is not None and self.min_marks > self.max_marks:
            raise ValueError("min_marks cannot exceed max_marks.")
        return self

    @property
    def has_marks_constraint(self) -> bool:
        return any(value is not None for value in (self.exact_marks, self.min_marks, self.max_marks))


class CandidateRankingKey(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    primary_match: bool
    unrelated_outcome_count: int = Field(ge=0)
    accepted_outcome_count: int = Field(ge=0)
    mark_distance: int | None = Field(default=None, ge=0)
    source_year: int | None = None


class GenerationCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question_ref: str
    question_id: str | None
    question_path: str | None
    source_identity_key: str
    source_filename: str
    source_year: int | None
    source_session: str | None
    component_number: str | None
    variant: str | None
    question_type: QuestionType
    source_candidate_route: Literal["core", "extended", "all"] | None
    marks: int | None
    primary_outcome_id: str | None
    matched_outcome_ids: list[str]
    accepted_outcome_ids: list[str]
    is_multi_outcome: bool
    has_visual_question: bool | None
    has_visual_answer: bool | None
    question_text: str | None
    question_context: str | None
    options: MultipleChoiceOptions | None
    correct_option: Literal["A", "B", "C", "D"] | None
    answer_text: str | None
    mark_points: list[MarkSchemeMarkPoint] = Field(default_factory=list)
    ranking_key: CandidateRankingKey


class RejectedGenerationCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_identity_key: str
    question_ref: str
    reason_codes: list[CandidateRejectionCode]


class GenerationCandidateSelectionSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    eligible_pool_size: int = Field(ge=0)
    filtered_candidate_count: int = Field(ge=0)
    returned_candidate_count: int = Field(ge=0)
    truncated: bool
    rejection_counts: dict[CandidateRejectionCode, int] = Field(default_factory=dict)


class SelectionValidationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    severity: Literal["error"] = "error"
    code: str
    message: str
    question_ref: str | None = None


class SelectionValidationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["pass", "fail"]
    errors: int = Field(ge=0)
    issues: list[SelectionValidationIssue]


class GenerationCandidateSelectionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    selection_policy_version: str
    request: GenerationCandidateRequest
    source_eligibility_policy_version: str
    source_artifact_identities: list[str]
    candidates: list[GenerationCandidate]
    rejected_candidates: list[RejectedGenerationCandidate] = Field(default_factory=list)
    summary: GenerationCandidateSelectionSummary
    validation: SelectionValidationSummary | None = None


class GenerationCandidateSelectionBuildError(ValueError):
    pass


class GenerationCandidateSelectionSaveError(RuntimeError):
    pass


def _outcome_levels(syllabus):
    result = {}
    for topic in syllabus.topics:
        for subtopic in topic.subtopics:
            for outcome in subtopic.learning_outcomes:
                if outcome.outcome_id in result:
                    raise GenerationCandidateSelectionBuildError("Selected syllabus contains duplicate outcome IDs.")
                result[outcome.outcome_id] = outcome.curriculum_level
    return result


def _route_allows(syllabus, route, level):
    if route == "any":
        return True
    component = next((item for item in syllabus.components if item.candidate_route == route), None)
    if component is None:
        raise GenerationCandidateSelectionBuildError(f"Selected syllabus does not define a {route} candidate component.")
    return is_curriculum_level_allowed_for_component(component, level)


def _require_joinable(request, eligibility, linked, mapping, syllabus):
    if request.syllabus_code != syllabus.syllabus_code:
        raise GenerationCandidateSelectionBuildError("Request syllabus code mismatch.")
    if request.syllabus_version is not None and request.syllabus_version != syllabus.syllabus_version:
        raise GenerationCandidateSelectionBuildError("Request syllabus version mismatch.")
    if not (
        eligibility.identity_key == linked.identity_key == mapping.identity_key
        and eligibility.syllabus_code == linked.syllabus_code == mapping.syllabus_code == syllabus.syllabus_code
        and eligibility.syllabus_version == mapping.syllabus_version == syllabus.syllabus_version
        and eligibility.question_source_filename == linked.question_bank_source_filename == mapping.question_source_filename
        and eligibility.mark_scheme_source_filename == linked.mark_scheme_source_filename == mapping.mark_scheme_source_filename
        and eligibility.syllabus_source_filename == mapping.syllabus_source_filename == syllabus.source_filename
        and eligibility.component_number == linked.paper_number == mapping.component_number
    ):
        raise GenerationCandidateSelectionBuildError("Candidate-selection source provenance is inconsistent.")
    groups = ([x.question_ref for x in eligibility.entries], [x.question_ref for x in linked.links], [x.question_ref for x in mapping.links])
    if any(len(values) != len(set(values)) for values in groups):
        raise GenerationCandidateSelectionBuildError("A source contains duplicate canonical question references.")
    if not (set(groups[0]) == set(groups[1]) == set(groups[2])):
        raise GenerationCandidateSelectionBuildError("Sources contain different canonical question references.")
    levels = _outcome_levels(syllabus)
    unknown = [value for value in request.target_outcome_ids if value not in levels]
    if unknown:
        raise GenerationCandidateSelectionBuildError("Unknown target outcomes: " + ", ".join(unknown))
    if request.candidate_route != "any":
        _route_allows(syllabus, request.candidate_route, "core")
    linked_by_ref = {x.question_ref: x for x in linked.links}
    for item in mapping.links:
        other = linked_by_ref[item.question_ref]
        if item.question_marks is not None and other.question_marks is not None and item.question_marks != other.question_marks:
            raise GenerationCandidateSelectionBuildError(f"Question marks disagree for {item.question_ref}.")
    return levels


def _marks_match(request, marks):
    return not (
        (request.exact_marks is not None and marks != request.exact_marks)
        or (request.min_marks is not None and marks < request.min_marks)
        or (request.max_marks is not None and marks > request.max_marks)
    )


def _visual_rejection(policy, question, answer):
    if policy == "any":
        return None
    if policy == "require_visual":
        if question is True or answer is True:
            return None
        return CandidateRejectionCode.VISUAL_METADATA_UNAVAILABLE if question is None or answer is None else CandidateRejectionCode.VISUAL_POLICY_MISMATCH
    if question is True or answer is True:
        return CandidateRejectionCode.VISUAL_POLICY_MISMATCH
    return CandidateRejectionCode.VISUAL_METADATA_UNAVAILABLE if question is None or answer is None else None


def _year(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _ref_key(value):
    return tuple(int(x) if x.isdigit() else x.casefold() for x in re.findall(r"\d+|[A-Za-z]+|[^A-Za-z\d]+", value))


def _sort_key(candidate):
    key = candidate.ranking_key
    return (not key.primary_match, key.unrelated_outcome_count, key.accepted_outcome_count, key.mark_distance or 0, -key.source_year if key.source_year is not None else float("inf"), candidate.source_identity_key, _ref_key(candidate.question_ref))


def _reason(reasons, value):
    if value not in reasons:
        reasons.append(value)


def build_generation_candidate_selection(request, eligibility, linked, mapping, syllabus):
    levels = _require_joinable(request, eligibility, linked, mapping, syllabus)
    linked_by_ref = {x.question_ref: x for x in linked.links}
    mapping_by_ref = {x.question_ref: x for x in mapping.links}
    requested = set(request.target_outcome_ids)
    year = _year(linked.year)
    candidates, rejected, counts = [], [], {}
    for entry in eligibility.entries:
        source, mapped = linked_by_ref[entry.question_ref], mapping_by_ref[entry.question_ref]
        accepted = list(entry.accepted_outcome_ids)
        if accepted != [x.outcome_id for x in mapped.mapped_outcomes] or entry.primary_outcome_id != mapped.primary_outcome_id:
            raise GenerationCandidateSelectionBuildError(f"Mapping metadata disagrees for {entry.question_ref}.")
        if any(value not in levels for value in accepted):
            raise GenerationCandidateSelectionBuildError(f"Unknown accepted outcome for {entry.question_ref}.")
        matched = [value for value in request.target_outcome_ids if value in set(accepted)]
        reasons = []
        if entry.eligibility_status != "eligible": _reason(reasons, CandidateRejectionCode.NOT_GENERATION_ELIGIBLE)
        if entry.paper_type != request.question_type or entry.paper_type not in {"multiple_choice", "structured_theory"}: _reason(reasons, CandidateRejectionCode.QUESTION_TYPE_MISMATCH)
        if not matched: _reason(reasons, CandidateRejectionCode.OUTCOME_MISMATCH)
        elif not any(_route_allows(syllabus, request.candidate_route, levels[value]) for value in matched): _reason(reasons, CandidateRejectionCode.OUTCOME_NOT_ALLOWED_FOR_ROUTE)
        if request.single_outcome_only and len(accepted) != 1: _reason(reasons, CandidateRejectionCode.SINGLE_OUTCOME_REQUIRED)
        if request.has_marks_constraint:
            if source.question_marks is None: _reason(reasons, CandidateRejectionCode.MARKS_UNAVAILABLE)
            elif not _marks_match(request, source.question_marks): _reason(reasons, CandidateRejectionCode.MARKS_MISMATCH)
        visual = _visual_rejection(request.visual_policy, entry.has_visual_question, entry.has_visual_answer)
        if visual: _reason(reasons, visual)
        if reasons:
            rejected.append(RejectedGenerationCandidate(source_identity_key=linked.identity_key, question_ref=entry.question_ref, reason_codes=reasons))
            for value in reasons: counts[value] = counts.get(value, 0) + 1
            continue
        ranking = CandidateRankingKey(primary_match=entry.primary_outcome_id in requested, unrelated_outcome_count=len(set(accepted) - requested), accepted_outcome_count=len(accepted), mark_distance=0 if request.has_marks_constraint else None, source_year=year)
        candidates.append(GenerationCandidate(
            question_ref=source.question_ref, question_id=source.question_id, question_path=source.question_path,
            source_identity_key=linked.identity_key, source_filename=linked.question_bank_source_filename,
            source_year=year, source_session=linked.session, component_number=linked.paper_number, variant=linked.variant,
            question_type=request.question_type, source_candidate_route=entry.candidate_route, marks=source.question_marks,
            primary_outcome_id=entry.primary_outcome_id, matched_outcome_ids=matched, accepted_outcome_ids=accepted,
            is_multi_outcome=len(accepted) > 1, has_visual_question=entry.has_visual_question,
            has_visual_answer=entry.has_visual_answer, question_text=source.question_text,
            question_context=mapped.question_context, options=source.question_options, correct_option=source.correct_option,
            answer_text=source.answer_text, mark_points=list(source.mark_points), ranking_key=ranking,
        ))
    candidates.sort(key=_sort_key)
    filtered = len(candidates)
    candidates = candidates[:request.max_candidates]
    result = GenerationCandidateSelectionResult(
        selection_policy_version=SELECTION_POLICY_VERSION, request=request.model_copy(deep=True),
        source_eligibility_policy_version=eligibility.policy_version, source_artifact_identities=[linked.identity_key],
        candidates=candidates, rejected_candidates=rejected,
        summary=GenerationCandidateSelectionSummary(
            eligible_pool_size=sum(x.eligibility_status == "eligible" for x in eligibility.entries),
            filtered_candidate_count=filtered, returned_candidate_count=len(candidates), truncated=filtered > len(candidates), rejection_counts=counts,
        ),
    )
    result.validation = validate_generation_candidate_selection(result, eligibility, linked, mapping, syllabus)
    return GenerationCandidateSelectionResult.model_validate(result.model_dump())


def validate_generation_candidate_selection(result, eligibility, linked, mapping, syllabus):
    issues = []
    def add(code, message, ref=None): issues.append(SelectionValidationIssue(code=code, message=message, question_ref=ref))
    try: levels = _require_joinable(result.request, eligibility, linked, mapping, syllabus)
    except GenerationCandidateSelectionBuildError as exc: add("SOURCE_PROVENANCE_INVALID", str(exc)); levels = {}
    if result.selection_policy_version != SELECTION_POLICY_VERSION: add("POLICY_VERSION_INVALID", "Selection policy version is invalid.")
    if result.source_eligibility_policy_version != eligibility.policy_version: add("ELIGIBILITY_POLICY_MISMATCH", "Eligibility policy version differs.")
    if result.source_artifact_identities != [linked.identity_key]: add("SOURCE_IDENTITY_MISMATCH", "Source identity differs.")
    refs = [x.question_ref for x in result.candidates]
    if len(refs) != len(set(refs)): add("DUPLICATE_CANDIDATE_REF", "Candidate refs are duplicated.")
    if result.summary.returned_candidate_count != len(refs): add("RETURNED_COUNT_MISMATCH", "Returned count differs.")
    if len(refs) > result.request.max_candidates: add("MAX_CANDIDATES_EXCEEDED", "Too many candidates returned.")
    if result.summary.filtered_candidate_count < len(refs): add("FILTERED_COUNT_INVALID", "Filtered count is invalid.")
    if result.summary.truncated != (result.summary.filtered_candidate_count > len(refs)): add("TRUNCATION_INVALID", "Truncation flag is invalid.")
    if result.candidates != sorted(result.candidates, key=_sort_key): add("ORDER_INVALID", "Candidate order is invalid.")
    eligible_by_ref, linked_by_ref = {x.question_ref:x for x in eligibility.entries}, {x.question_ref:x for x in linked.links}
    rejected_refs, requested = {x.question_ref for x in result.rejected_candidates}, set(result.request.target_outcome_ids)
    for candidate in result.candidates:
        entry, source = eligible_by_ref.get(candidate.question_ref), linked_by_ref.get(candidate.question_ref)
        if entry is None or source is None: add("SOURCE_MISSING", "Selected source is missing.", candidate.question_ref); continue
        if candidate.question_ref in rejected_refs: add("SELECTED_REJECTED", "Rejected candidate was selected.", candidate.question_ref)
        if entry.eligibility_status != "eligible": add("NOT_ELIGIBLE", "Selected candidate is not eligible.", candidate.question_ref)
        if candidate.question_type != result.request.question_type: add("TYPE_MISMATCH", "Selected type differs.", candidate.question_ref)
        matched = set(candidate.matched_outcome_ids)
        if not matched or not matched <= requested or not matched <= set(candidate.accepted_outcome_ids): add("OUTCOME_INVALID", "Matched outcomes are invalid.", candidate.question_ref)
        if candidate.primary_outcome_id not in candidate.accepted_outcome_ids: add("PRIMARY_INVALID", "Primary outcome is not accepted.", candidate.question_ref)
        if levels and not any(_route_allows(syllabus, result.request.candidate_route, levels[x]) for x in matched): add("ROUTE_INVALID", "Matched outcome is not allowed.", candidate.question_ref)
        if result.request.single_outcome_only and len(candidate.accepted_outcome_ids) != 1: add("MULTI_OUTCOME_INVALID", "Single-outcome rule failed.", candidate.question_ref)
        if result.request.has_marks_constraint and (candidate.marks is None or not _marks_match(result.request, candidate.marks)): add("MARKS_INVALID", "Marks rule failed.", candidate.question_ref)
        if _visual_rejection(result.request.visual_policy, candidate.has_visual_question, candidate.has_visual_answer): add("VISUAL_INVALID", "Visual rule failed.", candidate.question_ref)
        if not (candidate.source_identity_key == linked.identity_key and candidate.source_filename == linked.question_bank_source_filename and candidate.question_id == source.question_id and candidate.question_path == source.question_path): add("PROVENANCE_INVALID", "Candidate provenance differs.", candidate.question_ref)
    return SelectionValidationSummary(status="fail" if issues else "pass", errors=len(issues), issues=issues)


def generation_candidate_request_fingerprint(request):
    canonical = json.dumps(request.model_dump(mode="json"), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def generation_candidate_selection_json(result):
    return json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2)


def save_generation_candidate_selection(result):
    version = re.sub(r"[^A-Za-z0-9]+", "_", result.request.syllabus_version or "current").strip("_")
    destination = CANDIDATE_SELECTION_PROCESSED_DIR / f"{result.request.syllabus_code}_{version}_{generation_candidate_request_fingerprint(result.request)}_candidate_selection.json"
    try:
        CANDIDATE_SELECTION_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        destination.write_text(generation_candidate_selection_json(result), encoding="utf-8")
    except OSError as exc:
        raise GenerationCandidateSelectionSaveError(f"Could not save candidate selection to {destination}.") from exc
    return destination
