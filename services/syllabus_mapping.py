"""Question-to-syllabus mapping with local reconstruction and validation."""

import json
import logging
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from services.guardrails import (
    GuardrailResult,
    SyllabusYearCompatibility,
    component_for_paper,
    guard_can_map_to_syllabus,
    is_curriculum_level_allowed_for_component,
)
from services.openai_service import (
    MODEL,
    CambridgeSyllabus,
    LinkedQuestionBank,
    QuestionBank,
    QuestionPart,
    SyllabusComponent,
    SyllabusLearningOutcome,
    create_openai_client,
)


MAPPING_PROCESSED_DIR = Path("data/processed/mappings")
AUTO_ACCEPT_CONFIDENCE = 0.85
STRONG_CONFIDENCE = AUTO_ACCEPT_CONFIDENCE
REVIEW_CONFIDENCE = 0.65

logger = logging.getLogger(__name__)


class MappedSyllabusOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid")
    outcome_id: str
    topic_number: str
    topic_title: str
    subtopic_number: str
    subtopic_title: str
    curriculum_level: Literal["core", "supplement"]
    outcome_text: str
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str | None = None


class QuestionSyllabusLink(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question_ref: str
    question_id: str | None
    question_path: str | None
    question_text: str | None
    question_context: str | None = None
    question_marks: int | None
    mark_scheme_evidence: str | None
    mapped_outcomes: list[MappedSyllabusOutcome]
    primary_outcome_id: str | None
    mapping_status: Literal[
        "mapped", "mapped_multiple", "uncertain", "unmapped", "not_compatible", "needs_review"
    ]
    current_syllabus_compatibility: Literal[
        "compatible", "partially_compatible", "not_compatible", "uncertain"
    ]
    historical_alignment: bool
    year_compatibility: SyllabusYearCompatibility
    mapper_notes: str | None = None
    review_reasons: list[str] = Field(default_factory=list)
    fallback_used: bool = False


class QuestionSyllabusMappingSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["pass", "pass_with_warnings", "fail"]
    total_question_refs: int
    mapped_refs: int
    multi_mapped_refs: int
    uncertain_refs: int
    unmapped_refs: int
    not_compatible_refs: int
    review_refs: int
    syllabus_outcomes_used: int
    topic_coverage: dict[str, int] = Field(default_factory=dict)
    subtopic_coverage: dict[str, int] = Field(default_factory=dict)


class QuestionSyllabusMappingValidationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    severity: Literal["info", "warning", "error"]
    code: str
    message: str
    question_ref: str | None = None
    outcome_id: str | None = None


class QuestionSyllabusMappingValidationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["pass", "pass_with_warnings", "fail"]
    errors: int
    warnings: int
    infos: int
    issues: list[QuestionSyllabusMappingValidationIssue]


class QuestionSyllabusMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")
    identity_key: str
    question_source_filename: str
    mark_scheme_source_filename: str
    syllabus_source_filename: str
    syllabus_code: str
    syllabus_version: str
    syllabus_exam_year_from: int
    syllabus_exam_year_to: int
    question_exam_year: int | None
    year_compatibility: SyllabusYearCompatibility
    historical_alignment: bool
    component_number: str
    candidate_route: str | None
    links: list[QuestionSyllabusLink]
    summary: QuestionSyllabusMappingSummary
    validation: QuestionSyllabusMappingValidationSummary | None = None


class MappingAttemptResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["completed", "guardrail_failed"]
    message: str
    guardrail: GuardrailResult
    mapping: QuestionSyllabusMapping | None = None


class TopicClassificationSlot(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidate_topic_numbers: list[str]
    confidence: float = Field(ge=0.0, le=1.0)


class TopicClassificationBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entries: list[TopicClassificationSlot]


class SemanticOutcomeSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    outcome_id: str
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str | None = None


class SemanticQuestionMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")
    selections: list[SemanticOutcomeSelection]
    primary_outcome_id: str | None = None
    compatibility: Literal[
        "compatible", "partially_compatible", "not_compatible", "uncertain"
    ]
    mapper_notes: str | None = None
    needs_review: bool
    review_reasons: list[str] = Field(default_factory=list)


class MappingSaveError(RuntimeError):
    pass


def _syllabus_indexes(syllabus: CambridgeSyllabus):
    outcomes: dict[str, tuple[SyllabusLearningOutcome, str, str]] = {}
    topics: dict[str, list[str]] = {}
    subtopics: dict[str, list[str]] = {}
    for topic in syllabus.topics:
        topics[topic.topic_number] = []
        for subtopic in topic.subtopics:
            subtopics[subtopic.subtopic_number] = []
            for outcome in subtopic.learning_outcomes:
                outcomes[outcome.outcome_id] = (outcome, topic.title, subtopic.title)
                topics[topic.topic_number].append(outcome.outcome_id)
                subtopics[subtopic.subtopic_number].append(outcome.outcome_id)
    return outcomes, topics, subtopics


def _mark_scheme_evidence(link) -> str | None:
    points = [point.text for point in link.mark_points]
    parts = [
        f"Correct option: {link.correct_option}" if link.correct_option else None,
        link.answer_text,
        "; ".join(points) if points else None,
        f"Selection rule: {link.selection_rule}" if link.selection_rule else None,
    ]
    evidence = " | ".join(part for part in parts if part)
    return evidence or None


def _compact_context(parts: list[str | None]) -> str | None:
    compact: list[str] = []
    seen: set[str] = set()
    for part in parts:
        text = " ".join((part or "").split())
        if text and text not in seen:
            compact.append(text)
            seen.add(text)
    return "\n".join(compact) or None


def build_inherited_question_contexts(question_bank: QuestionBank) -> dict[str, str]:
    """Build compact top-level-to-leaf context without mutating QuestionBank."""
    contexts: dict[str, str] = {}

    def walk_parts(
        question_number: str,
        parts: list[QuestionPart],
        inherited: list[str | None],
        parent_ref: str = "",
    ) -> None:
        for part in parts:
            label = part.label.strip()
            canonical_label = (
                label if label.startswith("(") and label.endswith(")") else f"({label})"
            )
            part_ref = f"{parent_ref}{canonical_label}"
            context_parts = [*inherited, part.text]
            if part.subparts:
                walk_parts(question_number, part.subparts, context_parts, part_ref)
            elif part.marks is not None:
                context = _compact_context(context_parts)
                if context:
                    contexts[f"{question_number}{part_ref}"] = context

    for question in question_bank.questions:
        if question.parts:
            walk_parts(
                question.question_number,
                question.parts,
                [question.question_text],
            )
        elif question.marks is not None:
            context = _compact_context([question.question_text])
            if context:
                contexts[question.question_number] = context
    return contexts


def build_question_mapping_evidence(link, question_context: str | None = None) -> dict:
    return {
        "question_ref": link.question_ref,
        "question_context": question_context or link.question_text,
        "question_text": link.question_text,
        "question_options": (
            link.question_options.model_dump() if link.question_options else None
        ),
        "question_marks": link.question_marks,
        "mark_scheme": _mark_scheme_evidence(link),
    }


def _eligible_outcome_ids(
    syllabus: CambridgeSyllabus, component: SyllabusComponent
) -> set[str]:
    return {
        outcome.outcome_id
        for topic in syllabus.topics
        for subtopic in topic.subtopics
        for outcome in subtopic.learning_outcomes
        if is_curriculum_level_allowed_for_component(
            component, outcome.curriculum_level
        )
    }


def _deterministic_topic_fallback(evidence: dict, syllabus: CambridgeSyllabus) -> list[str]:
    text = json.dumps(evidence, ensure_ascii=False).lower()
    tokens = set(re.findall(r"[a-z]{4,}", text))
    scored = []
    for topic in syllabus.topics:
        corpus = " ".join(
            [topic.title]
            + [subtopic.title for subtopic in topic.subtopics]
            + [
                outcome.text
                for subtopic in topic.subtopics
                for outcome in subtopic.learning_outcomes
            ]
        ).lower()
        scored.append((sum(token in corpus for token in tokens), topic.topic_number))
    return [number for _, number in sorted(scored, reverse=True)[:4]]


def _candidate_outcomes(
    topic_numbers: list[str],
    syllabus: CambridgeSyllabus,
    component: SyllabusComponent,
) -> list[dict]:
    allowed = _eligible_outcome_ids(syllabus, component)
    return [
        {
            "outcome_id": outcome.outcome_id,
            "topic_number": topic.topic_number,
            "topic_title": topic.title,
            "subtopic_number": subtopic.subtopic_number,
            "subtopic_title": subtopic.title,
            "curriculum_level": outcome.curriculum_level,
            "outcome_text": outcome.text,
        }
        for topic in syllabus.topics
        if topic.topic_number in topic_numbers
        for subtopic in topic.subtopics
        for outcome in subtopic.learning_outcomes
        if outcome.outcome_id in allowed
    ]


def _all_eligible_outcomes(
    syllabus: CambridgeSyllabus, component: SyllabusComponent
) -> list[dict]:
    return _candidate_outcomes(
        [topic.topic_number for topic in syllabus.topics], syllabus, component
    )


def _topic_classifications(client, evidences: list[dict], syllabus: CambridgeSyllabus):
    topic_list = [
        {
            "topic_number": topic.topic_number,
            "title": topic.title,
            "subtopics": [
                {"subtopic_number": subtopic.subtopic_number, "title": subtopic.title}
                for subtopic in topic.subtopics
            ],
        }
        for topic in syllabus.topics
    ]
    prompt = (
        "For each question evidence slot, select one or more likely topic numbers "
        "from the supplied authoritative topic and subtopic list. Return exactly one slot in "
        "the same order. Prioritise recall: a wrong exclusion is more damaging than "
        "one extra topic. Never invent topic numbers. Use inherited question context "
        "and marking evidence jointly. Existing extracted topic labels are hints only "
        "and must never exclude a plausible canonical topic. For ambiguous questions, "
        "return multiple plausible topic numbers.\nTOPICS:\n"
        + json.dumps(topic_list, ensure_ascii=False)
        + "\nQUESTION SLOTS:\n"
        + json.dumps(evidences, ensure_ascii=False)
    )
    response = client.responses.parse(
        model=MODEL,
        input=[{"role": "user", "content": prompt}],
        text_format=TopicClassificationBatch,
    )
    parsed = TopicClassificationBatch.model_validate(response.output_parsed)
    if len(parsed.entries) != len(evidences):
        raise ValueError("Topic classification slot count mismatch.")
    valid_topics = {topic.topic_number for topic in syllabus.topics}
    return [
        [number for number in slot.candidate_topic_numbers if number in valid_topics]
        for slot in parsed.entries
    ]


def _map_one_question(
    client, evidence: dict, candidates: list[dict], *, broad_fallback: bool = False
):
    prompt = (
        "Map this single mark-bearing question to zero or more supplied canonical "
        "syllabus outcomes. Select ONLY outcome_id values in CANDIDATES. Use both "
        "the inherited question context and mark-scheme evidence. The leaf assessment "
        "demand controls the mapping; context is not automatically assessment. Do not "
        "infer from unrelated sibling questions. Classify each candidate's role before "
        "selecting it: EXACT ASSESSED SKILL directly describes what the candidate must "
        "do to earn the mark; DIRECT KNOWLEDGE ASSESSMENT directly states the knowledge "
        "being tested; SUPPORTING KNOWLEDGE is needed to solve the item but is not its "
        "main assessed demand; CONTEXT only frames the question. Selection priority is "
        "EXACT ASSESSED SKILL > DIRECT KNOWLEDGE ASSESSMENT > SUPPORTING KNOWLEDGE. "
        "Never map a context-only outcome. When candidates overlap, prefer the more "
        "specific outcome whose action or skill most closely matches the mark-bearing "
        "demand. For example, an explicit calculation using supplied bond energies "
        "outranks a broad outcome about the sign of enthalpy change; explicit ionic-bond "
        "formation inferred from electron arrangements outranks an indirect Periodic "
        "Table trend. For a multiple-choice question, use the stem, all answer options, "
        "and keyed correct-option evidence together to identify the knowledge or skill "
        "needed to distinguish the correct option from the distractors. Distractor "
        "concepts are not automatically assessed outcomes: never map an outcome merely "
        "because an incorrect option mentions it. A combination multiple-choice item may "
        "map to multiple outcomes only when choosing the keyed answer genuinely requires "
        "evaluating multiple directly assessed syllabus statements. Multiple outcomes "
        "are otherwise allowed only when the mark-bearing leaf directly assesses each "
        "one. Give concise visible-evidence reasoning, "
        "not hidden chain-of-thought. If none fits, return no selections and mark "
        "compatibility not_compatible or uncertain. Do not use needs_review as a final "
        "status: when semantic ambiguity truly requires review, provide a concise explicit "
        "review_reasons entry. Confidence is review priority, not a calibrated probability. "
        f"This is {'the one broad fallback pass across all component-eligible outcomes' if broad_fallback else 'the normal candidate pass'}.\nQUESTION:\n"
        + json.dumps(evidence, ensure_ascii=False)
        + "\nCANDIDATES:\n"
        + json.dumps(candidates, ensure_ascii=False)
    )
    response = client.responses.parse(
        model=MODEL,
        input=[{"role": "user", "content": prompt}],
        text_format=SemanticQuestionMapping,
    )
    return SemanticQuestionMapping.model_validate(response.output_parsed)


def _has_accepted_selection(
    semantic: SemanticQuestionMapping | None,
    valid_outcome_ids: set[str],
) -> bool:
    return bool(
        semantic
        and any(
            selection.outcome_id in valid_outcome_ids
            and selection.confidence >= REVIEW_CONFIDENCE
            for selection in semantic.selections
        )
    )


def _reconstruct_link(
    source_link,
    semantic: SemanticQuestionMapping | None,
    outcome_index,
    year_compatibility,
    preissues,
    question_context: str | None = None,
    fallback_used: bool = False,
):
    historical_alignment = year_compatibility == "in_range"
    if semantic is None:
        return QuestionSyllabusLink(
            question_ref=source_link.question_ref,
            question_id=source_link.question_id,
            question_path=source_link.question_path,
            question_text=source_link.question_text,
            question_context=question_context or source_link.question_text,
            question_marks=source_link.question_marks,
            mark_scheme_evidence=_mark_scheme_evidence(source_link),
            mapped_outcomes=[],
            primary_outcome_id=None,
            mapping_status="needs_review",
            current_syllabus_compatibility="uncertain",
            historical_alignment=historical_alignment,
            year_compatibility=year_compatibility,
            mapper_notes="Mapping API or parsing failed for this question.",
            review_reasons=["Mapping API or response parsing failed."],
            fallback_used=fallback_used,
        )
    mapped = []
    seen: set[str] = set()
    returned_ids = {selection.outcome_id for selection in semantic.selections}
    for selection in semantic.selections:
        if selection.outcome_id not in outcome_index:
            preissues.append(QuestionSyllabusMappingValidationIssue(
                severity="error", code="UNKNOWN_SYLLABUS_OUTCOME_ID",
                message="Mapper returned an unknown syllabus outcome ID.",
                question_ref=source_link.question_ref, outcome_id=selection.outcome_id,
            ))
            continue
        if selection.outcome_id in seen:
            preissues.append(QuestionSyllabusMappingValidationIssue(
                severity="error", code="DUPLICATE_MAPPED_OUTCOME_ID",
                message="Outcome ID is duplicated within this question mapping.",
                question_ref=source_link.question_ref, outcome_id=selection.outcome_id,
            ))
            continue
        if selection.confidence < REVIEW_CONFIDENCE:
            continue
        seen.add(selection.outcome_id)
        outcome, topic_title, subtopic_title = outcome_index[selection.outcome_id]
        mapped.append(MappedSyllabusOutcome(
            outcome_id=outcome.outcome_id, topic_number=outcome.topic_number,
            topic_title=topic_title, subtopic_number=outcome.subtopic_number,
            subtopic_title=subtopic_title, curriculum_level=outcome.curriculum_level,
            outcome_text=outcome.text, confidence=selection.confidence,
            evidence=selection.evidence,
        ))
    mapped.sort(key=lambda item: item.confidence, reverse=True)
    highest = mapped[0].confidence if mapped else 0.0
    primary = semantic.primary_outcome_id if semantic.primary_outcome_id in seen else None
    if semantic.primary_outcome_id is not None and semantic.primary_outcome_id not in returned_ids:
        preissues.append(QuestionSyllabusMappingValidationIssue(
            severity="error", code="PRIMARY_OUTCOME_NOT_MAPPED",
            message="Mapper primary outcome is not contained in mapped outcomes.",
            question_ref=source_link.question_ref,
            outcome_id=semantic.primary_outcome_id,
        ))
    if mapped and primary is None:
        primary = mapped[0].outcome_id
    extraction_review = (
        source_link.question_extraction_status == "needs_review"
        or source_link.mark_scheme_extraction_status == "needs_review"
    )
    review_reasons = list(dict.fromkeys(reason.strip() for reason in semantic.review_reasons if reason.strip()))
    if extraction_review:
        review_reasons.insert(0, "Source question or mark-scheme extraction requires review.")
    if not mapped:
        if semantic.compatibility == "not_compatible":
            status = "not_compatible"
        elif semantic.selections:
            status = "uncertain"
        else:
            status = "unmapped"
    elif highest < AUTO_ACCEPT_CONFIDENCE or review_reasons:
        status = "needs_review"
    else:
        status = "mapped_multiple" if len(mapped) > 1 else "mapped"
    if mapped:
        compatibility = (
            "partially_compatible"
            if semantic.compatibility == "partially_compatible"
            else "compatible"
        )
    else:
        compatibility = (
            "not_compatible"
            if semantic.compatibility == "not_compatible"
            else "uncertain"
        )
    return QuestionSyllabusLink(
        question_ref=source_link.question_ref, question_id=source_link.question_id,
        question_path=source_link.question_path, question_text=source_link.question_text,
        question_context=question_context or source_link.question_text,
        question_marks=source_link.question_marks,
        mark_scheme_evidence=_mark_scheme_evidence(source_link), mapped_outcomes=mapped,
        primary_outcome_id=primary, mapping_status=status,
        current_syllabus_compatibility=compatibility,
        historical_alignment=historical_alignment,
        year_compatibility=year_compatibility, mapper_notes=semantic.mapper_notes,
        review_reasons=review_reasons, fallback_used=fallback_used,
    )


def validate_question_syllabus_mapping(
    mapping: QuestionSyllabusMapping,
    linked: LinkedQuestionBank,
    syllabus: CambridgeSyllabus,
    initial_issues: list[QuestionSyllabusMappingValidationIssue] | None = None,
) -> QuestionSyllabusMappingValidationSummary:
    issues = list(initial_issues or [])
    outcome_index, _, _ = _syllabus_indexes(syllabus)
    component = component_for_paper(syllabus, mapping.component_number)
    linked_refs = {link.question_ref for link in linked.links}
    seen_refs = set()
    for link in mapping.links:
        if link.question_ref in seen_refs:
            issues.append(QuestionSyllabusMappingValidationIssue(
                severity="error", code="DUPLICATE_QUESTION_REF",
                message="Question reference is duplicated.", question_ref=link.question_ref,
            ))
        seen_refs.add(link.question_ref)
        if link.question_ref not in linked_refs:
            issues.append(QuestionSyllabusMappingValidationIssue(
                severity="error", code="QUESTION_REF_NOT_IN_LINKED_BANK",
                message="Question reference is absent from LinkedQuestionBank.", question_ref=link.question_ref,
            ))
        ids = [item.outcome_id for item in link.mapped_outcomes]
        for item in link.mapped_outcomes:
            if item.confidence < REVIEW_CONFIDENCE:
                issues.append(QuestionSyllabusMappingValidationIssue(
                    severity="error", code="MAPPED_OUTCOME_BELOW_ACCEPTANCE_THRESHOLD",
                    message="Accepted mapped outcomes must have confidence of at least 0.65.",
                    question_ref=link.question_ref, outcome_id=item.outcome_id,
                ))
        if link.primary_outcome_id is not None and link.primary_outcome_id not in ids:
            issues.append(QuestionSyllabusMappingValidationIssue(
                severity="error", code="PRIMARY_OUTCOME_NOT_MAPPED",
                message="Primary outcome is not contained in mapped outcomes.",
                question_ref=link.question_ref, outcome_id=link.primary_outcome_id,
            ))
        for item in link.mapped_outcomes:
            if item.outcome_id not in outcome_index:
                issues.append(QuestionSyllabusMappingValidationIssue(
                    severity="error", code="UNKNOWN_SYLLABUS_OUTCOME_ID",
                    message="Mapped outcome is not in the selected syllabus.",
                    question_ref=link.question_ref, outcome_id=item.outcome_id,
                ))
            elif component and not is_curriculum_level_allowed_for_component(component, item.curriculum_level):
                issues.append(QuestionSyllabusMappingValidationIssue(
                    severity="error", code="OUTCOME_NOT_ALLOWED_FOR_COMPONENT",
                    message="Outcome curriculum level is not allowed for this component.",
                    question_ref=link.question_ref, outcome_id=item.outcome_id,
                ))
        if link.mapping_status in {"mapped", "mapped_multiple"} and not ids:
            issues.append(QuestionSyllabusMappingValidationIssue(
                severity="error", code="MAPPING_STATUS_INCONSISTENT",
                message="Mapped status requires at least one outcome.", question_ref=link.question_ref,
            ))
        if link.mapping_status == "mapped_multiple" and len(ids) < 2:
            issues.append(QuestionSyllabusMappingValidationIssue(
                severity="error", code="MAPPED_MULTIPLE_REQUIRES_MULTIPLE_OUTCOMES",
                message="mapped_multiple requires at least two accepted outcomes.",
                question_ref=link.question_ref,
            ))
        if link.mapping_status == "mapped" and len(ids) != 1:
            issues.append(QuestionSyllabusMappingValidationIssue(
                severity="error", code="MAPPING_STATUS_INCONSISTENT",
                message="mapped requires exactly one accepted outcome.",
                question_ref=link.question_ref,
            ))
        primary = next(
            (item for item in link.mapped_outcomes if item.outcome_id == link.primary_outcome_id),
            None,
        )
        if primary is not None and primary.confidence < REVIEW_CONFIDENCE:
            issues.append(QuestionSyllabusMappingValidationIssue(
                severity="error", code="PRIMARY_OUTCOME_BELOW_ACCEPTANCE_THRESHOLD",
                message="Primary outcome confidence must be at least 0.65.",
                question_ref=link.question_ref, outcome_id=primary.outcome_id,
            ))
        if (
            link.mapping_status == "needs_review"
            and primary is not None
            and primary.confidence >= AUTO_ACCEPT_CONFIDENCE
            and not link.review_reasons
        ):
            issues.append(QuestionSyllabusMappingValidationIssue(
                severity="error", code="HIGH_CONFIDENCE_REVIEW_REASON_MISSING",
                message="High-confidence needs_review mappings require an explicit review reason.",
                question_ref=link.question_ref, outcome_id=primary.outcome_id,
            ))
        if link.mapping_status in {"unmapped", "not_compatible"} and ids:
            issues.append(QuestionSyllabusMappingValidationIssue(
                severity="error", code="MAPPING_STATUS_INCONSISTENT",
                message="Unmapped status cannot contain mapped outcomes.", question_ref=link.question_ref,
            ))
        if link.historical_alignment != (link.year_compatibility == "in_range"):
            issues.append(QuestionSyllabusMappingValidationIssue(
                severity="error", code="HISTORICAL_ALIGNMENT_INCONSISTENT",
                message="Historical alignment conflicts with year compatibility.", question_ref=link.question_ref,
            ))
    if mapping.identity_key != linked.identity_key or mapping.question_source_filename != linked.question_bank_source_filename or mapping.mark_scheme_source_filename != linked.mark_scheme_source_filename:
        issues.append(QuestionSyllabusMappingValidationIssue(
            severity="error", code="MAPPING_SOURCE_IDENTITY_MISMATCH",
            message="Mapping provenance does not match LinkedQuestionBank.",
        ))
    errors = sum(i.severity == "error" for i in issues)
    warnings = sum(i.severity == "warning" for i in issues)
    infos = sum(i.severity == "info" for i in issues)
    return QuestionSyllabusMappingValidationSummary(
        status="fail" if errors else "pass_with_warnings" if warnings else "pass",
        errors=errors, warnings=warnings, infos=infos, issues=issues,
    )


def _summary(links, validation):
    topic_coverage, subtopic_coverage, used = {}, {}, set()
    for link in links:
        for outcome in link.mapped_outcomes:
            used.add(outcome.outcome_id)
            topic_coverage[outcome.topic_number] = topic_coverage.get(outcome.topic_number, 0) + 1
            subtopic_coverage[outcome.subtopic_number] = subtopic_coverage.get(outcome.subtopic_number, 0) + 1
    counts = {status: sum(link.mapping_status == status for link in links) for status in ["mapped", "mapped_multiple", "uncertain", "unmapped", "not_compatible", "needs_review"]}
    warnings_present = any(counts[s] for s in ["uncertain", "unmapped", "not_compatible", "needs_review"])
    status = "fail" if validation.status == "fail" else "pass_with_warnings" if warnings_present or validation.warnings else "pass"
    return QuestionSyllabusMappingSummary(
        status=status, total_question_refs=len(links), mapped_refs=counts["mapped"] + counts["mapped_multiple"],
        multi_mapped_refs=counts["mapped_multiple"], uncertain_refs=counts["uncertain"],
        unmapped_refs=counts["unmapped"], not_compatible_refs=counts["not_compatible"],
        review_refs=counts["needs_review"], syllabus_outcomes_used=len(used),
        topic_coverage=topic_coverage, subtopic_coverage=subtopic_coverage,
    )


def build_question_syllabus_mapping(
    linked: LinkedQuestionBank,
    syllabus: CambridgeSyllabus,
    semantic_results: list[SemanticQuestionMapping | None],
    initial_issues: list[QuestionSyllabusMappingValidationIssue] | None = None,
    question_contexts: dict[str, str] | None = None,
    fallback_refs: set[str] | None = None,
) -> QuestionSyllabusMapping:
    guard = guard_can_map_to_syllabus(linked, syllabus)
    if not guard.allowed or guard.compatibility is None:
        raise ValueError("Guardrail does not allow syllabus mapping.")
    if len(semantic_results) != len(linked.links):
        raise ValueError("Semantic mapping slot count mismatch.")
    outcome_index, _, _ = _syllabus_indexes(syllabus)
    year_compatibility = guard.compatibility.year_compatibility
    issues = list(initial_issues or [])
    contexts = question_contexts or {}
    fallback_refs = fallback_refs or set()
    links = [
        _reconstruct_link(
            source, semantic, outcome_index, year_compatibility, issues,
            contexts.get(source.question_ref), source.question_ref in fallback_refs,
        )
        for source, semantic in zip(linked.links, semantic_results)
    ]
    try:
        question_year = int(linked.year)
    except (TypeError, ValueError):
        question_year = None
    mapping = QuestionSyllabusMapping(
        identity_key=linked.identity_key,
        question_source_filename=linked.question_bank_source_filename,
        mark_scheme_source_filename=linked.mark_scheme_source_filename,
        syllabus_source_filename=syllabus.source_filename,
        syllabus_code=syllabus.syllabus_code,
        syllabus_version=syllabus.syllabus_version,
        syllabus_exam_year_from=syllabus.exam_year_from,
        syllabus_exam_year_to=syllabus.exam_year_to,
        question_exam_year=question_year,
        year_compatibility=year_compatibility,
        historical_alignment=year_compatibility == "in_range",
        component_number=linked.paper_number,
        candidate_route=guard.compatibility.candidate_route,
        links=links,
        summary=QuestionSyllabusMappingSummary(
            status="pass", total_question_refs=len(links), mapped_refs=0,
            multi_mapped_refs=0, uncertain_refs=0, unmapped_refs=0,
            not_compatible_refs=0, review_refs=0, syllabus_outcomes_used=0,
        ),
    )
    mapping.validation = validate_question_syllabus_mapping(mapping, linked, syllabus, issues)
    mapping.summary = _summary(mapping.links, mapping.validation)
    return QuestionSyllabusMapping.model_validate(mapping.model_dump())


def map_linked_question_bank_to_syllabus(
    linked: LinkedQuestionBank,
    syllabus: CambridgeSyllabus,
    question_bank: QuestionBank | None = None,
) -> MappingAttemptResult:
    guard = guard_can_map_to_syllabus(linked, syllabus)
    if not guard.allowed:
        return MappingAttemptResult(
            status="guardrail_failed", message="Guardrails blocked syllabus mapping.", guardrail=guard,
        )
    component = component_for_paper(syllabus, linked.paper_number)
    assert component is not None
    client = create_openai_client()
    question_contexts = (
        build_inherited_question_contexts(question_bank) if question_bank else {}
    )
    evidences = [
        build_question_mapping_evidence(link, question_contexts.get(link.question_ref))
        for link in linked.links
    ]
    try:
        topic_numbers = _topic_classifications(client, evidences, syllabus)
    except Exception:
        logger.exception(
            "Topic classification failed; using deterministic topic fallback."
        )
        topic_numbers = [
            _deterministic_topic_fallback(evidence, syllabus) for evidence in evidences
        ]
    eligible_ids = _eligible_outcome_ids(syllabus, component)
    broad_candidates = _all_eligible_outcomes(syllabus, component)
    semantic_results, issues, fallback_refs = [], [], set()
    for source_link, evidence, topics in zip(linked.links, evidences, topic_numbers):
        if not topics:
            topics = _deterministic_topic_fallback(evidence, syllabus)
        candidates = _candidate_outcomes(topics, syllabus, component)
        try:
            semantic = _map_one_question(client, evidence, candidates)
            if not _has_accepted_selection(semantic, eligible_ids):
                fallback_refs.add(source_link.question_ref)
                semantic = _map_one_question(
                    client, evidence, broad_candidates, broad_fallback=True
                )
            semantic_results.append(semantic)
        except Exception:
            semantic_results.append(None)
            issues.append(QuestionSyllabusMappingValidationIssue(
                severity="warning", code="QUESTION_MAPPING_FAILED",
                message="Question mapping failed and requires review.",
                question_ref=source_link.question_ref,
            ))
    mapping = build_question_syllabus_mapping(
        linked, syllabus, semantic_results, issues,
        question_contexts=question_contexts, fallback_refs=fallback_refs,
    )
    return MappingAttemptResult(
        status="completed", message="Question-to-syllabus mapping completed.",
        guardrail=guard, mapping=mapping,
    )


def question_syllabus_mapping_json(mapping: QuestionSyllabusMapping) -> str:
    return json.dumps(mapping.model_dump(mode="json"), ensure_ascii=False, indent=2)


def save_question_syllabus_mapping(mapping: QuestionSyllabusMapping) -> Path:
    question_stem = Path(mapping.question_source_filename).stem
    question_prefix = re.sub(r"_qp_", "_", question_stem, count=1)
    filename = (
        f"{question_prefix}_to_{mapping.syllabus_code}_"
        f"{mapping.syllabus_exam_year_from}_{mapping.syllabus_exam_year_to}.json"
    )
    destination = MAPPING_PROCESSED_DIR / filename
    try:
        MAPPING_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        destination.write_text(question_syllabus_mapping_json(mapping), encoding="utf-8")
    except OSError as exc:
        raise MappingSaveError(f"Could not save mapping to {destination}.") from exc
    return destination
