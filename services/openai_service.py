import json
import logging
import os
import re
from pathlib import Path
from typing import Annotated, Literal

import openai
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)


logger = logging.getLogger(__name__)


MODEL = "gpt-5.6-terra"
PROCESSED_DIR = Path("data/processed")
MARK_SCHEME_PROCESSED_DIR = PROCESSED_DIR / "mark_schemes"
LINKED_PROCESSED_DIR = PROCESSED_DIR / "linked"
SYLLABUS_PROCESSED_DIR = PROCESSED_DIR / "syllabi"
MAX_REASONABLE_PDF_PAGE = 10_000


class MissingAPIKeyError(RuntimeError):
    pass


class InvalidPDFError(ValueError):
    pass


class AnalysisAPIError(RuntimeError):
    pass


class AnalysisValidationError(RuntimeError):
    pass


class QuestionBankSaveError(RuntimeError):
    pass


class InvalidMarkSchemeError(ValueError):
    pass


class MarkSchemeSaveError(RuntimeError):
    pass


class LinkedQuestionBankSaveError(RuntimeError):
    pass


class UnsupportedSyllabusError(RuntimeError):
    pass


class SyllabusSaveError(RuntimeError):
    pass


class CambridgePaperIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    syllabus_code: str
    year: str
    session_code: str
    paper_number: str
    variant: str

    @property
    def key(self) -> str:
        return "|".join(
            (
                self.syllabus_code,
                self.year,
                self.session_code,
                self.paper_number,
                self.variant,
            )
        )


class CambridgeFilenameMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    original_filename: str
    syllabus_code: str
    year: str
    session_code: str
    session: str
    document_type: Literal["question_paper", "mark_scheme"]
    paper: str
    paper_number: str
    variant: str
    identity_key: str

    @model_validator(mode="after")
    def require_canonical_identity_key(self) -> "CambridgeFilenameMetadata":
        if self.identity_key != self.identity.key:
            raise ValueError("identity_key does not match the Cambridge paper identity.")
        return self

    @property
    def identity(self) -> CambridgePaperIdentity:
        return CambridgePaperIdentity(
            syllabus_code=self.syllabus_code,
            year=self.year,
            session_code=self.session_code,
            paper_number=self.paper_number,
            variant=self.variant,
        )

    @property
    def display_name(self) -> str:
        return (
            f"{self.syllabus_code} {self.session} {self.year} "
            f"Paper {self.paper_number} Variant {self.variant}"
        )


class DocumentMatchResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    is_match: bool
    status: Literal[
        "match",
        "syllabus_mismatch",
        "year_mismatch",
        "session_mismatch",
        "paper_mismatch",
        "variant_mismatch",
        "document_type_mismatch",
        "metadata_unavailable",
    ]
    message: str
    question_paper_key: str | None
    mark_scheme_key: str | None


class MarkSchemeMarkPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str | None = None
    text: str
    marks: int | None = Field(default=None, ge=0)
    alternatives: list[str] = Field(default_factory=list)
    instructions: list[str] = Field(default_factory=list)


class MarkSchemeEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_ref: str
    marks: int | None = Field(default=None, ge=0)
    correct_option: Literal["A", "B", "C", "D"] | None = None
    answer_text: str | None = None
    mark_points: list[MarkSchemeMarkPoint] = Field(default_factory=list)
    selection_rule: str | None = None
    allow_ecf: bool
    has_visual_answer: bool
    source_page: int | None = Field(
        default=None, ge=1, le=MAX_REASONABLE_PDF_PAGE
    )
    extraction_status: Literal["complete", "partial", "needs_review"]

    @field_validator("question_ref")
    @classmethod
    def normalize_question_ref(cls, question_ref: str) -> str:
        return re.sub(r"\s+", "", question_ref)


class MarkSchemeEntryContent(BaseModel):
    """Internal constrained-extraction slot; identity is assigned locally."""

    model_config = ConfigDict(extra="forbid")

    marks: int | None = Field(default=None, ge=0)
    correct_option: Literal["A", "B", "C", "D"] | None = None
    answer_text: str | None = None
    mark_points: list[MarkSchemeMarkPoint] = Field(default_factory=list)
    selection_rule: str | None = None
    allow_ecf: bool
    has_visual_answer: bool
    source_page: int | None = Field(
        default=None, ge=1, le=MAX_REASONABLE_PDF_PAGE
    )
    extraction_status: Literal["complete", "partial", "needs_review"]


class ConstrainedMarkSchemeExtraction(BaseModel):
    """Internal positional response used for matched structured papers."""

    model_config = ConfigDict(extra="forbid")

    paper_type: Literal[
        "structured_theory",
        "structured_practical",
        "practical_planning",
        "other",
    ]
    total_marks: int | None = Field(default=None, ge=0)
    entries: list[MarkSchemeEntryContent]
    general_marking_principles: list[str] = Field(default_factory=list)
    science_marking_principles: list[str] = Field(default_factory=list)


class MarkSchemeAlignmentContext(BaseModel):
    """Compact leaf-only question context for locating mark-scheme rows."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    question_ref: str
    question_text: str
    marks: int


class MarkSchemePaper(BaseModel):
    model_config = ConfigDict(extra="forbid")

    original_filename: str
    syllabus_code: str
    year: str
    session_code: str
    session: str
    paper: str
    paper_number: str
    variant: str
    document_type: Literal["mark_scheme"]
    identity_key: str
    paper_type: Literal[
        "multiple_choice",
        "structured_theory",
        "structured_practical",
        "practical_planning",
        "other",
    ]
    total_marks: int | None = Field(default=None, ge=0)


class MarkSchemeValidationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: Literal["warning", "error"]
    code: str
    message: str
    question_ref: str | None = None
    path: str | None = None


class MarkSchemeValidationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["pass", "pass_with_warnings", "fail"]
    errors: int
    warnings: int
    issues: list[MarkSchemeValidationIssue]


class MarkSchemeStructureCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    applicable: bool
    status: Literal["pass", "fail", "not_applicable"]
    expected_reference_count: int
    extracted_reference_count: int
    matched_reference_count: int
    missing_references: list[str]
    extra_references: list[str]
    mark_mismatches: int
    issues: list[MarkSchemeValidationIssue]


class MarkScheme(BaseModel):
    model_config = ConfigDict(extra="forbid")

    paper: MarkSchemePaper
    entries: list[MarkSchemeEntry]
    general_marking_principles: list[str] = Field(default_factory=list)
    science_marking_principles: list[str] = Field(default_factory=list)
    validation: MarkSchemeValidationSummary | None = None


class MultipleChoiceOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    A: str
    B: str
    C: str
    D: str


class QuestionPart(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1)
    text: str
    marks: int | None = Field(default=None, ge=0)
    source_page: int | None = Field(
        default=None, ge=1, le=MAX_REASONABLE_PDF_PAGE
    )
    subparts: list["QuestionPart"] = Field(default_factory=list)
    extraction_status: Literal["complete", "partial", "needs_review"]

    @field_validator("label")
    @classmethod
    def require_part_label(cls, label: str) -> str:
        label = label.strip()
        if not label:
            raise ValueError("Question part labels cannot be empty.")
        return label

    @model_validator(mode="after")
    def reject_duplicate_subpart_labels(self) -> "QuestionPart":
        labels = [subpart.label.casefold() for subpart in self.subparts]
        if len(labels) != len(set(labels)):
            raise ValueError("Duplicate question part labels at the same level.")
        return self


class QuestionVisual(BaseModel):
    model_config = ConfigDict(extra="forbid")

    visual_type: Literal[
        "diagram",
        "table",
        "graph",
        "apparatus",
        "chemical_structure",
        "particle_diagram",
        "electron_structure",
        "energy_level_diagram",
        "other",
    ]
    source_page: int | None = Field(
        default=None, ge=1, le=MAX_REASONABLE_PDF_PAGE
    )
    description: str
    required_to_answer: bool


class ExtractedQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_number: str = Field(min_length=1)
    source_page: int | None = Field(
        default=None, ge=1, le=MAX_REASONABLE_PDF_PAGE
    )
    topic: str
    subtopic: str | None
    marks: int | None = Field(default=None, ge=0)
    question_type: str
    question_text: str = Field(min_length=1)
    options: MultipleChoiceOptions | None
    has_diagram: bool
    has_table: bool
    has_graph: bool
    has_calculation: bool
    extraction_status: Literal["complete", "partial", "needs_review"]
    question_id: str | None = None
    source_pages: list[
        Annotated[int, Field(ge=1, le=MAX_REASONABLE_PDF_PAGE)]
    ] = Field(default_factory=list)
    parts: list[QuestionPart] = Field(default_factory=list)
    visuals: list[QuestionVisual] = Field(default_factory=list)

    @model_validator(mode="after")
    def synchronize_compatibility_fields(self) -> "ExtractedQuestion":
        if self.source_page is not None and not self.source_pages:
            self.source_pages = [self.source_page]
        part_labels = [part.label.casefold() for part in self.parts]
        if len(part_labels) != len(set(part_labels)):
            raise ValueError("Duplicate question part labels at the same level.")
        visual_types = {visual.visual_type for visual in self.visuals}
        if "graph" in visual_types:
            self.has_graph = True
        if "table" in visual_types:
            self.has_table = True
        if visual_types & {
            "diagram",
            "apparatus",
            "chemical_structure",
            "particle_diagram",
            "electron_structure",
            "energy_level_diagram",
        }:
            self.has_diagram = True
        return self


class QuestionBankPaper(BaseModel):
    model_config = ConfigDict(extra="forbid")

    original_filename: str
    subject: str
    level: str
    syllabus_code: str | None
    year: str | None
    session: str | None
    paper: str | None
    paper_number: str | None = None
    variant: str | None = None
    paper_type: str | None = None
    total_marks: int | None = Field(default=None, ge=0)
    duration_minutes: int | None = Field(default=None, ge=0)
    total_questions: int = Field(ge=0)


class ValidationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: Literal["info", "warning", "error"]
    code: str
    message: str
    question_number: str | None = None
    path: str | None = None


class ValidationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["pass", "pass_with_warnings", "fail"]
    errors: int
    warnings: int
    infos: int
    issues: list[ValidationIssue]
    expected_question_count: int | None
    extracted_question_count: int
    expected_total_marks: int | None
    extracted_total_marks: int | None


class QuestionBank(BaseModel):
    model_config = ConfigDict(extra="forbid")

    paper: QuestionBankPaper
    questions: list[ExtractedQuestion]
    validation: ValidationSummary | None = None

    @model_validator(mode="after")
    def require_questions(self) -> "QuestionBank":
        if not self.questions:
            raise ValueError("No questions were extracted from the paper.")
        question_numbers = [question.question_number for question in self.questions]
        if len(question_numbers) != len(set(question_numbers)):
            raise ValueError("Duplicate question numbers were extracted.")
        question_ids = [
            question.question_id for question in self.questions if question.question_id
        ]
        if len(question_ids) != len(set(question_ids)):
            raise ValueError("Duplicate generated question IDs were found.")
        return self


class QuestionNodeInfo(BaseModel):
    """Internal canonical question node used by the deterministic linker."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    question_ref: str
    question_id: str | None
    question_text: str | None
    marks: int | None
    source_page: int | None
    question_path: str
    has_visual_question: bool | None
    extraction_status: str | None
    options: MultipleChoiceOptions | None = None


class QuestionMarkSchemeLink(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_ref: str
    question_id: str | None
    question_text: str | None
    question_options: MultipleChoiceOptions | None = None
    question_marks: int | None
    mark_scheme_marks: int | None
    marks_match: bool | None
    question_source_page: int | None
    mark_scheme_source_page: int | None
    correct_option: Literal["A", "B", "C", "D"] | None
    answer_text: str | None
    mark_points: list[MarkSchemeMarkPoint] = Field(default_factory=list)
    selection_rule: str | None
    allow_ecf: bool
    has_visual_question: bool | None
    has_visual_answer: bool
    question_extraction_status: str | None
    mark_scheme_extraction_status: str | None
    link_status: Literal[
        "linked",
        "question_only",
        "mark_scheme_only",
        "mark_mismatch",
        "needs_review",
    ]
    question_path: str | None


class LinkSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["pass", "pass_with_warnings", "fail"]
    expected_question_refs: int
    linked_refs: int
    question_only_refs: int
    mark_scheme_only_refs: int
    mark_mismatches: int
    review_items: int


class LinkedQuestionBank(BaseModel):
    model_config = ConfigDict(extra="forbid")

    identity_key: str
    syllabus_code: str
    year: str
    session: str
    paper: str
    paper_number: str
    variant: str
    question_bank_source_filename: str
    mark_scheme_source_filename: str
    links: list[QuestionMarkSchemeLink]
    summary: LinkSummary


class LinkingResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["linked", "identity_mismatch", "duplicate_references"]
    message: str
    linked_question_bank: LinkedQuestionBank | None = None


class SyllabusValidationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: Literal["info", "warning", "error"]
    code: str
    message: str
    path: str | None = None


class SyllabusValidationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["pass", "pass_with_warnings", "fail"]
    errors: int
    warnings: int
    infos: int
    issues: list[SyllabusValidationIssue]


class SyllabusLearningOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome_id: str
    topic_number: str
    subtopic_number: str
    outcome_number: str
    curriculum_level: Literal["core", "supplement"]
    text: str
    source_page: int | None = Field(default=None, ge=1)


class SyllabusSubtopic(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subtopic_number: str
    title: str
    learning_outcomes: list[SyllabusLearningOutcome]
    source_pages: list[Annotated[int, Field(ge=1)]] = Field(default_factory=list)


class SyllabusTopic(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic_number: str
    title: str
    subtopics: list[SyllabusSubtopic]
    source_pages: list[Annotated[int, Field(ge=1)]] = Field(default_factory=list)


class SyllabusAssessmentObjective(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    title: str
    description_points: list[str]


class SyllabusComponent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    paper_number: str
    name: str
    duration_minutes: int | None = Field(default=None, ge=1)
    total_marks: int | None = Field(default=None, ge=0)
    assessment_objectives: list[str]
    candidate_route: Literal["core", "extended", "all"]
    notes: list[str]


class CambridgeSyllabus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    syllabus_code: str
    subject: str
    qualification: str
    syllabus_version: str
    exam_year_from: int
    exam_year_to: int
    sessions: list[str]
    topics: list[SyllabusTopic]
    assessment_objectives: list[SyllabusAssessmentObjective]
    components: list[SyllabusComponent]
    source_filename: str
    validation: SyllabusValidationSummary | None = None


class _SyllabusLearningOutcomeContent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome_number: str
    curriculum_level: Literal["core", "supplement"]
    text: str
    source_page: int | None = Field(default=None, ge=1)


class _SyllabusSubtopicContent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subtopic_number: str
    title: str
    learning_outcomes: list[_SyllabusLearningOutcomeContent]


class _SyllabusTopicContent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic_number: str
    title: str
    subtopics: list[_SyllabusSubtopicContent]


class _CambridgeSyllabusExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    detected_syllabus_code: str | None
    detected_document_type: Literal[
        "syllabus", "grade_descriptions", "practical_guidance", "other"
    ]
    topics: list[_SyllabusTopicContent]
    assessment_objectives: list[SyllabusAssessmentObjective]
    components: list[SyllabusComponent]


EXPECTED_0620_TOPIC_TITLES = {
    "1": "States of matter",
    "2": "Atoms, elements and compounds",
    "3": "Stoichiometry",
    "4": "Electrochemistry",
    "5": "Chemical energetics",
    "6": "Chemical reactions",
    "7": "Acids, bases and salts",
    "8": "The Periodic Table",
    "9": "Metals",
    "10": "Chemistry of the environment",
    "11": "Organic chemistry",
    "12": "Experimental techniques and chemical analysis",
}


def generate_syllabus_outcome_id(
    subtopic_number: str,
    curriculum_level: Literal["core", "supplement"],
    outcome_number: str,
) -> str:
    return (
        f"0620_2023_2025_{subtopic_number}_{curriculum_level}_{outcome_number}"
    )


def _build_cambridge_syllabus(
    extraction: _CambridgeSyllabusExtraction,
    source_filename: str,
) -> CambridgeSyllabus:
    if (
        extraction.detected_syllabus_code != "0620"
        or extraction.detected_document_type != "syllabus"
    ):
        raise UnsupportedSyllabusError(
            "UNSUPPORTED_SYLLABUS_FOR_CURRENT_POC: only the Cambridge IGCSE "
            "Chemistry 0620 syllabus is supported."
        )

    topics: list[SyllabusTopic] = []
    for topic_content in extraction.topics:
        subtopics: list[SyllabusSubtopic] = []
        for subtopic_content in topic_content.subtopics:
            outcomes = [
                SyllabusLearningOutcome(
                    outcome_id=generate_syllabus_outcome_id(
                        subtopic_content.subtopic_number,
                        outcome.curriculum_level,
                        outcome.outcome_number,
                    ),
                    topic_number=topic_content.topic_number,
                    subtopic_number=subtopic_content.subtopic_number,
                    outcome_number=outcome.outcome_number,
                    curriculum_level=outcome.curriculum_level,
                    text=outcome.text,
                    source_page=outcome.source_page,
                )
                for outcome in subtopic_content.learning_outcomes
            ]
            source_pages = sorted(
                {
                    outcome.source_page
                    for outcome in outcomes
                    if outcome.source_page is not None
                }
            )
            subtopics.append(
                SyllabusSubtopic(
                    subtopic_number=subtopic_content.subtopic_number,
                    title=subtopic_content.title,
                    learning_outcomes=outcomes,
                    source_pages=source_pages,
                )
            )
        topic_pages = sorted(
            {page for subtopic in subtopics for page in subtopic.source_pages}
        )
        topics.append(
            SyllabusTopic(
                topic_number=topic_content.topic_number,
                title=topic_content.title,
                subtopics=subtopics,
                source_pages=topic_pages,
            )
        )

    syllabus = CambridgeSyllabus(
        syllabus_code="0620",
        subject="Chemistry",
        qualification="Cambridge IGCSE",
        syllabus_version="2",
        exam_year_from=2023,
        exam_year_to=2025,
        sessions=["June", "November", "March (India only)"],
        topics=topics,
        assessment_objectives=extraction.assessment_objectives,
        components=extraction.components,
        source_filename=Path(source_filename).name,
    )
    syllabus.validation = validate_cambridge_syllabus(syllabus)
    return CambridgeSyllabus.model_validate(syllabus.model_dump())


def validate_cambridge_syllabus(
    syllabus: CambridgeSyllabus,
) -> SyllabusValidationSummary:
    issues: list[SyllabusValidationIssue] = []

    def add(severity: str, code: str, message: str, path: str | None = None) -> None:
        issues.append(
            SyllabusValidationIssue(
                severity=severity, code=code, message=message, path=path
            )
        )

    if syllabus.exam_year_from > syllabus.exam_year_to:
        add("error", "INVALID_EXAM_YEAR_RANGE", "Exam-year range is invalid.")

    seen_topics: set[str] = set()
    seen_subtopics: set[str] = set()
    seen_outcomes: set[str] = set()
    for topic_index, topic in enumerate(syllabus.topics):
        topic_path = f"topics[{topic_index}]"
        if topic.topic_number in seen_topics:
            add(
                "error",
                "DUPLICATE_TOPIC_NUMBER",
                f"Topic number '{topic.topic_number}' is duplicated.",
                topic_path,
            )
        seen_topics.add(topic.topic_number)
        if not topic.title.strip():
            add("error", "BLANK_TOPIC_TITLE", "Topic title is blank.", topic_path)
        elif (
            topic.topic_number in EXPECTED_0620_TOPIC_TITLES
            and topic.title != EXPECTED_0620_TOPIC_TITLES[topic.topic_number]
        ):
            add(
                "error",
                "UNEXPECTED_TOPIC_TITLE",
                (
                    f"Topic {topic.topic_number} must retain the Cambridge title "
                    f"'{EXPECTED_0620_TOPIC_TITLES[topic.topic_number]}'."
                ),
                topic_path,
            )
        for subtopic_index, subtopic in enumerate(topic.subtopics):
            subtopic_path = f"{topic_path}.subtopics[{subtopic_index}]"
            if subtopic.subtopic_number in seen_subtopics:
                add(
                    "error",
                    "DUPLICATE_SUBTOPIC_NUMBER",
                    f"Subtopic number '{subtopic.subtopic_number}' is duplicated.",
                    subtopic_path,
                )
            seen_subtopics.add(subtopic.subtopic_number)
            if not subtopic.title.strip():
                add(
                    "error",
                    "BLANK_SUBTOPIC_TITLE",
                    "Subtopic title is blank.",
                    subtopic_path,
                )
            for outcome_index, outcome in enumerate(subtopic.learning_outcomes):
                outcome_path = f"{subtopic_path}.learning_outcomes[{outcome_index}]"
                if outcome.outcome_id in seen_outcomes:
                    add(
                        "error",
                        "DUPLICATE_OUTCOME_ID",
                        f"Outcome ID '{outcome.outcome_id}' is duplicated.",
                        outcome_path,
                    )
                seen_outcomes.add(outcome.outcome_id)
                if not outcome.text.strip():
                    add(
                        "error",
                        "BLANK_OUTCOME_TEXT",
                        "Learning-outcome text is blank.",
                        outcome_path,
                    )
                expected_id = generate_syllabus_outcome_id(
                    outcome.subtopic_number,
                    outcome.curriculum_level,
                    outcome.outcome_number,
                )
                if outcome.outcome_id != expected_id:
                    add(
                        "error",
                        "OUTCOME_ID_INCONSISTENT",
                        f"Outcome ID should be '{expected_id}'.",
                        outcome_path,
                    )

    expected_topics = set(EXPECTED_0620_TOPIC_TITLES)
    for topic_number in sorted(expected_topics - seen_topics, key=int):
        add(
            "error",
            "EXPECTED_TOPIC_MISSING",
            f"Expected top-level topic {topic_number} is missing.",
        )
    for topic_number in sorted(seen_topics - expected_topics):
        add(
            "warning",
            "UNEXPECTED_TOPIC_NUMBER",
            f"Unexpected top-level topic number '{topic_number}' was extracted.",
        )

    errors = sum(issue.severity == "error" for issue in issues)
    warnings = sum(issue.severity == "warning" for issue in issues)
    infos = sum(issue.severity == "info" for issue in issues)
    status = "fail" if errors else "pass_with_warnings" if warnings else "pass"
    return SyllabusValidationSummary(
        status=status,
        errors=errors,
        warnings=warnings,
        infos=infos,
        issues=issues,
    )


def _canonical_question_node_map(
    question_bank: QuestionBank,
) -> dict[str, QuestionNodeInfo]:
    """Build the ordered canonical mark-bearing node map used across services."""
    nodes: dict[str, QuestionNodeInfo] = {}

    def walk_parts(
        question: ExtractedQuestion,
        question_index: int,
        question_number: str,
        parts: list[QuestionPart],
        parent_ref: str = "",
        parent_path: str = "",
    ) -> None:
        for part_index, part in enumerate(parts):
            label = part.label.strip()
            canonical_label = (
                label if label.startswith("(") and label.endswith(")") else f"({label})"
            )
            part_ref = f"{parent_ref}{canonical_label}"
            part_path = (
                f"{parent_path}.subparts[{part_index}]"
                if parent_path
                else f"questions[{question_index}].parts[{part_index}]"
            )
            if part.subparts:
                walk_parts(
                    question,
                    question_index,
                    question_number,
                    part.subparts,
                    part_ref,
                    part_path,
                )
            elif part.marks is not None:
                question_ref = f"{question_number}{part_ref}"
                base_id = question.question_id or Path(
                    question_bank.paper.original_filename
                ).stem
                nodes[question_ref] = QuestionNodeInfo(
                    question_ref=question_ref,
                    question_id=f"{base_id}:{question_ref}",
                    question_text=part.text,
                    marks=part.marks,
                    source_page=part.source_page,
                    question_path=part_path,
                    has_visual_question=None,
                    extraction_status=part.extraction_status,
                )

    for question_index, question in enumerate(question_bank.questions):
        if question.parts:
            walk_parts(
                question,
                question_index,
                question.question_number,
                question.parts,
            )
        elif question.marks is not None:
            has_visual = bool(
                question.visuals
                or question.has_diagram
                or question.has_table
                or question.has_graph
            )
            nodes[question.question_number] = QuestionNodeInfo(
                question_ref=question.question_number,
                question_id=question.question_id,
                question_text=question.question_text,
                marks=question.marks,
                source_page=question.source_page,
                question_path=f"questions[{question_index}]",
                has_visual_question=has_visual,
                extraction_status=question.extraction_status,
                options=question.options,
            )
    return nodes


def _question_reference_details(
    question_bank: QuestionBank,
) -> dict[str, tuple[int | None, str]]:
    """Map canonical mark-bearing references to marks and question wording."""
    return {
        reference: (node.marks, node.question_text or "")
        for reference, node in _canonical_question_node_map(question_bank).items()
    }


def canonical_question_references(question_bank: QuestionBank) -> set[str]:
    """Return canonical leaf references from the extracted question hierarchy."""
    return set(_question_reference_details(question_bank))


def build_mark_scheme_alignment_context(
    question_bank: QuestionBank,
) -> list[MarkSchemeAlignmentContext]:
    """Return mark-bearing leaves in their original QuestionBank order."""
    return [
        MarkSchemeAlignmentContext(
            question_ref=question_ref,
            question_text=question_text,
            marks=marks,
        )
        for question_ref, (marks, question_text) in _question_reference_details(
            question_bank
        ).items()
        if marks is not None
    ]


def _mark_scheme_reference_context(question_bank: QuestionBank) -> str:
    """Build prompt guidance from a matching paper without exposing its content."""
    canonical_references = sorted(canonical_question_references(question_bank))
    return (
        "\n\nThe matching question paper supplies these valid canonical "
        "mark-bearing leaf references expected in the paper:\n"
        + ", ".join(canonical_references)
        + "\nUse this list only to transcribe visible mark-scheme row references "
        "accurately. Do not infer answers or marking content from it.\n\n"
        "FINAL CANONICAL-REFERENCE COVERAGE CHECK\n"
        "Before returning the extraction, compare every extracted question_ref "
        "with the supplied canonical reference list. Do not skip a canonical "
        "mark-bearing reference when a corresponding mark-scheme row is visible. "
        "Do not duplicate an earlier reference when the next canonical reference "
        "is expected. Preserve consecutive sequences such as (i), (ii), (iii). "
        "If a printed row is ambiguous, use extraction_status=\"needs_review\" "
        "rather than assigning it to the previous reference. Every visible "
        "mark-scheme row should map to the most appropriate supplied canonical "
        "reference. Do not invent a row merely to satisfy the reference list.\n\n"
        "ADJACENT ROWS\n"
        "When two adjacent rows contain a drawing or structure requirement "
        "followed by a reaction-name or reaction-type answer, do not merge them "
        "or assign both to the drawing reference when the canonical hierarchy "
        "contains separate consecutive references."
    )


def _question_bank_identity_key(question_bank: QuestionBank) -> str | None:
    metadata = parse_cambridge_filename(question_bank.paper.original_filename)
    if metadata is None or metadata.document_type != "question_paper":
        return None
    return metadata.identity_key


def create_openai_client() -> OpenAI:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise MissingAPIKeyError(
            "OPENAI_API_KEY is missing. Add it to the project's .env file."
        )
    return OpenAI(api_key=api_key)


def parse_cambridge_filename(filename: str) -> CambridgeFilenameMetadata | None:
    """Parse Cambridge question-paper or mark-scheme filename metadata."""
    original_filename = Path(filename).name
    match = re.fullmatch(
        r"(?P<syllabus>\d{4})_(?P<session>[msw])(?P<year>\d{2})_"
        r"(?P<document_type>qp|ms)_(?P<paper>\d{2})\.pdf",
        original_filename,
        flags=re.IGNORECASE,
    )
    if not match:
        return None

    session_code = match.group("session").lower()
    sessions = {"m": "Feb/Mar", "s": "May/June", "w": "Oct/Nov"}
    document_types = {"qp": "question_paper", "ms": "mark_scheme"}
    syllabus_code = match.group("syllabus")
    year = str(2000 + int(match.group("year")))
    paper = match.group("paper")
    identity = CambridgePaperIdentity(
        syllabus_code=syllabus_code,
        year=year,
        session_code=session_code,
        paper_number=paper[0],
        variant=paper[1],
    )
    return CambridgeFilenameMetadata(
        original_filename=original_filename,
        syllabus_code=syllabus_code,
        year=year,
        session_code=session_code,
        session=sessions[session_code],
        document_type=document_types[match.group("document_type").lower()],
        paper=paper,
        paper_number=paper[0],
        variant=paper[1],
        identity_key=identity.key,
    )


def is_cambridge_question_paper(filename: str) -> bool:
    metadata = parse_cambridge_filename(filename)
    return metadata is not None and metadata.document_type == "question_paper"


def is_cambridge_mark_scheme(filename: str) -> bool:
    metadata = parse_cambridge_filename(filename)
    return metadata is not None and metadata.document_type == "mark_scheme"


def match_cambridge_documents(
    question_paper_metadata: CambridgeFilenameMetadata | None,
    mark_scheme_metadata: CambridgeFilenameMetadata | None,
) -> DocumentMatchResult:
    """Pair parsed Cambridge documents only when their identities match exactly."""
    question_key = (
        question_paper_metadata.identity_key if question_paper_metadata else None
    )
    mark_scheme_key = mark_scheme_metadata.identity_key if mark_scheme_metadata else None

    def result(
        is_match: bool,
        status: Literal[
            "match",
            "syllabus_mismatch",
            "year_mismatch",
            "session_mismatch",
            "paper_mismatch",
            "variant_mismatch",
            "document_type_mismatch",
            "metadata_unavailable",
        ],
        message: str,
    ) -> DocumentMatchResult:
        return DocumentMatchResult(
            is_match=is_match,
            status=status,
            message=message,
            question_paper_key=question_key,
            mark_scheme_key=mark_scheme_key,
        )

    if question_paper_metadata is None or mark_scheme_metadata is None:
        return result(
            False,
            "metadata_unavailable",
            "One or both filenames do not contain supported Cambridge metadata.",
        )
    if (
        question_paper_metadata.document_type != "question_paper"
        or mark_scheme_metadata.document_type != "mark_scheme"
    ):
        return result(
            False,
            "document_type_mismatch",
            "The first document must be a question paper and the second must be a mark scheme.",
        )
    if question_paper_metadata.syllabus_code != mark_scheme_metadata.syllabus_code:
        return result(
            False,
            "syllabus_mismatch",
            f"Syllabus {question_paper_metadata.syllabus_code} does not match syllabus {mark_scheme_metadata.syllabus_code}.",
        )
    if question_paper_metadata.year != mark_scheme_metadata.year:
        return result(
            False,
            "year_mismatch",
            f"Question paper year {question_paper_metadata.year} does not match mark scheme year {mark_scheme_metadata.year}.",
        )
    if question_paper_metadata.session_code != mark_scheme_metadata.session_code:
        return result(
            False,
            "session_mismatch",
            f"Question paper is {question_paper_metadata.session} {question_paper_metadata.year}, but mark scheme is {mark_scheme_metadata.session} {mark_scheme_metadata.year}.",
        )
    if question_paper_metadata.paper_number != mark_scheme_metadata.paper_number:
        return result(
            False,
            "paper_mismatch",
            f"Question paper component {question_paper_metadata.paper_number} does not match mark scheme component {mark_scheme_metadata.paper_number}.",
        )
    if question_paper_metadata.variant != mark_scheme_metadata.variant:
        return result(
            False,
            "variant_mismatch",
            f"Question paper variant {question_paper_metadata.variant} does not match mark scheme variant {mark_scheme_metadata.variant}.",
        )
    return result(
        True,
        "match",
        f"Documents match: {question_paper_metadata.display_name}.",
    )


def _question_id_suffix(question_number: str) -> str:
    """Return a stable, filename-safe question identifier suffix."""
    normalized = question_number.strip().lower()
    if normalized.isdigit():
        return f"q{int(normalized):02d}"
    safe_number = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
    return f"q{safe_number or 'unknown'}"


def _validate_pdf(pdf_path: Path) -> None:
    if pdf_path.suffix.lower() != ".pdf" or not pdf_path.is_file():
        raise InvalidPDFError("The uploaded file is not a PDF.")
    try:
        with pdf_path.open("rb") as pdf_file:
            header = pdf_file.read(1024)
    except OSError as exc:
        raise InvalidPDFError("The uploaded PDF could not be read.") from exc
    if b"%PDF-" not in header:
        raise InvalidPDFError("The uploaded file does not contain a valid PDF header.")


def validate_mark_scheme_against_question_bank(
    mark_scheme: MarkScheme,
    question_bank: QuestionBank,
) -> MarkSchemeStructureCheck:
    """Cross-check references and marks without modifying either extraction."""
    if mark_scheme.paper.identity_key != _question_bank_identity_key(question_bank):
        return MarkSchemeStructureCheck(
            applicable=False,
            status="not_applicable",
            expected_reference_count=0,
            extracted_reference_count=len(mark_scheme.entries),
            matched_reference_count=0,
            missing_references=[],
            extra_references=[],
            mark_mismatches=0,
            issues=[],
        )

    question_details = _question_reference_details(question_bank)
    expected_refs = set(question_details)
    entries_by_ref: dict[str, list[MarkSchemeEntry]] = {}
    for entry in mark_scheme.entries:
        entries_by_ref.setdefault(entry.question_ref, []).append(entry)
    extracted_refs = set(entries_by_ref)
    missing_refs = sorted(
        reference
        for reference, (marks, _) in question_details.items()
        if marks is not None and reference not in extracted_refs
    )
    extra_refs = sorted(extracted_refs - expected_refs)
    issues: list[MarkSchemeValidationIssue] = []
    for reference in extra_refs:
        issues.append(
            MarkSchemeValidationIssue(
                severity="error",
                code="MARK_SCHEME_REF_NOT_IN_QUESTION_PAPER",
                message=(
                    f"Mark-scheme reference '{reference}' does not exist in the "
                    "question-paper hierarchy."
                ),
                question_ref=reference,
            )
        )
    for reference in missing_refs:
        issues.append(
            MarkSchemeValidationIssue(
                severity="error",
                code="MARK_SCHEME_REF_MISSING",
                message=(
                    f"Mark-bearing question-paper reference '{reference}' has no "
                    "mark-scheme entry."
                ),
                question_ref=reference,
            )
        )

    mark_mismatches = 0
    visual_instruction = re.compile(
        r"(?:\b(?:draw|sketch)\b|\bcomplete\b.*\bdiagram\b"
        r"|\bplot\b.*\bgraph\b|\badd\b.*\b(?:line|arrow|label)\b)",
        flags=re.IGNORECASE,
    )
    reaction_name_instruction = re.compile(
        r"\b(?:state|give)\b.*\b(?:name|type)\b.*\breaction\b",
        flags=re.IGNORECASE,
    )
    structural_formula_content = re.compile(
        r"\b(?:displayed|structural)\s+(?:formula|structure)\b",
        flags=re.IGNORECASE,
    )
    for reference in sorted(expected_refs & extracted_refs):
        question_marks, question_text = question_details[reference]
        for entry_index, entry in enumerate(entries_by_ref[reference]):
            if (
                question_marks is not None
                and entry.marks is not None
                and question_marks != entry.marks
            ):
                mark_mismatches += 1
                issues.append(
                    MarkSchemeValidationIssue(
                        severity="error",
                        code="QUESTION_MARK_SCHEME_MARK_MISMATCH",
                        message=(
                            f"Question paper allocates {question_marks} marks to "
                            f"'{reference}', but the mark-scheme entry allocates "
                            f"{entry.marks}."
                        ),
                        question_ref=reference,
                        path=f"entries[{entry_index}]",
                    )
                )
            if visual_instruction.search(question_text) and not entry.has_visual_answer:
                issues.append(
                    MarkSchemeValidationIssue(
                        severity="warning",
                        code="MARK_SCHEME_CONTENT_ALIGNMENT_SUSPICIOUS",
                        message=(
                            "Question wording explicitly requests a drawing or "
                            "diagram, but the matched mark-scheme entry is not "
                            "classified as a visual answer."
                        ),
                        question_ref=reference,
                    )
                )
            entry_content = " ".join(
                [entry.answer_text or ""]
                + [point.text for point in entry.mark_points]
            )
            if (
                reaction_name_instruction.search(question_text)
                and entry.has_visual_answer
                and structural_formula_content.search(entry_content)
            ):
                issues.append(
                    MarkSchemeValidationIssue(
                        severity="warning",
                        code="MARK_SCHEME_CONTENT_ALIGNMENT_SUSPICIOUS",
                        message=(
                            "Question wording asks for a reaction name or type, "
                            "but the matched entry is classified as a visual "
                            "structural-formula answer."
                        ),
                        question_ref=reference,
                    )
                )

    has_errors = any(issue.severity == "error" for issue in issues)
    return MarkSchemeStructureCheck(
        applicable=True,
        status="fail" if has_errors else "pass",
        expected_reference_count=len(expected_refs),
        extracted_reference_count=len(mark_scheme.entries),
        matched_reference_count=len(expected_refs & extracted_refs),
        missing_references=missing_refs,
        extra_references=extra_refs,
        mark_mismatches=mark_mismatches,
        issues=issues,
    )


def validate_mark_scheme(
    mark_scheme: MarkScheme,
    question_bank: QuestionBank | None = None,
) -> MarkSchemeValidationSummary:
    """Run lightweight local validation without modifying extracted entries."""
    issues: list[MarkSchemeValidationIssue] = []
    seen_refs: set[str] = set()
    for entry_index, entry in enumerate(mark_scheme.entries):
        path = f"entries[{entry_index}]"
        if not entry.question_ref:
            issues.append(
                MarkSchemeValidationIssue(
                    severity="error",
                    code="QUESTION_REF_MISSING",
                    message="Mark-scheme entry has no question reference.",
                    path=path,
                )
            )
        elif entry.question_ref in seen_refs:
            issues.append(
                MarkSchemeValidationIssue(
                    severity="error",
                    code="QUESTION_REF_DUPLICATE",
                    message=f"Question reference '{entry.question_ref}' is duplicated.",
                    question_ref=entry.question_ref,
                    path=path,
                )
            )
        seen_refs.add(entry.question_ref)
        if (
            mark_scheme.paper.paper_type == "multiple_choice"
            and entry.correct_option is None
        ):
            issues.append(
                MarkSchemeValidationIssue(
                    severity="warning",
                    code="MCQ_CORRECT_OPTION_MISSING",
                    message="Multiple-choice mark-scheme entry has no correct option.",
                    question_ref=entry.question_ref or None,
                    path=f"{path}.correct_option",
                )
            )

    if mark_scheme.paper.total_marks is not None:
        known_entry_marks = [
            entry.marks for entry in mark_scheme.entries if entry.marks is not None
        ]
        if len(known_entry_marks) != len(mark_scheme.entries):
            issues.append(
                MarkSchemeValidationIssue(
                    severity="warning",
                    code="MARK_SCHEME_MARKS_INCOMPLETE",
                    message=(
                        "One or more entry marks are missing; the mark-scheme total "
                        "cannot be reconciled."
                    ),
                )
            )
        else:
            extracted_total = sum(known_entry_marks)
            if extracted_total != mark_scheme.paper.total_marks:
                issues.append(
                    MarkSchemeValidationIssue(
                        severity="error",
                        code="MARK_SCHEME_TOTAL_MISMATCH",
                        message=(
                            f"Mark-scheme total is {mark_scheme.paper.total_marks}, "
                            f"but entry marks total {extracted_total}."
                        ),
                    )
                )

    if question_bank is not None:
        structure_check = validate_mark_scheme_against_question_bank(
            mark_scheme, question_bank
        )
        if structure_check.applicable:
            issues.extend(structure_check.issues)

    errors = sum(issue.severity == "error" for issue in issues)
    warnings = sum(issue.severity == "warning" for issue in issues)
    if errors:
        status: Literal["pass", "pass_with_warnings", "fail"] = "fail"
    elif warnings:
        status = "pass_with_warnings"
    else:
        status = "pass"
    return MarkSchemeValidationSummary(
        status=status,
        errors=errors,
        warnings=warnings,
        issues=issues,
    )


def _apply_mark_scheme_metadata(
    mark_scheme: MarkScheme,
    metadata: CambridgeFilenameMetadata,
    question_bank: QuestionBank | None = None,
) -> MarkScheme:
    """Replace filename-derived fields with deterministic local metadata."""
    extracted_paper = mark_scheme.paper
    mark_scheme.paper = MarkSchemePaper(
        original_filename=metadata.original_filename,
        syllabus_code=metadata.syllabus_code,
        year=metadata.year,
        session_code=metadata.session_code,
        session=metadata.session,
        paper=metadata.paper,
        paper_number=metadata.paper_number,
        variant=metadata.variant,
        document_type="mark_scheme",
        identity_key=metadata.identity_key,
        paper_type=extracted_paper.paper_type,
        total_marks=extracted_paper.total_marks,
    )
    mark_scheme = MarkScheme.model_validate(mark_scheme.model_dump())
    mark_scheme.validation = validate_mark_scheme(mark_scheme, question_bank)
    return MarkScheme.model_validate(mark_scheme.model_dump())


def _uses_reference_constrained_extraction(
    metadata: CambridgeFilenameMetadata,
    question_bank: QuestionBank | None,
) -> bool:
    return bool(
        question_bank is not None
        and _question_bank_identity_key(question_bank) == metadata.identity_key
        and metadata.paper_number in {"4", "6"}
    )


def _reconstruct_constrained_mark_scheme(
    extraction: ConstrainedMarkSchemeExtraction,
    alignment_context: list[MarkSchemeAlignmentContext],
    metadata: CambridgeFilenameMetadata,
) -> MarkScheme:
    expected_count = len(alignment_context)
    extracted_count = len(extraction.entries)
    if extracted_count != expected_count:
        raise AnalysisValidationError(
            "CONSTRAINED_ENTRY_COUNT_MISMATCH: "
            f"expected {expected_count} entry-content slots, received "
            f"{extracted_count}."
        )

    entries = [
        MarkSchemeEntry(
            question_ref=context.question_ref,
            **content.model_dump(),
        )
        for context, content in zip(alignment_context, extraction.entries)
    ]
    return MarkScheme(
        paper=MarkSchemePaper(
            original_filename=metadata.original_filename,
            syllabus_code=metadata.syllabus_code,
            year=metadata.year,
            session_code=metadata.session_code,
            session=metadata.session,
            paper=metadata.paper,
            paper_number=metadata.paper_number,
            variant=metadata.variant,
            document_type="mark_scheme",
            identity_key=metadata.identity_key,
            paper_type=extraction.paper_type,
            total_marks=extraction.total_marks,
        ),
        entries=entries,
        general_marking_principles=extraction.general_marking_principles,
        science_marking_principles=extraction.science_marking_principles,
    )


def _constrained_mark_scheme_prompt(
    metadata: CambridgeFilenameMetadata,
    alignment_context: list[MarkSchemeAlignmentContext],
) -> str:
    compact_context = json.dumps(
        [item.model_dump() for item in alignment_context],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"""
Extract marking content from this Cambridge structured mark scheme using the
ordered alignment slots below. Return exactly ONE entry-content object for EACH
slot, in EXACTLY the same order. Return {len(alignment_context)} entry-content
objects. Do not return question references yourself; local deterministic code
assigns every question_ref after parsing.

ORDERED LEAF ALIGNMENT CONTEXT
{compact_context}

The question text and marks are alignment context only. Do not answer from the
question text, infer missing mark-scheme content, or use chemistry knowledge. Use
them only to identify which printed mark-scheme row belongs to each slot. The mark
scheme is the sole source of answer and marking content.

For every slot, locate its corresponding printed row and extract only content
belonging to that row. Follow row boundaries, table alignment, and adjacent printed
labels carefully. Never borrow content from the previous or next row, move content
between slots, or select nearby content because it seems scientifically plausible.
Do not merge adjacent rows. If a row is difficult or visually ambiguous, retain
the slot, use null or empty content where necessary, and set
extraction_status="needs_review". Never skip a slot and never fabricate content.

Preserve visible marks, concise answer wording, independently creditable mark
points, codes such as M1/A1/B1, alternatives, selection rules, ECF instructions,
and source_page. Chemical equations and formulae are normally textual. Set
has_visual_answer=true when credit depends on a drawing, sketch, graph, diagram,
structure, line, arrow, or label, unless the row clearly awards only text.

Extract general_marking_principles and science_marking_principles separately; do
not duplicate them in entry slots. Determine visible total_marks and paper_type.
The deterministic document identity is {metadata.identity_key}. Do not return the
public MarkScheme model and do not add question_ref fields to entry-content slots.
""".strip()


def _reject_clearly_unsupported_syllabus_filename(filename: str) -> None:
    candidate_codes = re.findall(r"(?<!\d)([09]\d{3})(?!\d)", Path(filename).name)
    if candidate_codes and "0620" not in candidate_codes:
        raise UnsupportedSyllabusError(
            "UNSUPPORTED_SYLLABUS_FOR_CURRENT_POC: only syllabus 0620 is "
            "supported by the current POC."
        )


def extract_cambridge_syllabus(
    pdf_path: Path,
    original_filename: str | None = None,
) -> CambridgeSyllabus:
    """Extract the canonical 0620 2023-2025 syllabus taxonomy."""
    source_filename = original_filename or pdf_path.name
    _reject_clearly_unsupported_syllabus_filename(source_filename)
    _validate_pdf(pdf_path)
    client = create_openai_client()
    uploaded_file_id: str | None = None
    canonical_topics = "\n".join(
        f"{number} {title}" for number, title in EXPECTED_0620_TOPIC_TITLES.items()
    )
    prompt = f"""
Extract the Cambridge IGCSE Chemistry 0620 syllabus for examinations in 2023,
2024 and 2025, Version 2. First classify the uploaded document. Set
detected_document_type="syllabus" only for the actual syllabus, not grade
descriptions, managing-practicals guidance, or another supporting publication.
Set detected_syllabus_code from the document. Do not treat 9701 or any other
syllabus as 0620.

The primary taxonomy is only the numbered SUBJECT CONTENT section. It must contain
these source-defined top-level topics, preserving their numbers and titles:
{canonical_topics}

For each topic, extract only its printed numbered subtopics and their learning
outcomes. Preserve Cambridge wording, scientific notation, outcome numbering, and
physical PDF source_page. Keep Core and Supplement outcomes as separate objects
with curriculum_level="core" or "supplement". Do not assume every subtopic has
both levels. Do not paraphrase unnecessarily, invent missing outcomes, create
empty fake outcomes, or turn practical-assessment guidance into extra topics.

Do not generate outcome IDs; local code assigns them deterministically. Extract
the three assessment objectives AO1, AO2 and AO3 with their printed titles and
description bullet points, but do not map outcomes to assessment objectives.

Extract the printed component structure for Papers 1 through 6, including name,
duration_minutes, total_marks, assessment-objective codes, candidate route, and
concise notes. Reconcile these values only against the uploaded source. Use
candidate_route="all" for practical components taken by all candidates. Use null
when duration or marks cannot be read confidently. The source PDF remains the sole
authority; do not use question papers, mark schemes, grade descriptions, or
external knowledge to fill missing content.
""".strip()

    try:
        with pdf_path.open("rb") as pdf_file:
            uploaded = client.files.create(file=pdf_file, purpose="user_data")
        uploaded_file_id = uploaded.id
        response = client.responses.parse(
            model=MODEL,
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_file", "file_id": uploaded_file_id},
                        {"type": "input_text", "text": prompt},
                    ],
                }
            ],
            text_format=_CambridgeSyllabusExtraction,
        )
        if response.output_parsed is None:
            raise AnalysisValidationError(
                "OpenAI returned no structured syllabus data."
            )
        extraction = _CambridgeSyllabusExtraction.model_validate(
            response.output_parsed
        )
        return _build_cambridge_syllabus(extraction, source_filename)
    except (AnalysisValidationError, UnsupportedSyllabusError):
        raise
    except ValidationError as exc:
        raise AnalysisValidationError(
            "OpenAI returned data that did not match the syllabus schema."
        ) from exc
    except openai.APIError as exc:
        raise AnalysisAPIError(
            "OpenAI could not extract the syllabus. Please try again later."
        ) from exc
    except OSError as exc:
        raise InvalidPDFError("The uploaded syllabus PDF could not be read.") from exc
    finally:
        if uploaded_file_id:
            try:
                client.files.delete(uploaded_file_id)
            except openai.APIError:
                pass


def extract_mark_scheme(
    pdf_path: Path,
    original_filename: str,
    question_bank: QuestionBank | None = None,
) -> MarkScheme:
    """Extract a mark scheme, optionally constrained by a matching question paper."""
    metadata = parse_cambridge_filename(original_filename)
    if metadata is None:
        raise InvalidMarkSchemeError(
            "The filename does not contain supported Cambridge mark-scheme metadata."
        )
    if metadata.document_type != "mark_scheme":
        raise InvalidMarkSchemeError("The selected file is not a Cambridge mark scheme.")
    _validate_pdf(pdf_path)

    matching_question_bank = None
    if (
        question_bank is not None
        and _question_bank_identity_key(question_bank) == metadata.identity_key
    ):
        matching_question_bank = question_bank
    reference_context = ""
    if matching_question_bank is not None:
        reference_context = _mark_scheme_reference_context(matching_question_bank)

    constrained_mode = _uses_reference_constrained_extraction(
        metadata, question_bank
    )
    alignment_context = (
        build_mark_scheme_alignment_context(question_bank)
        if constrained_mode and question_bank is not None
        else []
    )

    client = create_openai_client()
    uploaded_file_id: str | None = None
    prompt = f"""
Extract the marking requirements from the uploaded Cambridge mark scheme. Do not
extract or generate student answers. The deterministic filename metadata is:
syllabus={metadata.syllabus_code}, year={metadata.year},
session_code={metadata.session_code}, session={metadata.session},
paper={metadata.paper}, paper_number={metadata.paper_number},
variant={metadata.variant}, document_type=mark_scheme,
identity_key={metadata.identity_key}. Copy these values into paper metadata; they
will also be reconciled locally. Determine only paper_type and visible total_marks.

Preserve every question reference exactly in canonical Cambridge form, for example
1, 1(a), 1(a)(i), or 4(d)(ii). Normalize whitespace only. Read each printed
question reference independently and preserve roman numerals exactly; never copy
the previous row's reference automatically. When consecutive rows are (i), (ii),
and (iii), preserve each separately. Before returning, check for accidental
duplicate question_ref values. Return a duplicate only when the source genuinely
prints the same reference more than once. If a printed reference is genuinely
unclear, do not repair or guess its hierarchy: preserve what is legible and use
extraction_status="needs_review". Never invent missing hierarchy or fake
references. Do not merge separate rows, create entries from page fragments, or
split one Cambridge row into unrelated entries.

For Paper 2 multiple-choice mark schemes, create exactly one MarkSchemeEntry per
numbered question. Put A, B, C, or D in correct_option, normally copy it to
answer_text, and leave mark_points empty unless additional explicit guidance is
present. A document containing 40 questions should normally produce 40 entries.

For structured theory and practical mark schemes, preserve the printed answer or
marking wording faithfully and compactly. Preserve explicit M1, M2, M3, A1, B1,
and similar codes. Create separate mark_points only for independently creditable
criteria clearly supported by the source; do not split prose arbitrarily. Preserve
marks exactly when attributable, otherwise use null.

Preserve explicit acceptable alternatives without inventing any. A slash may show
alternatives but does not always do so, so interpret it only in context. For lists
such as "any two from", keep every acceptable point separately and set
selection_rule to the printed rule rather than implying every point is required.
Capture question-specific instructions such as allow ecf, ignore, AND, OR, max 4,
and any two/three/six from in selection_rule, allow_ecf, or mark-point instructions
as appropriate. Do not overinterpret them.

Keep general_marking_principles and science_marking_principles separate from
question-specific entries. Preserve concise faithful wording for principles that
are actually present, including contradiction, spelling, error-carried-forward,
list, calculation, and chemical-equation guidance. Do not duplicate these generic
principles into entries. Use empty lists when those sections are absent.

Chemical equations, ionic equations, formulae, mathematical or symbolic
expressions, and calculations must be extracted as text or scientific notation
when legible. They are not visual answers solely because they are typeset or
rendered as an image in the PDF. Balancing a chemical equation, writing an ionic
equation, giving a compound formula, a numerical calculation, or a symbolic
expression normally has has_visual_answer=false.

Set has_visual_answer=true when correctness depends on candidate-produced geometry
or layout, such as drawing a displayed structural formula, dot-and-cross diagram,
or polymer structure; completing an energy-level diagram; drawing or extending a
graph; or adding an arrow or label to apparatus. Describe the visible marking
requirement in answer_text or mark_points; do not crop, save, redraw, or generate
an image. If essential visual criteria cannot be represented confidently in text,
use extraction_status="needs_review".

If the corresponding question wording explicitly asks the candidate to draw,
sketch, complete a diagram, plot a graph, or add a line, arrow, or label, the
matched mark-scheme entry should normally have has_visual_answer=true unless the
mark scheme clearly awards only a textual criterion.

source_page is the physical PDF page starting at 1. Do not invent page numbers,
answers, alternatives, instructions, marks, or references. Use null and empty
lists when information is absent. Use extraction_status="complete" only when the
entry is confidently captured, "partial" for minor omissions, and "needs_review"
for important ambiguity. Set validation=null because validation is added locally.
{reference_context}
""".strip()
    response_format: type[MarkScheme] | type[ConstrainedMarkSchemeExtraction]
    if constrained_mode:
        prompt = _constrained_mark_scheme_prompt(metadata, alignment_context)
        response_format = ConstrainedMarkSchemeExtraction
    else:
        response_format = MarkScheme

    try:
        with pdf_path.open("rb") as pdf_file:
            uploaded = client.files.create(file=pdf_file, purpose="user_data")
        uploaded_file_id = uploaded.id
        response = client.responses.parse(
            model=MODEL,
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_file", "file_id": uploaded_file_id},
                        {"type": "input_text", "text": prompt},
                    ],
                }
            ],
            text_format=response_format,
        )
        if response.output_parsed is None:
            raise AnalysisValidationError(
                "OpenAI returned no structured mark-scheme data."
            )
        if constrained_mode:
            constrained_extraction = ConstrainedMarkSchemeExtraction.model_validate(
                response.output_parsed
            )
            mark_scheme = _reconstruct_constrained_mark_scheme(
                constrained_extraction, alignment_context, metadata
            )
        else:
            mark_scheme = MarkScheme.model_validate(response.output_parsed)
        return _apply_mark_scheme_metadata(
            mark_scheme, metadata, matching_question_bank
        )
    except AnalysisValidationError:
        raise
    except ValidationError as exc:
        raise AnalysisValidationError(
            "OpenAI returned data that did not match the mark-scheme schema."
        ) from exc
    except openai.APIError as exc:
        raise AnalysisAPIError(
            "OpenAI could not extract the mark scheme. Please try again later."
        ) from exc
    except OSError as exc:
        raise InvalidPDFError("The uploaded mark-scheme PDF could not be read.") from exc
    finally:
        if uploaded_file_id:
            try:
                client.files.delete(uploaded_file_id)
            except openai.APIError:
                pass


def mark_scheme_json(mark_scheme: MarkScheme) -> str:
    return json.dumps(
        mark_scheme.model_dump(mode="json"), ensure_ascii=False, indent=2
    )


def link_question_bank_and_mark_scheme(
    question_bank: QuestionBank,
    mark_scheme: MarkScheme,
) -> LinkingResult:
    """Associate immutable extraction data by exact deterministic reference."""
    question_identity = _question_bank_identity_key(question_bank)
    if question_identity != mark_scheme.paper.identity_key:
        return LinkingResult(
            status="identity_mismatch",
            message="Question-paper and mark-scheme identity keys do not match.",
        )

    question_nodes = _canonical_question_node_map(question_bank)
    mark_scheme_entries: dict[str, MarkSchemeEntry] = {}
    duplicate_refs: set[str] = set()
    for entry in mark_scheme.entries:
        if entry.question_ref in mark_scheme_entries:
            duplicate_refs.add(entry.question_ref)
        else:
            mark_scheme_entries[entry.question_ref] = entry
    if duplicate_refs:
        return LinkingResult(
            status="duplicate_references",
            message=(
                "Cannot link duplicate mark-scheme references: "
                + ", ".join(sorted(duplicate_refs))
            ),
        )

    links: list[QuestionMarkSchemeLink] = []
    for question_ref, node in question_nodes.items():
        entry = mark_scheme_entries.get(question_ref)
        if entry is None:
            links.append(
                QuestionMarkSchemeLink(
                    question_ref=question_ref,
                    question_id=node.question_id,
                    question_text=node.question_text,
                    question_options=node.options,
                    question_marks=node.marks,
                    mark_scheme_marks=None,
                    marks_match=None,
                    question_source_page=node.source_page,
                    mark_scheme_source_page=None,
                    correct_option=None,
                    answer_text=None,
                    selection_rule=None,
                    allow_ecf=False,
                    has_visual_question=node.has_visual_question,
                    has_visual_answer=False,
                    question_extraction_status=node.extraction_status,
                    mark_scheme_extraction_status=None,
                    link_status="question_only",
                    question_path=node.question_path,
                )
            )
            continue

        marks_match = (
            node.marks == entry.marks
            if node.marks is not None and entry.marks is not None
            else None
        )
        if marks_match is False:
            link_status = "mark_mismatch"
        elif (
            node.extraction_status == "needs_review"
            or entry.extraction_status == "needs_review"
        ):
            link_status = "needs_review"
        else:
            link_status = "linked"
        links.append(
            QuestionMarkSchemeLink(
                question_ref=question_ref,
                question_id=node.question_id,
                question_text=node.question_text,
                question_options=node.options,
                question_marks=node.marks,
                mark_scheme_marks=entry.marks,
                marks_match=marks_match,
                question_source_page=node.source_page,
                mark_scheme_source_page=entry.source_page,
                correct_option=entry.correct_option,
                answer_text=entry.answer_text,
                mark_points=entry.mark_points,
                selection_rule=entry.selection_rule,
                allow_ecf=entry.allow_ecf,
                has_visual_question=node.has_visual_question,
                has_visual_answer=entry.has_visual_answer,
                question_extraction_status=node.extraction_status,
                mark_scheme_extraction_status=entry.extraction_status,
                link_status=link_status,
                question_path=node.question_path,
            )
        )

    for question_ref, entry in mark_scheme_entries.items():
        if question_ref in question_nodes:
            continue
        links.append(
            QuestionMarkSchemeLink(
                question_ref=question_ref,
                question_id=None,
                question_text=None,
                question_marks=None,
                mark_scheme_marks=entry.marks,
                marks_match=None,
                question_source_page=None,
                mark_scheme_source_page=entry.source_page,
                correct_option=entry.correct_option,
                answer_text=entry.answer_text,
                mark_points=entry.mark_points,
                selection_rule=entry.selection_rule,
                allow_ecf=entry.allow_ecf,
                has_visual_question=None,
                has_visual_answer=entry.has_visual_answer,
                question_extraction_status=None,
                mark_scheme_extraction_status=entry.extraction_status,
                link_status="mark_scheme_only",
                question_path=None,
            )
        )

    question_only = sum(link.link_status == "question_only" for link in links)
    mark_scheme_only = sum(
        link.link_status == "mark_scheme_only" for link in links
    )
    mark_mismatches = sum(
        link.link_status == "mark_mismatch" for link in links
    )
    review_items = sum(link.link_status == "needs_review" for link in links)
    linked_refs = sum(
        link.link_status in {"linked", "mark_mismatch", "needs_review"}
        for link in links
    )
    if question_only or mark_scheme_only or mark_mismatches:
        summary_status = "fail"
    elif review_items:
        summary_status = "pass_with_warnings"
    else:
        summary_status = "pass"

    linked_bank = LinkedQuestionBank(
        identity_key=mark_scheme.paper.identity_key,
        syllabus_code=mark_scheme.paper.syllabus_code,
        year=mark_scheme.paper.year,
        session=mark_scheme.paper.session,
        paper=mark_scheme.paper.paper,
        paper_number=mark_scheme.paper.paper_number,
        variant=mark_scheme.paper.variant,
        question_bank_source_filename=question_bank.paper.original_filename,
        mark_scheme_source_filename=mark_scheme.paper.original_filename,
        links=links,
        summary=LinkSummary(
            status=summary_status,
            expected_question_refs=len(question_nodes),
            linked_refs=linked_refs,
            question_only_refs=question_only,
            mark_scheme_only_refs=mark_scheme_only,
            mark_mismatches=mark_mismatches,
            review_items=review_items,
        ),
    )
    return LinkingResult(
        status="linked",
        message="Question paper and mark scheme linked deterministically.",
        linked_question_bank=linked_bank,
    )


def linked_question_bank_json(linked_bank: LinkedQuestionBank) -> str:
    return json.dumps(
        linked_bank.model_dump(mode="json"), ensure_ascii=False, indent=2
    )


def cambridge_syllabus_json(syllabus: CambridgeSyllabus) -> str:
    return json.dumps(
        syllabus.model_dump(mode="json"), ensure_ascii=False, indent=2
    )


def save_cambridge_syllabus(syllabus: CambridgeSyllabus) -> Path:
    destination = SYLLABUS_PROCESSED_DIR / (
        f"{syllabus.syllabus_code}_{syllabus.exam_year_from}_"
        f"{syllabus.exam_year_to}.json"
    )
    try:
        SYLLABUS_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            cambridge_syllabus_json(syllabus), encoding="utf-8"
        )
    except OSError as exc:
        raise SyllabusSaveError(
            f"Could not save the syllabus to {destination}."
        ) from exc
    return destination


def save_linked_question_bank(linked_bank: LinkedQuestionBank) -> Path:
    question_stem = Path(linked_bank.question_bank_source_filename).stem
    linked_stem = re.sub(r"_qp_", "_", question_stem, count=1)
    destination = LINKED_PROCESSED_DIR / f"{linked_stem}_linked.json"
    try:
        LINKED_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            linked_question_bank_json(linked_bank), encoding="utf-8"
        )
    except OSError as exc:
        raise LinkedQuestionBankSaveError(
            f"Could not save the linked question bank to {destination}."
        ) from exc
    return destination


def save_mark_scheme(mark_scheme: MarkScheme) -> Path:
    """Save mark-scheme JSON separately from question-bank JSON."""
    filename = f"{Path(mark_scheme.paper.original_filename).stem}.json"
    destination = MARK_SCHEME_PROCESSED_DIR / filename
    try:
        MARK_SCHEME_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        destination.write_text(mark_scheme_json(mark_scheme), encoding="utf-8")
    except OSError as exc:
        raise MarkSchemeSaveError(
            f"Could not save the mark scheme to {destination}."
        ) from exc
    return destination


def _apply_filename_metadata(
    bank: QuestionBank, original_filename: str
) -> QuestionBank:
    bank.paper.original_filename = Path(original_filename).name
    metadata = parse_cambridge_filename(original_filename)
    if metadata:
        bank.paper.syllabus_code = metadata.syllabus_code
        bank.paper.year = metadata.year
        bank.paper.session = metadata.session
        bank.paper.paper = metadata.paper
        bank.paper.paper_number = metadata.paper_number
        bank.paper.variant = metadata.variant
        prefix = (
            f"{metadata.syllabus_code}_{metadata.session_code}"
            f"{metadata.year[-2:]}_{metadata.paper}"
        )
        for question in bank.questions:
            question.question_id = (
                f"{prefix}_{_question_id_suffix(question.question_number)}"
            )
    bank = QuestionBank.model_validate(bank.model_dump())
    bank.validation = validate_question_bank(bank)
    return QuestionBank.model_validate(bank.model_dump())


def _leaf_marks(parts: list[QuestionPart]) -> tuple[int, bool]:
    """Return the sum of known leaf marks and whether every leaf has marks."""
    total = 0
    complete = True
    for part in parts:
        if part.subparts:
            child_total, child_complete = _leaf_marks(part.subparts)
            total += child_total
            complete = complete and child_complete
        elif part.marks is None:
            complete = False
        else:
            total += part.marks
    return total, complete


def _add_issue(
    issues: list[ValidationIssue],
    severity: Literal["info", "warning", "error"],
    code: str,
    message: str,
    question_number: str | None = None,
    path: str | None = None,
) -> None:
    issues.append(
        ValidationIssue(
            severity=severity,
            code=code,
            message=message,
            question_number=question_number,
            path=path,
        )
    )


def _validate_part_tree(
    parts: list[QuestionPart],
    question: ExtractedQuestion,
    question_index: int,
    issues: list[ValidationIssue],
    path_prefix: str,
) -> None:
    seen_labels: set[str] = set()
    for part_index, part in enumerate(parts):
        path = f"{path_prefix}[{part_index}]"
        normalized_label = part.label.strip().casefold()
        if not normalized_label:
            _add_issue(
                issues,
                "error",
                "PART_LABEL_INVALID",
                "Question part label is empty.",
                question.question_number,
                path,
            )
        elif normalized_label in seen_labels:
            _add_issue(
                issues,
                "error",
                "PART_LABEL_DUPLICATE",
                f"Duplicate sibling part label '{part.label}'.",
                question.question_number,
                path,
            )
        seen_labels.add(normalized_label)
        if (
            part.source_page is not None
            and question.source_pages
            and part.source_page not in question.source_pages
        ):
            _add_issue(
                issues,
                "warning",
                "PART_PAGE_OUTSIDE_QUESTION_RANGE",
                f"Part page {part.source_page} is not in the question source pages.",
                question.question_number,
                path,
            )
        _validate_part_tree(
            part.subparts,
            question,
            question_index,
            issues,
            f"{path}.subparts",
        )


def validate_question_bank(bank: QuestionBank) -> ValidationSummary:
    """Validate and safely reconcile an extracted question bank without API calls."""
    issues: list[ValidationIssue] = []
    expected_questions = bank.paper.total_questions
    extracted_questions = len(bank.questions)
    if expected_questions != extracted_questions:
        _add_issue(
            issues,
            "error",
            "QUESTION_COUNT_MISMATCH",
            f"Paper reports {expected_questions} questions but {extracted_questions} were extracted.",
        )

    question_numbers: dict[str, int] = {}
    question_ids: dict[str, int] = {}
    for question_index, question in enumerate(bank.questions):
        question_path = f"questions[{question_index}]"
        if question.question_number in question_numbers:
            _add_issue(
                issues,
                "error",
                "QUESTION_NUMBER_DUPLICATE",
                f"Question number '{question.question_number}' is duplicated.",
                question.question_number,
                question_path,
            )
        question_numbers[question.question_number] = question_index
        if question.question_id:
            if question.question_id in question_ids:
                _add_issue(
                    issues,
                    "error",
                    "QUESTION_ID_DUPLICATE",
                    f"Question ID '{question.question_id}' is duplicated.",
                    question.question_number,
                    question_path,
                )
            question_ids[question.question_id] = question_index

        normalized_pages = sorted(set(question.source_pages))
        if normalized_pages != question.source_pages:
            original_pages = question.source_pages.copy()
            question.source_pages = normalized_pages
            _add_issue(
                issues,
                "info",
                "SOURCE_PAGES_NORMALIZED",
                f"Source pages were normalized from {original_pages} to {normalized_pages}.",
                question.question_number,
                f"{question_path}.source_pages",
            )
        if (
            question.source_page is not None
            and question.source_pages
            and question.source_page != question.source_pages[0]
        ):
            _add_issue(
                issues,
                "warning",
                "SOURCE_PAGE_INCONSISTENT",
                "source_page does not match the first source_pages entry.",
                question.question_number,
                question_path,
            )

        _validate_part_tree(
            question.parts,
            question,
            question_index,
            issues,
            f"{question_path}.parts",
        )
        for visual_index, visual in enumerate(question.visuals):
            visual_path = f"{question_path}.visuals[{visual_index}]"
            if (
                visual.source_page is not None
                and question.source_pages
                and visual.source_page not in question.source_pages
            ):
                _add_issue(
                    issues,
                    "warning",
                    "VISUAL_PAGE_OUTSIDE_QUESTION_RANGE",
                    f"Visual page {visual.source_page} is not in the question source pages.",
                    question.question_number,
                    visual_path,
                )
            flag_matches = (
                (visual.visual_type == "graph" and question.has_graph)
                or (visual.visual_type == "table" and question.has_table)
                or (
                    visual.visual_type
                    in {
                        "diagram",
                        "apparatus",
                        "chemical_structure",
                        "particle_diagram",
                        "electron_structure",
                        "energy_level_diagram",
                    }
                    and question.has_diagram
                )
                or visual.visual_type == "other"
            )
            if not flag_matches:
                _add_issue(
                    issues,
                    "warning",
                    "VISUAL_FLAG_MISMATCH",
                    f"Visual type '{visual.visual_type}' is inconsistent with compatibility flags.",
                    question.question_number,
                    visual_path,
                )

        if question.question_type == "multiple_choice":
            option_values = (
                [getattr(question.options, label, None) for label in "ABCD"]
                if question.options is not None
                else []
            )
            options_incomplete = len(option_values) != 4 or any(
                not isinstance(value, str) or not value.strip()
                for value in option_values
            )
            if options_incomplete:
                _add_issue(
                    issues,
                    "error",
                    "MCQ_OPTIONS_INCOMPLETE",
                    "Multiple-choice question does not contain four non-empty options.",
                    question.question_number,
                    f"{question_path}.options",
                )
                if question.extraction_status == "complete":
                    _add_issue(
                        issues,
                        "warning",
                        "EXTRACTION_STATUS_SUSPICIOUS",
                        "Question is marked complete despite incomplete MCQ options.",
                        question.question_number,
                        question_path,
                    )
            if question.parts:
                _add_issue(
                    issues,
                    "warning",
                    "MCQ_HAS_PARTS",
                    "Multiple-choice question unexpectedly contains question parts.",
                    question.question_number,
                    f"{question_path}.parts",
                )
            if bank.paper.paper_number == "2" and question.marks is None:
                implication = ""
                if (
                    bank.paper.total_marks is not None
                    and bank.paper.total_marks == bank.paper.total_questions
                ):
                    implication = " Paper metadata strongly implies one mark per question."
                _add_issue(
                    issues,
                    "warning",
                    "MCQ_MARK_MISSING",
                    "Multiple-choice question has no extracted mark." + implication,
                    question.question_number,
                    f"{question_path}.marks",
                )
        elif question.parts:
            leaf_total, leaf_marks_complete = _leaf_marks(question.parts)
            if not leaf_marks_complete:
                _add_issue(
                    issues,
                    "warning",
                    "QUESTION_PART_MARKS_INCOMPLETE",
                    "One or more leaf question parts have no extracted marks.",
                    question.question_number,
                    f"{question_path}.parts",
                )
            elif question.marks is not None and leaf_total != question.marks:
                _add_issue(
                    issues,
                    "error",
                    "QUESTION_MARK_TOTAL_MISMATCH",
                    f"Question total is {question.marks}, but leaf parts total {leaf_total}.",
                    question.question_number,
                    f"{question_path}.marks",
                )
                if question.extraction_status == "complete":
                    _add_issue(
                        issues,
                        "warning",
                        "EXTRACTION_STATUS_SUSPICIOUS",
                        "Question is marked complete despite a part-mark mismatch.",
                        question.question_number,
                        question_path,
                    )

    known_top_marks = [
        question.marks for question in bank.questions if question.marks is not None
    ]
    all_top_marks_known = len(known_top_marks) == extracted_questions
    extracted_total_marks = sum(known_top_marks) if all_top_marks_known else None
    if bank.paper.total_marks is not None:
        if not all_top_marks_known:
            _add_issue(
                issues,
                "warning",
                "PAPER_MARKS_INCOMPLETE",
                "One or more top-level question marks are missing; paper total cannot be reconciled.",
            )
        elif extracted_total_marks != bank.paper.total_marks:
            _add_issue(
                issues,
                "error",
                "PAPER_MARK_TOTAL_MISMATCH",
                f"Paper total is {bank.paper.total_marks}, but question marks total {extracted_total_marks}.",
            )

    errors = sum(issue.severity == "error" for issue in issues)
    warnings = sum(issue.severity == "warning" for issue in issues)
    infos = sum(issue.severity == "info" for issue in issues)
    status: Literal["pass", "pass_with_warnings", "fail"]
    if errors:
        status = "fail"
    elif warnings:
        status = "pass_with_warnings"
    else:
        status = "pass"
    return ValidationSummary(
        status=status,
        errors=errors,
        warnings=warnings,
        infos=infos,
        issues=issues,
        expected_question_count=expected_questions,
        extracted_question_count=extracted_questions,
        expected_total_marks=bank.paper.total_marks,
        extracted_total_marks=extracted_total_marks,
    )


def extract_question_bank(
    pdf_path: Path,
    original_filename: str,
    subject: str,
    level: str,
) -> QuestionBank:
    """Extract a reusable question bank from a Cambridge PDF."""
    _validate_pdf(pdf_path)
    client = create_openai_client()
    uploaded_file_id: str | None = None
    prompt = f"""
Analyse the actual uploaded Cambridge examination question paper using both its
text and page images. The user selected {subject} at {level}. The original filename
is {Path(original_filename).name}. Extract the document structure, not answers.

HIERARCHY
- A top-level number such as 1, 2, 3, or 4 remains one ExtractedQuestion.
- First-level labels (a), (b), and (c) are QuestionPart items in parts.
- Labels (i), (ii), and (iii) that occur within a lettered part are QuestionPart
  items in that parent's subparts.
- Never create each part or subpart as a separate top-level ExtractedQuestion.
- Never merge separate Cambridge parts.
- Never split answer options A, B, C, and D into question parts.
- Preserve shared introductory stimulus at its correct hierarchy level. Text before
  (a) belongs in the top-level question_text. Text within a parent part before its
  (i), (ii), and (iii) belongs in that parent QuestionPart.text. Do not duplicate
  shared stimulus into every child.

WORDING AND MARKS
Extract every main numbered question completely without answering, paraphrasing,
or summarising it. Preserve formulae, state symbols, units, chemical names,
numerical values, mathematical expressions, superscripts/subscripts, references to
visuals, and instructions such as show your working, draw, complete, state, and
explain. Do not infer missing text.
- Capture each visible leaf-part mark allocation exactly in QuestionPart.marks.
- If a parent only groups subparts and has no separately awarded mark, set its marks
  to null; never sum child marks into the parent.
- Set ExtractedQuestion.marks to the numbered question's total only when the paper
  provides that total, such as [Total: n].
- Use null rather than guessing when marks or page information is unclear.

PAPER TYPES
- For Paper 2 multiple choice, keep each item as one ExtractedQuestion, normally
  with parts=[], options A/B/C/D populated, marks=1 when visible, and
  question_type="multiple_choice".
- For Paper 4 theory, use question_type="structured_theory" and represent lettered
  parts and nested roman-numeral subparts hierarchically.
- For Paper 6, use "structured_practical" or "practical_planning" as appropriate
  and represent its parts and subparts hierarchically.
- Use question_type="other" only when none of those stable values applies.

PAGES AND VISUALS
Populate source_page for every QuestionPart when it is clear. If a numbered
question spans multiple pages, put every clearly identified page in source_pages
and keep source_page as its first page. Do not invent page numbers.
Create QuestionVisual records only for meaningful question-dependent graphs,
tables, apparatus, chemical structures, particle diagrams, electron structures,
energy-level diagrams, or other diagrams. A scientific or data table is meaningful
when it contains experimental results, physical-property data, qualitative-analysis
observations, or solubility data. Do not create a table visual merely because MCQ
answer options A/B/C/D are laid out in rows or columns. Give each visual a short
factual description, its source page when
clear, and required_to_answer. Ignore logos, barcodes, answer lines, decorative
elements, and the Periodic Table unless directly required by the question.
Synchronise legacy flags: graph implies has_graph=true; table implies
has_table=true; and diagram, apparatus, chemical_structure, particle_diagram, or
electron_structure implies has_diagram=true. Set has_calculation when the question
requires calculation.

For multiple-choice questions, place A, B, C, and D in separate option fields. For
non-multiple-choice questions, set options to null. Identify topic and subtopic.
Do not crop or generate images.

Use extraction_status="complete" only when all clearly visible wording, hierarchy,
marks, and required options/parts are captured. Use "partial" when minor missing
information leaves the question mostly usable. Use "needs_review" when hierarchy
is unclear, important visual content cannot be described reliably, text or formulae
are ambiguous, or substantial content appears missing. Do not hallucinate uncertain
content to obtain a complete status. Use null rather than guessing. Return no
answers, solutions, or mark schemes. Count only top-level numbered questions in
total_questions. Set validation to null; deterministic validation is added locally
after extraction.
""".strip()

    try:
        with pdf_path.open("rb") as pdf_file:
            uploaded = client.files.create(file=pdf_file, purpose="user_data")
        uploaded_file_id = uploaded.id
        response = client.responses.parse(
            model=MODEL,
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_file", "file_id": uploaded_file_id},
                        {"type": "input_text", "text": prompt},
                    ],
                }
            ],
            text_format=QuestionBank,
        )
        if response.output_parsed is None:
            raise AnalysisValidationError(
                "OpenAI returned no structured question-bank data."
            )
        bank = QuestionBank.model_validate(response.output_parsed)
        return _apply_filename_metadata(bank, original_filename)
    except AnalysisValidationError:
        raise
    except ValidationError as exc:
        raise AnalysisValidationError(
            "OpenAI returned data that did not match the question-bank schema."
        ) from exc
    except openai.APIError as exc:
        logger.exception("OpenAI question-paper extraction failed.")
        raise AnalysisAPIError(
            "OpenAI could not extract the question paper. Please try again later."
        ) from exc
    except OSError as exc:
        raise InvalidPDFError("The uploaded PDF could not be read.") from exc
    finally:
        if uploaded_file_id:
            try:
                client.files.delete(uploaded_file_id)
            except openai.APIError:
                pass


def analyse_question_paper(
    pdf_path: Path, subject: str, level: str, original_filename: str | None = None
) -> QuestionBank:
    """Compatibility entry point that now performs full extraction."""
    return extract_question_bank(
        pdf_path, original_filename or pdf_path.name, subject, level
    )


def question_bank_json(bank: QuestionBank) -> str:
    return json.dumps(bank.model_dump(mode="json"), ensure_ascii=False, indent=2)


def save_question_bank(bank: QuestionBank) -> Path:
    """Save a validated question bank as readable UTF-8 JSON."""
    filename = f"{Path(bank.paper.original_filename).stem}.json"
    destination = PROCESSED_DIR / filename
    try:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        destination.write_text(question_bank_json(bank), encoding="utf-8")
    except OSError as exc:
        raise QuestionBankSaveError(
            f"Could not save the question bank to {destination}."
        ) from exc
    return destination
