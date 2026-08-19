import re
from pathlib import Path

import streamlit as st
from pydantic import ValidationError

from services.generation_candidate_selection import (
    GenerationCandidateRequest,
    GenerationCandidateSelectionBuildError,
    GenerationCandidateSelectionResult,
    GenerationCandidateSelectionSaveError,
    build_generation_candidate_selection,
    generation_candidate_selection_json,
    save_generation_candidate_selection,
)
from services.guardrails import (
    GuardrailResult,
    guard_can_link_documents,
    guard_can_map_to_syllabus,
    guard_can_use_syllabus,
    guard_question_bank_syllabus_compatibility,
)
from services.generation_eligibility import (
    GenerationEligibilityBuildError,
    GenerationEligibilitySaveError,
    QuestionGenerationEligibilityArtifact,
    build_question_generation_eligibility,
    question_generation_eligibility_json,
    save_question_generation_eligibility,
)
from services.syllabus_mapping import (
    MappingSaveError,
    QuestionSyllabusMapping,
    map_linked_question_bank_to_syllabus,
    question_syllabus_mapping_json,
    save_question_syllabus_mapping,
)

from services.openai_service import (
    AnalysisAPIError,
    AnalysisValidationError,
    CambridgeSyllabus,
    InvalidPDFError,
    InvalidMarkSchemeError,
    LinkedQuestionBank,
    LinkedQuestionBankSaveError,
    MarkScheme,
    MarkSchemeSaveError,
    MissingAPIKeyError,
    QuestionBank,
    QuestionPart,
    SyllabusSaveError,
    UnsupportedSyllabusError,
    QuestionBankSaveError,
    extract_question_bank,
    extract_mark_scheme,
    extract_cambridge_syllabus,
    is_cambridge_mark_scheme,
    link_question_bank_and_mark_scheme,
    linked_question_bank_json,
    match_cambridge_documents,
    mark_scheme_json,
    cambridge_syllabus_json,
    parse_cambridge_filename,
    question_bank_json,
    save_question_bank,
    save_mark_scheme,
    save_cambridge_syllabus,
    save_linked_question_bank,
    validate_mark_scheme_against_question_bank,
)


UPLOAD_DIR = Path("data/uploads")
MARK_SCHEME_UPLOAD_DIR = UPLOAD_DIR / "mark_schemes"
SYLLABUS_UPLOAD_DIR = UPLOAD_DIR / "syllabi"
SUBJECTS = ("Chemistry", "Physics", "Biology")
LEVELS = ("IGCSE Grade 9/10", "AS Level", "A Level")


def safe_filename(filename: str) -> str:
    name = Path(filename).name
    return re.sub(r"[^A-Za-z0-9._-]", "_", name) or "question_paper.pdf"


def save_uploaded_pdf(uploaded_file, directory: Path = UPLOAD_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / safe_filename(uploaded_file.name)
    destination.write_bytes(uploaded_file.getbuffer())
    return destination


def display_mark_scheme_pairing(question_filename: str, mark_scheme_file) -> None:
    st.subheader("Mark scheme pairing")
    question_metadata = parse_cambridge_filename(question_filename)
    mark_scheme_metadata = parse_cambridge_filename(mark_scheme_file.name)
    if is_cambridge_mark_scheme(mark_scheme_file.name):
        save_uploaded_pdf(mark_scheme_file, MARK_SCHEME_UPLOAD_DIR)

    with st.container(border=True):
        st.write(f"**Question paper:** {Path(question_filename).name}")
        st.caption(
            question_metadata.display_name
            if question_metadata
            else "Cambridge metadata could not be parsed."
        )
        st.write(f"**Mark scheme:** {Path(mark_scheme_file.name).name}")
        st.caption(
            mark_scheme_metadata.display_name
            if mark_scheme_metadata
            else "Cambridge metadata could not be parsed."
        )
        match = match_cambridge_documents(question_metadata, mark_scheme_metadata)
        if match.is_match:
            st.success("Pairing: MATCHED")
        else:
            st.warning(f"Pairing: NOT MATCHED — {match.status.replace('_', ' ')}")
        st.write(f"**Reason:** {match.message}")


def display_mark_scheme(mark_scheme: MarkScheme) -> None:
    st.header("Mark Scheme Summary")
    paper = mark_scheme.paper
    summary_row = st.container(horizontal=True)
    summary_row.metric("Syllabus", paper.syllabus_code)
    summary_row.metric("Session/year", f"{paper.session} {paper.year}")
    summary_row.metric(
        "Paper/variant", f"Paper {paper.paper_number}, Variant {paper.variant}"
    )
    summary_row.metric(
        "Total marks", paper.total_marks if paper.total_marks is not None else "—"
    )
    summary_row.metric("Entries", len(mark_scheme.entries))

    if mark_scheme.validation and mark_scheme.validation.status != "pass":
        st.warning(
            f"Mark-scheme validation: {mark_scheme.validation.status.replace('_', ' ').upper()} "
            f"({mark_scheme.validation.errors} errors, "
            f"{mark_scheme.validation.warnings} warnings)"
        )
        with st.expander("Mark-scheme validation issues"):
            st.dataframe(
                [
                    {
                        "Severity": issue.severity.upper(),
                        "Code": issue.code,
                        "Question": issue.question_ref or "—",
                        "Message": issue.message,
                    }
                    for issue in mark_scheme.validation.issues
                ],
                hide_index=True,
                key="mark_scheme_validation_issues",
            )

    if mark_scheme.entries:
        selected_index = st.selectbox(
            "Select mark-scheme entry",
            range(len(mark_scheme.entries)),
            format_func=lambda index: mark_scheme.entries[index].question_ref or "—",
            key="selected_mark_scheme_entry",
        )
        entry = mark_scheme.entries[selected_index]
        st.subheader(f"Question {entry.question_ref or 'Unreferenced'}")
        entry_details = st.container(horizontal=True)
        entry_details.write(
            f"**Marks:** {entry.marks if entry.marks is not None else '—'}"
        )
        entry_details.write(f"**Correct option:** {entry.correct_option or '—'}")
        entry_details.write(f"**Source page:** {entry.source_page or '—'}")
        st.write(f"**Answer text:** {entry.answer_text or '—'}")
        if entry.mark_points:
            st.write("**Mark points**")
            for point in entry.mark_points:
                code = f"{point.code}: " if point.code else ""
                marks = f" [{point.marks} marks]" if point.marks is not None else ""
                st.write(f"- {code}{point.text}{marks}")
                if point.alternatives:
                    st.caption(f"Alternatives: {', '.join(point.alternatives)}")
                if point.instructions:
                    st.caption(f"Instructions: {', '.join(point.instructions)}")
        st.write(f"**Selection rule:** {entry.selection_rule or '—'}")
        st.write(f"**Allow ECF:** {'Yes' if entry.allow_ecf else 'No'}")
        st.write(
            f"**Visual answer:** {'Yes' if entry.has_visual_answer else 'No'}"
        )
        st.write(f"**Extraction status:** {entry.extraction_status}")

    json_text = mark_scheme_json(mark_scheme)
    with st.expander("View mark-scheme JSON"):
        st.json(mark_scheme.model_dump(mode="json"))
    st.download_button(
        "Download Mark Scheme JSON",
        data=json_text,
        file_name=f"{Path(mark_scheme.paper.original_filename).stem}.json",
        mime="application/json",
        key="download_mark_scheme",
    )


def display_structure_check(
    mark_scheme: MarkScheme, question_bank: QuestionBank
) -> None:
    check = validate_mark_scheme_against_question_bank(mark_scheme, question_bank)
    if not check.applicable:
        return

    st.header("Question / Mark Scheme Structure Check")
    metrics = st.container(horizontal=True)
    metrics.metric("Status", check.status.upper())
    metrics.metric("Expected", check.expected_reference_count)
    metrics.metric("Extracted", check.extracted_reference_count)
    metrics.metric("Matched", check.matched_reference_count)
    metrics.metric("Missing", len(check.missing_references))
    metrics.metric("Extra", len(check.extra_references))
    metrics.metric("Mark mismatches", check.mark_mismatches)
    if check.issues:
        with st.expander("Structural check issues"):
            st.dataframe(
                [
                    {
                        "Severity": issue.severity.upper(),
                        "Code": issue.code,
                        "Question": issue.question_ref or "—",
                        "Message": issue.message,
                    }
                    for issue in check.issues
                ],
                hide_index=True,
                key="mark_scheme_structure_issues",
            )


def linking_block_reason(
    question_bank: QuestionBank, mark_scheme: MarkScheme
) -> str | None:
    check = validate_mark_scheme_against_question_bank(mark_scheme, question_bank)
    if not check.applicable:
        return "Cannot link: question-paper and mark-scheme identities do not match."
    if question_bank.validation and question_bank.validation.status == "fail":
        return "Cannot link: question-paper validation failed."
    if mark_scheme.validation and mark_scheme.validation.status == "fail":
        return "Cannot link: mark-scheme validation failed."
    if check.status != "pass":
        return "Cannot link: mark-scheme structure check failed."
    return None


def display_linked_question_bank(linked_bank: LinkedQuestionBank) -> None:
    st.header("Linked Question Bank Summary")
    summary = linked_bank.summary
    metrics = st.container(horizontal=True)
    metrics.metric("Status", summary.status.replace("_", " ").upper())
    metrics.metric("Expected refs", summary.expected_question_refs)
    metrics.metric("Linked refs", summary.linked_refs)
    metrics.metric("Question-only", summary.question_only_refs)
    metrics.metric("Mark-scheme-only", summary.mark_scheme_only_refs)
    metrics.metric("Mark mismatches", summary.mark_mismatches)
    metrics.metric("Needs review", summary.review_items)

    selected_index = st.selectbox(
        "Select linked reference",
        range(len(linked_bank.links)),
        format_func=lambda index: linked_bank.links[index].question_ref,
        key="selected_linked_reference",
    )
    link = linked_bank.links[selected_index]
    with st.container(border=True):
        st.subheader("Question")
        st.write(f"**Reference:** {link.question_ref}")
        st.write(f"**Question ID:** {link.question_id or '—'}")
        st.write(f"**Text:** {link.question_text or '—'}")
        if link.question_options is not None:
            st.write("**Options:**")
            st.json(link.question_options.model_dump())
        st.write(f"**Marks:** {link.question_marks if link.question_marks is not None else '—'}")
        st.write(f"**Source page:** {link.question_source_page or '—'}")
        st.write(f"**Extraction status:** {link.question_extraction_status or '—'}")
        st.caption(f"Source path: {link.question_path or '—'}")

    with st.container(border=True):
        st.subheader("Mark scheme")
        st.write(f"**Marks:** {link.mark_scheme_marks if link.mark_scheme_marks is not None else '—'}")
        st.write(f"**Correct option:** {link.correct_option or '—'}")
        st.write(f"**Answer text:** {link.answer_text or '—'}")
        if link.mark_points:
            st.write("**Mark points:**")
            for point in link.mark_points:
                st.write(f"- {point.code + ': ' if point.code else ''}{point.text}")
        st.write(f"**Selection rule:** {link.selection_rule or '—'}")
        st.write(f"**Allow ECF:** {'Yes' if link.allow_ecf else 'No'}")
        st.write(f"**Visual answer:** {'Yes' if link.has_visual_answer else 'No'}")
        st.write(f"**Source page:** {link.mark_scheme_source_page or '—'}")
        st.write(f"**Extraction status:** {link.mark_scheme_extraction_status or '—'}")
        st.write(f"**Link status:** {link.link_status.replace('_', ' ')}")

    st.download_button(
        "Download Linked Question Bank JSON",
        data=linked_question_bank_json(linked_bank),
        file_name=f"{Path(linked_bank.question_bank_source_filename).stem}_linked.json",
        mime="application/json",
        key="download_linked_question_bank",
    )


def display_syllabus(syllabus: CambridgeSyllabus) -> None:
    st.header("Syllabus Summary")
    subtopic_count = sum(len(topic.subtopics) for topic in syllabus.topics)
    outcomes = [
        outcome
        for topic in syllabus.topics
        for subtopic in topic.subtopics
        for outcome in subtopic.learning_outcomes
    ]
    core_count = sum(outcome.curriculum_level == "core" for outcome in outcomes)
    supplement_count = sum(
        outcome.curriculum_level == "supplement" for outcome in outcomes
    )
    metrics = st.container(horizontal=True)
    metrics.metric("Qualification", syllabus.qualification)
    metrics.metric("Subject", syllabus.subject)
    metrics.metric("Syllabus code", syllabus.syllabus_code)
    metrics.metric("Version", syllabus.syllabus_version)
    metrics.metric(
        "Exam years", f"{syllabus.exam_year_from}–{syllabus.exam_year_to}"
    )
    metrics.metric("Topics", len(syllabus.topics))
    metrics.metric("Subtopics", subtopic_count)
    metrics.metric("Outcomes", len(outcomes))
    metrics.metric("Core", core_count)
    metrics.metric("Supplement", supplement_count)
    metrics.metric(
        "Validation",
        syllabus.validation.status.replace("_", " ").upper()
        if syllabus.validation
        else "—",
    )

    if syllabus.validation and syllabus.validation.issues:
        with st.expander("Syllabus validation issues"):
            st.dataframe(
                [
                    {
                        "Severity": issue.severity.upper(),
                        "Code": issue.code,
                        "Path": issue.path or "—",
                        "Message": issue.message,
                    }
                    for issue in syllabus.validation.issues
                ],
                hide_index=True,
                key="syllabus_validation_issues",
            )

    topic_index = st.selectbox(
        "Select syllabus topic",
        range(len(syllabus.topics)),
        format_func=lambda index: (
            f"{syllabus.topics[index].topic_number} "
            f"{syllabus.topics[index].title}"
        ),
        key="selected_syllabus_topic",
    )
    topic = syllabus.topics[topic_index]
    if topic.subtopics:
        subtopic_index = st.selectbox(
            "Select syllabus subtopic",
            range(len(topic.subtopics)),
            format_func=lambda index: (
                f"{topic.subtopics[index].subtopic_number} "
                f"{topic.subtopics[index].title}"
            ),
            key="selected_syllabus_subtopic",
        )
        subtopic = topic.subtopics[subtopic_index]
        st.subheader(f"{subtopic.subtopic_number} {subtopic.title}")
        st.caption(
            "Source pages: "
            + (", ".join(map(str, subtopic.source_pages)) or "Not determined")
        )
        for level, label in (("core", "Core outcomes"), ("supplement", "Supplement outcomes")):
            level_outcomes = [
                outcome
                for outcome in subtopic.learning_outcomes
                if outcome.curriculum_level == level
            ]
            if level_outcomes:
                st.write(f"**{label}**")
                for outcome in level_outcomes:
                    page = outcome.source_page or "—"
                    st.write(
                        f"- **{outcome.outcome_number}.** {outcome.text} "
                        f"(page {page})"
                    )

    json_text = cambridge_syllabus_json(syllabus)
    with st.expander("View syllabus JSON"):
        st.json(syllabus.model_dump(mode="json"))
    st.download_button(
        "Download Syllabus JSON",
        data=json_text,
        file_name=(
            f"{syllabus.syllabus_code}_{syllabus.exam_year_from}_"
            f"{syllabus.exam_year_to}.json"
        ),
        mime="application/json",
        key="download_syllabus",
    )


def display_guardrail_status(results: list[tuple[str, GuardrailResult]]) -> None:
    if not results:
        return
    st.header("Guardrail Status")
    status_row = st.container(horizontal=True)
    for label, result in results:
        status_row.metric(label, result.status.replace("_", " ").upper())

    compatibility = next(
        (result.compatibility for _, result in reversed(results) if result.compatibility),
        None,
    )
    if compatibility is not None:
        compatibility_row = st.container(horizontal=True)
        compatibility_row.metric(
            "Syllabus compatibility",
            "PASS" if compatibility.syllabus_code_match else "FAIL",
        )
        compatibility_row.metric(
            "Year compatibility",
            compatibility.year_compatibility.replace("_", " ").upper(),
        )
        compatibility_row.metric(
            "Component compatibility",
            "PASS" if compatibility.component_found else "FAIL",
        )
        compatibility_row.metric(
            "Curriculum scope",
            ", ".join(compatibility.allowed_curriculum_levels) or "Practical/AO3",
        )

    issues = [
        issue
        for _, result in results
        for issue in result.issues
    ]
    if issues:
        with st.expander("Guardrail issues"):
            st.dataframe(
                [
                    {
                        "Severity": issue.severity.upper(),
                        "Code": issue.code,
                        "Source": issue.source or "—",
                        "Message": issue.message,
                        "Blocking": "Yes" if issue.blocking else "No",
                    }
                    for issue in issues
                ],
                hide_index=True,
                key="guardrail_issues",
            )


def syllabus_outcome_options(
    syllabus: CambridgeSyllabus,
) -> list[tuple[str, str]]:
    options: list[tuple[str, str]] = []
    for topic in syllabus.topics:
        for subtopic in topic.subtopics:
            for outcome in subtopic.learning_outcomes:
                label = (
                    f"{subtopic.subtopic_number} | "
                    f"{outcome.curriculum_level.title()} | {outcome.text}"
                )
                options.append((outcome.outcome_id, label))
    return options


def _visual_label(value: bool | None) -> str:
    if value is None:
        return "Unknown"
    return "Yes" if value else "No"


def display_generation_candidate_selection(
    result: GenerationCandidateSelectionResult,
    syllabus: CambridgeSyllabus,
    saved_path: Path | None = None,
) -> None:
    outcome_labels = dict(syllabus_outcome_options(syllabus))
    request = result.request
    summary = result.summary
    validation_status = result.validation.status if result.validation else "not available"

    st.subheader("Candidate-selection request")
    marks_label = "Any marks"
    if request.exact_marks is not None:
        marks_label = f"Exactly {request.exact_marks}"
    elif request.min_marks is not None or request.max_marks is not None:
        marks_label = (
            f"{request.min_marks if request.min_marks is not None else 'Any'}"
            f"–{request.max_marks if request.max_marks is not None else 'Any'}"
        )
    with st.container(border=True):
        st.write(
            f"**Target outcome:** "
            f"{outcome_labels.get(request.target_outcome_ids[0], request.target_outcome_ids[0])}"
        )
        request_row = st.container(horizontal=True)
        request_row.metric("Question type", request.question_type.replace("_", " ").title())
        request_row.metric("Route", request.candidate_route.title())
        request_row.metric("Marks", marks_label)
        request_row.metric("Visual policy", request.visual_policy.replace("_", " ").title())
        request_row.metric(
            "Single outcome", "Required" if request.single_outcome_only else "Not required"
        )
        request_row.metric("Maximum candidates", request.max_candidates)

    st.subheader("Candidate-selection result")
    result_row = st.container(horizontal=True)
    result_row.metric("Selection policy", result.selection_policy_version)
    result_row.metric("Eligibility policy", result.source_eligibility_policy_version)
    result_row.metric("Eligible pool", summary.eligible_pool_size)
    result_row.metric("Filtered", summary.filtered_candidate_count)
    result_row.metric("Returned", summary.returned_candidate_count)
    result_row.metric("Truncated", "Yes" if summary.truncated else "No")
    result_row.metric("Validation", validation_status.upper())

    if validation_status == "pass":
        st.success("Candidate selection passed deterministic validation.")
    elif validation_status == "fail":
        st.error("Candidate selection failed deterministic validation.")
    else:
        st.warning("Candidate-selection validation is not available.")

    if summary.rejection_counts:
        st.subheader("Rejection diagnostics")
        st.dataframe(
            [
                {"Reason code": reason.value, "Count": count}
                for reason, count in summary.rejection_counts.items()
            ],
            hide_index=True,
            key="candidate_selection_rejection_counts",
        )
        st.caption(
            "Rejection counts are not mutually exclusive; one historical source "
            "can contribute more than one rejection reason."
        )
    if result.rejected_candidates:
        with st.expander("Compact rejected-source diagnostics"):
            st.dataframe(
                [
                    {
                        "Source identity": item.source_identity_key,
                        "Question ref": item.question_ref,
                        "Reason codes": ", ".join(
                            reason.value for reason in item.reason_codes
                        ),
                    }
                    for item in result.rejected_candidates
                ],
                hide_index=True,
                key="candidate_selection_rejected_refs",
            )

    if not result.candidates:
        st.info(
            "No eligible historical source questions match the selected constraints."
        )
    else:
        st.subheader("Ranked source candidates")
        rows = []
        for rank, candidate in enumerate(result.candidates, start=1):
            rows.append(
                {
                    "Rank": rank,
                    "Question ref": candidate.question_ref,
                    "Source paper": candidate.source_filename,
                    "Year/session": (
                        f"{candidate.source_year or '—'} / "
                        f"{candidate.source_session or '—'}"
                    ),
                    "Marks": candidate.marks,
                    "Primary outcome": candidate.primary_outcome_id or "—",
                    "Matched outcomes": ", ".join(candidate.matched_outcome_ids),
                    "Accepted outcomes": len(candidate.accepted_outcome_ids),
                    "Multi-outcome": "Yes" if candidate.is_multi_outcome else "No",
                    "Source route": candidate.source_candidate_route or "—",
                    "Question visual": _visual_label(candidate.has_visual_question),
                    "Answer visual": _visual_label(candidate.has_visual_answer),
                }
            )
        st.dataframe(rows, hide_index=True, key="generation_candidate_ranked_table")
        st.caption(
            "Ranking is an explainable source-selection order, not a quality or "
            "difficulty score."
        )

        for rank, candidate in enumerate(result.candidates, start=1):
            with st.expander(
                f"Rank {rank} — {candidate.question_ref} — {candidate.source_filename}"
            ):
                source_box = st.container(border=True)
                source_box.write("**Source**")
                source_box.write(f"Rank: {rank}")
                source_box.write(f"Question ref: {candidate.question_ref}")
                source_box.write(f"Question ID: {candidate.question_id or '—'}")
                source_box.write(f"Question path: {candidate.question_path or '—'}")
                source_box.write(f"Source filename: {candidate.source_filename}")
                source_box.write(f"Source identity: {candidate.source_identity_key}")
                source_box.write(f"Year: {candidate.source_year or '—'}")
                source_box.write(f"Session: {candidate.source_session or '—'}")
                source_box.write(f"Component: {candidate.component_number or '—'}")
                source_box.write(f"Variant: {candidate.variant or '—'}")
                source_box.write(
                    f"Historical source route: "
                    f"{candidate.source_candidate_route or '—'}"
                )
                source_box.write(
                    f"Marks: {candidate.marks if candidate.marks is not None else '—'}"
                )

                mapping_box = st.container(border=True)
                mapping_box.write("**Mapping**")
                mapping_box.write(
                    f"Primary outcome: {candidate.primary_outcome_id or '—'}"
                )
                mapping_box.write(
                    "Matched outcomes: "
                    + (", ".join(candidate.matched_outcome_ids) or "—")
                )
                mapping_box.write(
                    "Accepted outcomes: "
                    + (", ".join(candidate.accepted_outcome_ids) or "—")
                )
                mapping_box.write(
                    f"Multi-outcome: {'Yes' if candidate.is_multi_outcome else 'No'}"
                )

                question_box = st.container(border=True)
                question_box.write("**Question**")
                question_box.write(candidate.question_text or "—")
                if (
                    candidate.question_context
                    and candidate.question_context != candidate.question_text
                ):
                    question_box.write(
                        f"**Inherited context:** {candidate.question_context}"
                    )
                question_box.write(
                    f"Question visual: {_visual_label(candidate.has_visual_question)}"
                )
                question_box.write(
                    f"Answer visual: {_visual_label(candidate.has_visual_answer)}"
                )

                if candidate.question_type == "multiple_choice":
                    answer_box = st.container(border=True)
                    answer_box.write("**MCQ internal/reference evidence**")
                    if candidate.options is not None:
                        for option, text in candidate.options.model_dump().items():
                            answer_box.write(f"**{option}.** {text}")
                    answer_box.write(
                        f"**Correct option:** {candidate.correct_option or '—'}"
                    )
                else:
                    answer_box = st.container(border=True)
                    answer_box.write("**Structured-theory answer evidence**")
                    answer_box.write(
                        f"**Answer text:** {candidate.answer_text or '—'}"
                    )
                    if candidate.mark_points:
                        answer_box.write("**Mark points:**")
                        for point in candidate.mark_points:
                            code = f"{point.code}: " if point.code else ""
                            marks = (
                                f" [{point.marks} marks]"
                                if point.marks is not None
                                else ""
                            )
                            answer_box.write(f"- {code}{point.text}{marks}")
                    else:
                        answer_box.write("No separate mark points stored.")

                ranking_box = st.container(border=True)
                ranking_box.write("**Ranking signals**")
                ranking_box.write(
                    f"Primary outcome match: "
                    f"{'Yes' if candidate.ranking_key.primary_match else 'No'}"
                )
                ranking_box.write(
                    f"Unrelated accepted outcomes: "
                    f"{candidate.ranking_key.unrelated_outcome_count}"
                )
                ranking_box.write(
                    f"Accepted outcome count: "
                    f"{candidate.ranking_key.accepted_outcome_count}"
                )
                ranking_box.write(
                    f"Mark distance: "
                    f"{candidate.ranking_key.mark_distance if candidate.ranking_key.mark_distance is not None else 'Not applied'}"
                )
                ranking_box.write(
                    f"Source year tie-break: "
                    f"{candidate.ranking_key.source_year or 'Unknown'}"
                )

    json_text = generation_candidate_selection_json(result)
    with st.expander("View candidate-selection JSON"):
        st.json(result.model_dump(mode="json"))
    st.download_button(
        "Download Candidate Selection JSON",
        data=json_text,
        file_name=(
            saved_path.name
            if saved_path is not None
            else "generation_candidate_selection.json"
        ),
        mime="application/json",
        key="download_generation_candidate_selection",
    )

def display_generation_eligibility(
    artifact: QuestionGenerationEligibilityArtifact,
    mapping: QuestionSyllabusMapping,
    saved_path: Path | None = None,
) -> None:
    st.header("Generation eligibility")
    summary = artifact.summary
    paper_types = sorted({entry.paper_type for entry in artifact.entries})
    candidate_routes = sorted(
        {entry.candidate_route for entry in artifact.entries if entry.candidate_route}
    )
    validation_status = (
        artifact.validation.status if artifact.validation else "not available"
    )

    metadata = st.container(horizontal=True)
    metadata.metric("Policy version", artifact.policy_version)
    metadata.metric("Component", artifact.component_number or "—")
    metadata.metric(
        "Paper type",
        ", ".join(value.replace("_", " ") for value in paper_types) or "—",
    )
    metadata.metric("Candidate route", ", ".join(candidate_routes) or "—")
    metadata.metric(
        "Year compatibility", artifact.year_compatibility.replace("_", " ")
    )
    metadata.metric("Validation", validation_status.replace("_", " ").upper())

    total = summary.total_question_refs
    eligible_rate = summary.eligible_refs / total if total else 0.0
    review_rate = summary.needs_review_refs / total if total else 0.0
    excluded_rate = summary.excluded_refs / total if total else 0.0
    counts = st.container(horizontal=True)
    counts.metric("Total refs", total)
    counts.metric("Eligible", summary.eligible_refs)
    counts.metric("Eligible %", f"{eligible_rate:.1%}")
    counts.metric("Needs review", summary.needs_review_refs)
    counts.metric("Needs-review %", f"{review_rate:.1%}")
    counts.metric("Excluded", summary.excluded_refs)
    counts.metric("Excluded %", f"{excluded_rate:.1%}")

    if artifact.year_compatibility == "historical_out_of_range":
        st.info(
            "This historical paper predates the selected syllabus edition. "
            "Year compatibility is audit metadata and does not itself affect eligibility."
        )
    if "practical" in paper_types:
        st.info(
            "Practical and alternative-to-practical questions remain stored, but "
            "generation from them is outside the current MVP scope."
        )

    if artifact.validation is None:
        st.warning("Eligibility validation is not available.")
    elif artifact.validation.status == "fail":
        st.error("Generation eligibility validation failed.")
    elif artifact.validation.status == "pass_with_warnings":
        st.warning("Generation eligibility validation passed with warnings.")
    else:
        st.success("Generation eligibility validation passed.")
    if summary.status == "pass_with_warnings":
        st.warning(
            "Eligibility evaluation completed with review or excluded references."
        )

    status_filter = st.selectbox(
        "Filter eligibility entries",
        ("all", "eligible", "needs_review", "excluded"),
        format_func=lambda value: value.replace("_", " ").title(),
        key="generation_eligibility_status_filter",
    )
    filtered_entries = [
        entry
        for entry in artifact.entries
        if status_filter == "all" or entry.eligibility_status == status_filter
    ]
    rows = []
    for entry in filtered_entries:
        visual_dependencies = []
        if entry.has_visual_question:
            visual_dependencies.append("question")
        if entry.has_visual_answer:
            visual_dependencies.append("answer")
        rows.append(
            {
                "Question ref": entry.question_ref,
                "Eligibility": entry.eligibility_status.replace("_", " "),
                "Mapping": entry.mapping_status.replace("_", " "),
                "Current compatibility": (
                    entry.current_syllabus_compatibility.replace("_", " ")
                ),
                "Primary outcome": entry.primary_outcome_id or "—",
                "Reason codes": ", ".join(
                    reason.value for reason in entry.reason_codes
                )
                or "—",
                "Visual dependency": ", ".join(visual_dependencies) or "None/unknown",
            }
        )
    st.dataframe(
        rows,
        hide_index=True,
        key="generation_eligibility_table",
    )
    if not rows:
        st.caption("No entries match the selected filter.")

    non_eligible = [
        entry for entry in artifact.entries if entry.eligibility_status != "eligible"
    ]
    if non_eligible:
        mapping_by_ref = {link.question_ref: link for link in mapping.links}
        with st.expander("Review and excluded references", expanded=True):
            for entry in non_eligible:
                st.write(
                    f"**{entry.question_ref} — "
                    f"{entry.eligibility_status.replace('_', ' ').upper()}**"
                )
                st.write(
                    "**Reason codes:** "
                    + (
                        ", ".join(reason.value for reason in entry.reason_codes)
                        or "—"
                    )
                )
                st.write(
                    f"**Mapping:** {entry.mapping_status.replace('_', ' ')}; "
                    "**current compatibility:** "
                    f"{entry.current_syllabus_compatibility.replace('_', ' ')}"
                )
                mapped = mapping_by_ref.get(entry.question_ref)
                if mapped and mapped.review_reasons:
                    st.caption(
                        "Mapping review: " + "; ".join(mapped.review_reasons)
                    )

    if artifact.validation and artifact.validation.issues:
        with st.expander("Eligibility validation issues"):
            st.dataframe(
                [
                    {
                        "Severity": issue.severity.upper(),
                        "Code": issue.code,
                        "Question": issue.question_ref or "—",
                        "Message": issue.message,
                    }
                    for issue in artifact.validation.issues
                ],
                hide_index=True,
                key="generation_eligibility_validation_issues",
            )

    json_text = question_generation_eligibility_json(artifact)
    with st.expander("View eligibility JSON"):
        st.json(artifact.model_dump(mode="json"))
    download_name = (
        saved_path.name
        if saved_path is not None
        else "generation_eligibility.json"
    )
    st.download_button(
        "Download Generation Eligibility JSON",
        data=json_text,
        file_name=download_name,
        mime="application/json",
        key="download_generation_eligibility",
    )

def display_question_syllabus_mapping(mapping: QuestionSyllabusMapping) -> None:
    st.header("Question-to-Syllabus Mapping Summary")
    summary = mapping.summary
    metrics = st.container(horizontal=True)
    metrics.metric("Status", summary.status.replace("_", " ").upper())
    metrics.metric("Total refs", summary.total_question_refs)
    metrics.metric("Mapped", summary.mapped_refs)
    metrics.metric("Multiple-outcome", summary.multi_mapped_refs)
    metrics.metric("Needs review", summary.review_refs)
    metrics.metric("Uncertain", summary.uncertain_refs)
    metrics.metric("Unmapped", summary.unmapped_refs)
    metrics.metric("Not compatible", summary.not_compatible_refs)
    metrics.metric("Unique outcomes", summary.syllabus_outcomes_used)

    selected_index = st.selectbox(
        "Select mapped question reference",
        range(len(mapping.links)),
        format_func=lambda index: mapping.links[index].question_ref,
        key="selected_syllabus_mapping_ref",
    )
    link = mapping.links[selected_index]
    if link.mapping_status in {"needs_review", "uncertain", "unmapped", "not_compatible"}:
        st.warning(f"Mapping status: {link.mapping_status.replace('_', ' ').upper()}")
    with st.container(border=True):
        st.subheader("Question")
        st.write(f"**Reference:** {link.question_ref}")
        st.write(f"**Text:** {link.question_text or '—'}")
        if link.question_context and link.question_context != link.question_text:
            st.write(f"**Inherited context:** {link.question_context}")
        st.write(f"**Marks:** {link.question_marks if link.question_marks is not None else '—'}")
        st.write(f"**Mark-scheme evidence:** {link.mark_scheme_evidence or '—'}")
    with st.container(border=True):
        st.subheader("Syllabus mapping")
        st.write(
            f"**Current compatibility:** {link.current_syllabus_compatibility.replace('_', ' ')}"
        )
        st.write(f"**Historically aligned:** {'Yes' if link.historical_alignment else 'No'}")
        if link.fallback_used:
            st.caption("Broad component-eligible fallback was used.")
        if link.review_reasons:
            st.write("**Review reasons:** " + "; ".join(link.review_reasons))
        if link.mapper_notes:
            st.caption(link.mapper_notes)
        if not link.mapped_outcomes:
            st.write("No syllabus outcome was accepted for this question.")
        for outcome in link.mapped_outcomes:
            with st.container(border=True):
                st.write(f"**{outcome.outcome_id}**")
                st.write(f"{outcome.topic_number} {outcome.topic_title}")
                st.write(f"{outcome.subtopic_number} {outcome.subtopic_title}")
                st.write(f"**Level:** {outcome.curriculum_level.title()}")
                st.write(f"**Confidence:** {outcome.confidence:.2f}")
                st.write(outcome.outcome_text)
                st.caption(f"Evidence: {outcome.evidence or '—'}")

    if mapping.validation and mapping.validation.issues:
        with st.expander("Mapping validation issues"):
            st.dataframe(
                [
                    {
                        "Severity": issue.severity.upper(),
                        "Code": issue.code,
                        "Question": issue.question_ref or "—",
                        "Outcome": issue.outcome_id or "—",
                        "Message": issue.message,
                    }
                    for issue in mapping.validation.issues
                ],
                hide_index=True,
                key="mapping_validation_issues",
            )
    json_text = question_syllabus_mapping_json(mapping)
    with st.expander("View mapping JSON"):
        st.json(mapping.model_dump(mode="json"))
    st.download_button(
        "Download Question-Syllabus Mapping JSON",
        data=json_text,
        file_name=(
            f"{Path(mapping.question_source_filename).stem}_to_"
            f"{mapping.syllabus_code}_{mapping.syllabus_exam_year_from}_"
            f"{mapping.syllabus_exam_year_to}.json"
        ),
        mime="application/json",
        key="download_question_syllabus_mapping",
    )


def display_analysis(bank: QuestionBank) -> None:
    st.header("Paper Summary")
    summary = bank.paper
    summary_row = st.container(horizontal=True)
    summary_row.metric("Subject", summary.subject)
    summary_row.metric("Level", summary.level)
    summary_row.metric("Syllabus code", summary.syllabus_code or "Not detected")
    summary_row.metric("Total questions detected", summary.total_questions)

    validation = bank.validation
    if validation:
        st.header("Extraction Validation")
        if validation.status == "fail":
            st.warning(
                "Validation found errors. The extraction was saved for inspection."
            )
        validation_row = st.container(horizontal=True)
        validation_row.metric("Status", validation.status.upper())
        validation_row.metric(
            "Questions",
            f"{validation.extracted_question_count} / "
            f"{validation.expected_question_count if validation.expected_question_count is not None else '—'}",
        )
        validation_row.metric(
            "Marks",
            f"{validation.extracted_total_marks if validation.extracted_total_marks is not None else '—'} / "
            f"{validation.expected_total_marks if validation.expected_total_marks is not None else '—'}",
        )
        validation_row.metric("Errors", validation.errors)
        validation_row.metric("Warnings", validation.warnings)
        if validation.issues:
            with st.expander("Validation issues"):
                st.dataframe(
                    [
                        {
                            "Severity": issue.severity.upper(),
                            "Code": issue.code,
                            "Question": issue.question_number or "—",
                            "Message": issue.message,
                        }
                        for issue in validation.issues
                    ],
                    hide_index=True,
                    key="validation_issues",
                )

    st.header("Question Analysis")
    rows = [
        {
            "Question": question.question_number,
            "Topic": question.topic,
            "Subtopic": question.subtopic,
            "Marks": question.marks,
            "Type": question.question_type,
            "Diagram": question.has_diagram,
            "Table": question.has_table,
            "Graph": question.has_graph,
            "Calculation": question.has_calculation,
        }
        for question in bank.questions
    ]
    st.dataframe(rows, hide_index=True, key="question_analysis")


def display_extracted_questions(bank: QuestionBank) -> None:
    st.header("Extracted Questions")
    selected_number = st.selectbox(
        "Question number",
        [question.question_number for question in bank.questions],
        key="selected_question",
    )
    question = next(
        item for item in bank.questions if item.question_number == selected_number
    )

    st.subheader(f"Question {question.question_number}")
    st.write(f"**Topic:** {question.topic}")
    st.write(f"**Subtopic:** {question.subtopic or 'Not determined'}")
    marks = question.marks if question.marks is not None else "Not determined"
    st.write(f"**Marks:** {marks}")
    st.write(question.question_text)

    def render_parts(parts: list[QuestionPart], depth: int = 0) -> None:
        for part in parts:
            marks = f" [{part.marks} marks]" if part.marks is not None else ""
            indent = "&nbsp;" * (depth * 4)
            st.markdown(f"{indent}({part.label}) {part.text}{marks}")
            render_parts(part.subparts, depth + 1)

    if question.parts:
        render_parts(question.parts)

    if question.options:
        for label, text in question.options.model_dump().items():
            st.write(f"**{label}.** {text or '[Could not be reliably extracted]'}")

    details = st.container(horizontal=True)
    details.write(f"**Source page:** {question.source_page or 'Not determined'}")
    details.write(f"**Diagram:** {'Yes' if question.has_diagram else 'No'}")
    details.write(f"**Table:** {'Yes' if question.has_table else 'No'}")
    details.write(f"**Graph:** {'Yes' if question.has_graph else 'No'}")
    details.write(f"**Calculation:** {'Yes' if question.has_calculation else 'No'}")
    st.write(f"**Extraction status:** {question.extraction_status}")

    if question.visuals:
        st.write("**Visuals**")
        for visual in question.visuals:
            source_page = visual.source_page or "Not determined"
            required = "Yes" if visual.required_to_answer else "No"
            st.write(
                f"- **{visual.visual_type.replace('_', ' ').title()}** "
                f"(source page: {source_page}) — {visual.description}; "
                f"required to answer: {required}"
            )

    json_text = question_bank_json(bank)
    with st.expander("View extracted JSON"):
        st.json(bank.model_dump(mode="json"))
    st.download_button(
        "Download Question Bank JSON",
        data=json_text,
        file_name=f"{Path(bank.paper.original_filename).stem}.json",
        mime="application/json",
    )


st.set_page_config(page_title="Cambridge AI Question Generator", page_icon="📘")
st.title("Cambridge AI Question Generator")
st.session_state.setdefault("question_bank", None)
st.session_state.setdefault("processed_path", None)
st.session_state.setdefault("extracted_mark_scheme", None)
st.session_state.setdefault("mark_scheme_processed_path", None)
st.session_state.setdefault("linked_question_bank", None)
st.session_state.setdefault("linked_processed_path", None)
st.session_state.setdefault("extracted_syllabus", None)
st.session_state.setdefault("syllabus_processed_path", None)
st.session_state.setdefault("question_syllabus_mapping", None)
st.session_state.setdefault("mapping_processed_path", None)
st.session_state.setdefault("generation_eligibility", None)
st.session_state.setdefault("eligibility_processed_path", None)
st.session_state.setdefault("generation_candidate_request", None)
st.session_state.setdefault("generation_candidate_selection", None)
st.session_state.setdefault("candidate_selection_processed_path", None)

subject = st.selectbox("Subject", SUBJECTS)
level = st.selectbox("Level", LEVELS)
uploaded_file = st.file_uploader("Upload a question paper", type=["pdf"])
mark_scheme_file = st.file_uploader(
    "Upload a mark scheme (metadata pairing only)",
    type=["pdf"],
    key="mark_scheme_uploader",
)

st.header("Cambridge syllabus")
syllabus_file = st.file_uploader(
    "Upload Cambridge syllabus",
    type=["pdf"],
    key="syllabus_uploader",
)
if st.button("Extract Syllabus"):
    if syllabus_file is None:
        st.warning("Please upload the Cambridge 0620 syllabus PDF first.")
    else:
        try:
            saved_syllabus = save_uploaded_pdf(syllabus_file, SYLLABUS_UPLOAD_DIR)
            with st.spinner("Extracting Cambridge 0620 syllabus taxonomy..."):
                syllabus = extract_cambridge_syllabus(
                    saved_syllabus, syllabus_file.name
                )
                syllabus_path = save_cambridge_syllabus(syllabus)
            st.session_state.extracted_syllabus = syllabus
            st.session_state.syllabus_processed_path = syllabus_path
            st.session_state.question_syllabus_mapping = None
            st.session_state.mapping_processed_path = None
            st.session_state.generation_eligibility = None
            st.session_state.eligibility_processed_path = None
            st.session_state.generation_candidate_request = None
            st.session_state.generation_candidate_selection = None
            st.session_state.candidate_selection_processed_path = None
            st.success(f"Syllabus saved to {syllabus_path}.")
        except UnsupportedSyllabusError as exc:
            st.error(str(exc))
        except MissingAPIKeyError as exc:
            st.error(str(exc))
        except InvalidPDFError as exc:
            st.error(f"Invalid PDF: {exc}")
        except AnalysisAPIError as exc:
            st.error(str(exc))
        except AnalysisValidationError as exc:
            st.error(f"Syllabus extraction validation failed: {exc}")
        except SyllabusSaveError as exc:
            st.error(str(exc))
        except OSError:
            st.error("The syllabus PDF could not be saved.")
        except Exception:
            st.error("An unexpected error occurred while extracting the syllabus.")

if uploaded_file is not None and mark_scheme_file is not None:
    display_mark_scheme_pairing(uploaded_file.name, mark_scheme_file)

if st.button("Extract Mark Scheme"):
    if mark_scheme_file is None:
        st.warning("Please upload a mark-scheme PDF first.")
    else:
        try:
            saved_mark_scheme = save_uploaded_pdf(
                mark_scheme_file, MARK_SCHEME_UPLOAD_DIR
            )
            with st.spinner("Extracting Cambridge mark scheme..."):
                mark_scheme = extract_mark_scheme(
                    saved_mark_scheme,
                    mark_scheme_file.name,
                    question_bank=st.session_state.question_bank,
                )
                mark_scheme_path = save_mark_scheme(mark_scheme)
            st.session_state.extracted_mark_scheme = mark_scheme
            st.session_state.mark_scheme_processed_path = mark_scheme_path
            st.session_state.linked_question_bank = None
            st.session_state.linked_processed_path = None
            st.session_state.question_syllabus_mapping = None
            st.session_state.mapping_processed_path = None
            st.session_state.generation_eligibility = None
            st.session_state.eligibility_processed_path = None
            st.session_state.generation_candidate_request = None
            st.session_state.generation_candidate_selection = None
            st.session_state.candidate_selection_processed_path = None
            st.success(f"Mark scheme saved to {mark_scheme_path}.")
        except MissingAPIKeyError as exc:
            st.error(str(exc))
        except InvalidMarkSchemeError as exc:
            st.error(str(exc))
        except InvalidPDFError as exc:
            st.error(f"Invalid PDF: {exc}")
        except AnalysisAPIError as exc:
            st.error(str(exc))
        except AnalysisValidationError as exc:
            st.error(f"Mark-scheme extraction validation failed: {exc}")
        except MarkSchemeSaveError as exc:
            st.error(str(exc))
        except OSError:
            st.error("The mark-scheme PDF could not be saved.")
        except Exception:
            st.error("An unexpected error occurred while extracting the mark scheme.")

if st.button("Analyse Question Paper", type="primary"):
    if uploaded_file is None:
        st.warning("Please upload a PDF question paper first.")
    elif is_cambridge_mark_scheme(uploaded_file.name):
        st.warning("The question-paper upload contains a Cambridge mark scheme.")
    else:
        try:
            saved_pdf = save_uploaded_pdf(uploaded_file)
            with st.spinner("Analysing Cambridge question paper..."):
                bank = extract_question_bank(
                    saved_pdf, uploaded_file.name, subject, level
                )
                processed_path = save_question_bank(bank)
            st.session_state.question_bank = bank
            st.session_state.processed_path = processed_path
            st.session_state.linked_question_bank = None
            st.session_state.linked_processed_path = None
            st.session_state.question_syllabus_mapping = None
            st.session_state.mapping_processed_path = None
            st.session_state.generation_eligibility = None
            st.session_state.eligibility_processed_path = None
            st.session_state.generation_candidate_request = None
            st.session_state.generation_candidate_selection = None
            st.session_state.candidate_selection_processed_path = None
            st.success(f"Question bank saved to {processed_path}.")
        except MissingAPIKeyError as exc:
            st.error(str(exc))
        except InvalidPDFError as exc:
            st.error(f"Invalid PDF: {exc}")
        except AnalysisAPIError as exc:
            st.error(str(exc))
        except AnalysisValidationError as exc:
            st.error(f"Extraction validation failed: {exc}")
        except QuestionBankSaveError as exc:
            st.error(str(exc))
        except OSError:
            st.error("The uploaded PDF could not be saved.")
        except Exception:
            st.error("An unexpected error occurred while extracting the paper.")

if bank := st.session_state.question_bank:
    display_analysis(bank)
    display_extracted_questions(bank)

if mark_scheme := st.session_state.extracted_mark_scheme:
    display_mark_scheme(mark_scheme)

if (
    st.session_state.question_bank is not None
    and st.session_state.extracted_mark_scheme is not None
):
    display_structure_check(
        st.session_state.extracted_mark_scheme,
        st.session_state.question_bank,
    )
    block_reason = linking_block_reason(
        st.session_state.question_bank,
        st.session_state.extracted_mark_scheme,
    )
    if block_reason:
        st.warning(block_reason)
    if st.button(
        "Link Question Paper and Mark Scheme",
        disabled=block_reason is not None,
    ):
        result = link_question_bank_and_mark_scheme(
            st.session_state.question_bank,
            st.session_state.extracted_mark_scheme,
        )
        if result.status != "linked" or result.linked_question_bank is None:
            st.error(f"Cannot link: {result.message}")
        else:
            try:
                linked_path = save_linked_question_bank(result.linked_question_bank)
                st.session_state.linked_question_bank = result.linked_question_bank
                st.session_state.linked_processed_path = linked_path
                st.session_state.question_syllabus_mapping = None
                st.session_state.mapping_processed_path = None
                st.session_state.generation_eligibility = None
                st.session_state.eligibility_processed_path = None
                st.session_state.generation_candidate_request = None
                st.session_state.generation_candidate_selection = None
                st.session_state.candidate_selection_processed_path = None
                st.success(f"Linked question bank saved to {linked_path}.")
            except LinkedQuestionBankSaveError as exc:
                st.error(str(exc))

if linked_bank := st.session_state.linked_question_bank:
    display_linked_question_bank(linked_bank)

if syllabus := st.session_state.extracted_syllabus:
    display_syllabus(syllabus)

guardrail_results: list[tuple[str, GuardrailResult]] = []
if st.session_state.extracted_syllabus is not None:
    guardrail_results.append(
        (
            "Artifact integrity",
            guard_can_use_syllabus(st.session_state.extracted_syllabus),
        )
    )
if (
    st.session_state.question_bank is not None
    and st.session_state.extracted_mark_scheme is not None
):
    guardrail_results.append(
        (
            "Document identity",
            guard_can_link_documents(
                st.session_state.question_bank,
                st.session_state.extracted_mark_scheme,
            ),
        )
    )
if (
    st.session_state.linked_question_bank is not None
    and st.session_state.extracted_syllabus is not None
):
    guardrail_results.append(
        (
            "Syllabus compatibility",
            guard_can_map_to_syllabus(
                st.session_state.linked_question_bank,
                st.session_state.extracted_syllabus,
            ),
        )
    )
elif (
    st.session_state.question_bank is not None
    and st.session_state.extracted_syllabus is not None
):
    guardrail_results.append(
        (
            "Syllabus compatibility",
            guard_question_bank_syllabus_compatibility(
                st.session_state.question_bank,
                st.session_state.extracted_syllabus,
            ),
        )
    )
display_guardrail_status(guardrail_results)

if (
    st.session_state.linked_question_bank is not None
    and st.session_state.extracted_syllabus is not None
):
    mapping_guard = guard_can_map_to_syllabus(
        st.session_state.linked_question_bank,
        st.session_state.extracted_syllabus,
    )
    if (
        mapping_guard.compatibility is not None
        and mapping_guard.compatibility.year_compatibility
        == "historical_out_of_range"
    ):
        st.warning(
            "Compatibility analysis only: this paper predates the selected "
            "syllabus edition."
        )
    if st.button(
        "Map Questions to Syllabus",
        disabled=not mapping_guard.allowed,
    ):
        try:
            with st.spinner("Mapping mark-bearing questions to syllabus outcomes..."):
                attempt = map_linked_question_bank_to_syllabus(
                    st.session_state.linked_question_bank,
                    st.session_state.extracted_syllabus,
                    st.session_state.question_bank,
                )
                if attempt.mapping is None:
                    st.error(attempt.message)
                else:
                    mapping_path = save_question_syllabus_mapping(attempt.mapping)
                    st.session_state.question_syllabus_mapping = attempt.mapping
                    st.session_state.mapping_processed_path = mapping_path
                    st.session_state.generation_eligibility = None
                    st.session_state.eligibility_processed_path = None
                    st.session_state.generation_candidate_request = None
                    st.session_state.generation_candidate_selection = None
                    st.session_state.candidate_selection_processed_path = None
                    st.success(f"Question-syllabus mapping saved to {mapping_path}.")
        except MissingAPIKeyError as exc:
            st.error(str(exc))
        except MappingSaveError as exc:
            st.error(str(exc))
        except Exception:
            st.error("An unexpected error occurred while mapping questions.")

if mapping := st.session_state.question_syllabus_mapping:
    display_question_syllabus_mapping(mapping)

eligibility_prerequisites = {
    "QuestionBank": st.session_state.question_bank,
    "MarkScheme": st.session_state.extracted_mark_scheme,
    "LinkedQuestionBank": st.session_state.linked_question_bank,
    "CambridgeSyllabus": st.session_state.extracted_syllabus,
    "QuestionSyllabusMapping": st.session_state.question_syllabus_mapping,
}
missing_eligibility_prerequisites = [
    name for name, artifact in eligibility_prerequisites.items() if artifact is None
]
st.subheader("Generation eligibility")
if missing_eligibility_prerequisites:
    st.caption(
        "Complete these prerequisites first: "
        + ", ".join(missing_eligibility_prerequisites)
        + "."
    )
if st.button(
    "Evaluate Generation Eligibility",
    disabled=bool(missing_eligibility_prerequisites),
):
    st.session_state.generation_eligibility = None
    st.session_state.eligibility_processed_path = None
    st.session_state.generation_candidate_request = None
    st.session_state.generation_candidate_selection = None
    st.session_state.candidate_selection_processed_path = None
    try:
        with st.spinner("Evaluating generation eligibility..."):
            eligibility = build_question_generation_eligibility(
                st.session_state.question_bank,
                st.session_state.extracted_mark_scheme,
                st.session_state.linked_question_bank,
                st.session_state.extracted_syllabus,
                st.session_state.question_syllabus_mapping,
            )
        st.session_state.generation_eligibility = eligibility
        if eligibility.validation and eligibility.validation.status == "fail":
            st.session_state.eligibility_processed_path = None
            st.session_state.generation_candidate_request = None
            st.session_state.generation_candidate_selection = None
            st.session_state.candidate_selection_processed_path = None
            st.error(
                "Generation eligibility was produced but failed deterministic validation."
            )
        else:
            eligibility_path = save_question_generation_eligibility(eligibility)
            st.session_state.eligibility_processed_path = eligibility_path
            if eligibility.summary.status == "pass_with_warnings":
                st.warning(
                    f"Generation eligibility saved to {eligibility_path} with "
                    "review or excluded references."
                )
            else:
                st.success(
                    f"Generation eligibility saved to {eligibility_path}."
                )
    except GenerationEligibilityBuildError as exc:
        st.error(f"Cannot evaluate generation eligibility: {exc}")
    except GenerationEligibilitySaveError as exc:
        st.error(str(exc))
    except Exception:
        st.error("An unexpected error occurred while evaluating generation eligibility.")

if eligibility := st.session_state.generation_eligibility:
    display_generation_eligibility(
        eligibility,
        st.session_state.question_syllabus_mapping,
        st.session_state.eligibility_processed_path,
    )


candidate_selection_prerequisites = {
    "QuestionBank": st.session_state.question_bank,
    "MarkScheme": st.session_state.extracted_mark_scheme,
    "LinkedQuestionBank": st.session_state.linked_question_bank,
    "CambridgeSyllabus": st.session_state.extracted_syllabus,
    "QuestionSyllabusMapping": st.session_state.question_syllabus_mapping,
    "GenerationEligibility": st.session_state.generation_eligibility,
}
missing_candidate_selection_prerequisites = [
    name
    for name, artifact in candidate_selection_prerequisites.items()
    if artifact is None
]
st.header("Generation source candidates")
st.write(
    "Select historical questions that can be used as reference material for "
    "future question generation. This step does not generate a new question."
)
if missing_candidate_selection_prerequisites:
    st.caption(
        "Complete these prerequisites first: "
        + ", ".join(missing_candidate_selection_prerequisites)
        + "."
    )
    st.button("Select source candidates", disabled=True)
else:
    candidate_syllabus = st.session_state.extracted_syllabus
    outcome_options = syllabus_outcome_options(candidate_syllabus)
    if not outcome_options:
        st.warning("The selected syllabus contains no learning outcomes.")
    else:
        outcome_labels = dict(outcome_options)
        marks_mode = st.selectbox(
            "Marks mode",
            ("Any marks", "Exact marks", "Marks range"),
            key="candidate_selection_marks_mode",
        )
        with st.form("generation_candidate_selection_form"):
            selected_outcome_id = st.selectbox(
                "Target syllabus outcome",
                [outcome_id for outcome_id, _ in outcome_options],
                format_func=lambda outcome_id: outcome_labels[outcome_id],
            )
            question_type_label = st.segmented_control(
                "Question type",
                ("MCQ", "Structured theory"),
                default="MCQ",
            )
            candidate_route_label = st.segmented_control(
                "Candidate route",
                ("Core", "Extended", "Any"),
                default="Extended",
            )
            exact_marks = None
            minimum_marks = None
            maximum_marks = None
            if marks_mode == "Exact marks":
                exact_marks = st.number_input(
                    "Exact marks", min_value=1, value=1, step=1
                )
            elif marks_mode == "Marks range":
                marks_row = st.container(horizontal=True)
                minimum_marks = marks_row.number_input(
                    "Minimum marks", min_value=1, value=1, step=1
                )
                maximum_marks = marks_row.number_input(
                    "Maximum marks", min_value=1, value=2, step=1
                )
            visual_policy_label = st.segmented_control(
                "Visual policy",
                ("Any", "Require visual", "No visual"),
                default="Any",
            )
            st.caption(
                "Structured-theory question-side visual metadata may be unknown "
                "at individual leaf-question level, so strict visual filtering "
                "can reduce the available source pool."
            )
            single_outcome_only = st.checkbox(
                "Require single-outcome source", value=False
            )
            max_candidates = st.number_input(
                "Maximum candidates",
                min_value=1,
                max_value=50,
                value=10,
                step=1,
            )
            candidate_selection_submitted = st.form_submit_button(
                "Select source candidates",
                icon=":material/filter_alt:",
            )

        if candidate_selection_submitted:
            st.session_state.generation_candidate_request = None
            st.session_state.generation_candidate_selection = None
            st.session_state.candidate_selection_processed_path = None
            try:
                question_type = {
                    "MCQ": "multiple_choice",
                    "Structured theory": "structured_theory",
                }[question_type_label]
                candidate_route = {
                    "Core": "core",
                    "Extended": "extended",
                    "Any": "any",
                }[candidate_route_label]
                visual_policy = {
                    "Any": "any",
                    "Require visual": "require_visual",
                    "No visual": "no_visual",
                }[visual_policy_label]
                candidate_request = GenerationCandidateRequest(
                    syllabus_code=candidate_syllabus.syllabus_code,
                    syllabus_version=candidate_syllabus.syllabus_version,
                    target_outcome_ids=[selected_outcome_id],
                    question_type=question_type,
                    candidate_route=candidate_route,
                    exact_marks=(
                        int(exact_marks) if exact_marks is not None else None
                    ),
                    min_marks=(
                        int(minimum_marks)
                        if minimum_marks is not None
                        else None
                    ),
                    max_marks=(
                        int(maximum_marks)
                        if maximum_marks is not None
                        else None
                    ),
                    visual_policy=visual_policy,
                    single_outcome_only=single_outcome_only,
                    max_candidates=int(max_candidates),
                )
                st.session_state.generation_candidate_request = candidate_request
                with st.spinner("Selecting deterministic source candidates..."):
                    candidate_result = build_generation_candidate_selection(
                        candidate_request,
                        st.session_state.generation_eligibility,
                        st.session_state.linked_question_bank,
                        st.session_state.question_syllabus_mapping,
                        candidate_syllabus,
                    )
                st.session_state.generation_candidate_selection = candidate_result
                if (
                    candidate_result.validation is not None
                    and candidate_result.validation.status == "fail"
                ):
                    st.error(
                        "Candidate selection was produced but failed deterministic "
                        "validation and was not saved."
                    )
                else:
                    candidate_path = save_generation_candidate_selection(
                        candidate_result
                    )
                    st.session_state.candidate_selection_processed_path = (
                        candidate_path
                    )
                    if candidate_result.candidates:
                        st.success(
                            f"Candidate selection saved to {candidate_path}."
                        )
                    else:
                        st.info(
                            "Candidate selection completed with no matching "
                            f"sources and was saved to {candidate_path}."
                        )
            except ValidationError as exc:
                st.error(f"Invalid candidate-selection request: {exc}")
            except GenerationCandidateSelectionBuildError as exc:
                st.error(f"Cannot select source candidates: {exc}")
            except GenerationCandidateSelectionSaveError as exc:
                st.error(str(exc))
            except Exception:
                st.error(
                    "An unexpected error occurred while selecting source candidates."
                )

if candidate_selection := st.session_state.generation_candidate_selection:
    display_generation_candidate_selection(
        candidate_selection,
        st.session_state.extracted_syllabus,
        st.session_state.candidate_selection_processed_path,
    )