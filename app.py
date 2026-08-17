import re
from pathlib import Path

import streamlit as st

from services.guardrails import (
    GuardrailResult,
    guard_can_link_documents,
    guard_can_map_to_syllabus,
    guard_can_use_syllabus,
    guard_question_bank_syllabus_compatibility,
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
