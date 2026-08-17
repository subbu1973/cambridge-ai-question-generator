import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from services.openai_service import (
    AnalysisValidationError,
    ConstrainedMarkSchemeExtraction,
    ExtractedQuestion,
    MarkScheme,
    MarkSchemeEntry,
    MarkSchemeEntryContent,
    MarkSchemeMarkPoint,
    MarkSchemePaper,
    QuestionBank,
    QuestionBankPaper,
    QuestionPart,
    _mark_scheme_reference_context,
    _reconstruct_constrained_mark_scheme,
    _uses_reference_constrained_extraction,
    build_mark_scheme_alignment_context,
    InvalidMarkSchemeError,
    extract_mark_scheme,
    mark_scheme_json,
    parse_cambridge_filename,
    validate_mark_scheme,
    validate_mark_scheme_against_question_bank,
)


def make_paper(
    paper_type: str = "multiple_choice", total_marks: int | None = 40
) -> MarkSchemePaper:
    return MarkSchemePaper(
        original_filename="0620_s20_ms_21.pdf",
        syllabus_code="0620",
        year="2020",
        session_code="s",
        session="May/June",
        paper="21",
        paper_number="2",
        variant="1",
        document_type="mark_scheme",
        identity_key="0620|2020|s|2|1",
        paper_type=paper_type,
        total_marks=total_marks,
    )


def make_entry(**updates) -> MarkSchemeEntry:
    data = {
        "question_ref": "1",
        "marks": 1,
        "correct_option": "D",
        "answer_text": "D",
        "mark_points": [],
        "selection_rule": None,
        "allow_ecf": False,
        "has_visual_answer": False,
        "source_page": 3,
        "extraction_status": "complete",
    }
    data.update(updates)
    return MarkSchemeEntry(**data)


def make_content(**updates) -> MarkSchemeEntryContent:
    data = {
        "marks": 1,
        "correct_option": None,
        "answer_text": "Visible marking content",
        "mark_points": [],
        "selection_rule": None,
        "allow_ecf": False,
        "has_visual_answer": False,
        "source_page": 3,
        "extraction_status": "complete",
    }
    data.update(updates)
    return MarkSchemeEntryContent(**data)


def make_constrained(entries) -> ConstrainedMarkSchemeExtraction:
    return ConstrainedMarkSchemeExtraction(
        paper_type="structured_theory",
        total_marks=sum(entry.marks or 0 for entry in entries),
        entries=entries,
        general_marking_principles=[],
        science_marking_principles=[],
    )


def make_question(number: str, marks: int | None = 1, parts=None) -> ExtractedQuestion:
    return ExtractedQuestion(
        question_number=number,
        source_page=1,
        topic="Chemistry",
        subtopic=None,
        marks=marks,
        question_type="structured",
        question_text=f"Question {number}",
        options=None,
        has_diagram=False,
        has_table=False,
        has_graph=False,
        has_calculation=False,
        extraction_status="complete",
        parts=parts or [],
    )


def make_question_bank(
    questions: list[ExtractedQuestion], filename: str = "0620_s20_qp_21.pdf"
) -> QuestionBank:
    paper_number = filename.split("_")[-1].split(".")[0][0]
    variant = filename.split("_")[-1].split(".")[0][1]
    return QuestionBank(
        paper=QuestionBankPaper(
            original_filename=filename,
            subject="Chemistry",
            level="IGCSE Grade 9/10",
            syllabus_code="0620",
            year="2020",
            session="May/June",
            paper=f"{paper_number}{variant}",
            paper_number=paper_number,
            variant=variant,
            paper_type="structured_theory",
            total_marks=sum(question.marks or 0 for question in questions),
            duration_minutes=75,
            total_questions=len(questions),
        ),
        questions=questions,
    )


def make_structured_bank() -> QuestionBank:
    leaves = [
        QuestionPart(
            label=roman,
            text=f"Part {roman}",
            marks=1,
            source_page=1,
            extraction_status="complete",
        )
        for roman in ("i", "ii", "iii")
    ]
    parent = QuestionPart(
        label="c",
        text="Parent instruction",
        marks=None,
        source_page=1,
        subparts=leaves,
        extraction_status="complete",
    )
    return make_question_bank([make_question("6", marks=3, parts=[parent])])


class MarkSchemeTests(unittest.TestCase):
    def test_valid_mcq_entry(self) -> None:
        entry = make_entry()
        self.assertEqual(entry.correct_option, "D")
        self.assertEqual(entry.question_ref, "1")

    def test_mcq_option_outside_a_to_d_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            make_entry(correct_option="E")

    def test_structured_entry_accepts_m_codes(self) -> None:
        entry = make_entry(
            question_ref="1(a)(i)",
            marks=3,
            correct_option=None,
            answer_text="Calculation shown",
            mark_points=[
                MarkSchemeMarkPoint(code="M1", text="mol of NaOH", marks=1),
                MarkSchemeMarkPoint(code="M2", text="mol of acid", marks=1),
                MarkSchemeMarkPoint(code="M3", text="concentration", marks=1),
            ],
        )
        self.assertEqual([point.code for point in entry.mark_points], ["M1", "M2", "M3"])

    def test_selection_rule_validates(self) -> None:
        entry = make_entry(
            correct_option=None,
            selection_rule="any two from",
            mark_points=[
                MarkSchemeMarkPoint(text="point one", marks=1),
                MarkSchemeMarkPoint(text="point two", marks=1),
                MarkSchemeMarkPoint(text="point three", marks=1),
            ],
        )
        self.assertEqual(entry.selection_rule, "any two from")

    def test_allow_ecf_validates(self) -> None:
        self.assertTrue(make_entry(correct_option=None, allow_ecf=True).allow_ecf)

    def test_visual_answer_validates(self) -> None:
        entry = make_entry(
            correct_option=None,
            has_visual_answer=True,
            answer_text="Arrow at lower inlet",
        )
        self.assertTrue(entry.has_visual_answer)

    def test_duplicate_question_ref_fails_local_validation(self) -> None:
        mark_scheme = MarkScheme(
            paper=make_paper(),
            entries=[make_entry(), make_entry()],
            general_marking_principles=[],
            science_marking_principles=[],
        )
        summary = validate_mark_scheme(mark_scheme)
        self.assertEqual(summary.status, "fail")
        self.assertIn("QUESTION_REF_DUPLICATE", {issue.code for issue in summary.issues})

    def test_filename_metadata_remains_correct(self) -> None:
        metadata = parse_cambridge_filename("0620_s20_ms_41.pdf")
        self.assertIsNotNone(metadata)
        assert metadata is not None
        self.assertEqual(metadata.identity_key, "0620|2020|s|4|1")
        self.assertEqual(metadata.document_type, "mark_scheme")

    def test_serialization_round_trip(self) -> None:
        original = MarkScheme(
            paper=make_paper(),
            entries=[make_entry(answer_text="ΔH is negative")],
            general_marking_principles=["Marks are awarded positively."],
            science_marking_principles=["Allow correct chemical formulae."],
        )
        restored = MarkScheme.model_validate(json.loads(mark_scheme_json(original)))
        self.assertEqual(restored, original)
        self.assertEqual(restored.entries[0].answer_text, "ΔH is negative")

    def test_mcq_missing_correct_option_warns(self) -> None:
        mark_scheme = MarkScheme(
            paper=make_paper(total_marks=1),
            entries=[make_entry(correct_option=None)],
            general_marking_principles=[],
            science_marking_principles=[],
        )
        summary = validate_mark_scheme(mark_scheme)
        self.assertEqual(summary.status, "pass_with_warnings")
        self.assertIn(
            "MCQ_CORRECT_OPTION_MISSING", {issue.code for issue in summary.issues}
        )

    def test_blank_question_ref_fails_local_validation(self) -> None:
        mark_scheme = MarkScheme(
            paper=make_paper("structured_theory"),
            entries=[make_entry(question_ref="   ", correct_option=None)],
            general_marking_principles=[],
            science_marking_principles=[],
        )
        self.assertEqual(validate_mark_scheme(mark_scheme).status, "fail")

    def test_invalid_source_page_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            make_entry(source_page=0)

    def test_question_paper_is_rejected_before_openai_client(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "paper.pdf"
            pdf_path.write_bytes(b"%PDF-1.7\n")
            with patch(
                "services.openai_service.create_openai_client"
            ) as create_client:
                with self.assertRaises(InvalidMarkSchemeError):
                    extract_mark_scheme(pdf_path, "0620_s20_qp_41.pdf")
                create_client.assert_not_called()

    def test_sequential_roman_numeral_references_are_valid(self) -> None:
        mark_scheme = MarkScheme(
            paper=make_paper("structured_theory", total_marks=3),
            entries=[
                make_entry(question_ref="6(c)(i)", correct_option=None),
                make_entry(question_ref="6(c)(ii)", correct_option=None),
                make_entry(question_ref="6(c)(iii)", correct_option=None),
            ],
            general_marking_principles=[],
            science_marking_principles=[],
        )
        self.assertEqual(validate_mark_scheme(mark_scheme).status, "pass")

    def test_duplicate_roman_numeral_reference_is_reported(self) -> None:
        mark_scheme = MarkScheme(
            paper=make_paper("structured_theory", total_marks=2),
            entries=[
                make_entry(question_ref="6(c)(ii)", correct_option=None),
                make_entry(question_ref="6(c)(ii)", correct_option=None),
            ],
            general_marking_principles=[],
            science_marking_principles=[],
        )
        summary = validate_mark_scheme(mark_scheme)
        self.assertIn(
            "QUESTION_REF_DUPLICATE", {issue.code for issue in summary.issues}
        )

    def test_chemical_equation_is_valid_as_text_answer(self) -> None:
        entry = make_entry(
            question_ref="3(a)(i)",
            correct_option=None,
            answer_text="2H₂ + O₂ → 2H₂O",
            has_visual_answer=False,
        )
        self.assertFalse(entry.has_visual_answer)

    def test_structural_formula_drawing_is_valid_as_visual_answer(self) -> None:
        entry = make_entry(
            question_ref="6(c)(ii)",
            correct_option=None,
            answer_text="Displayed structural formula",
            has_visual_answer=True,
        )
        self.assertTrue(entry.has_visual_answer)

    def test_mark_scheme_total_matches(self) -> None:
        mark_scheme = MarkScheme(
            paper=make_paper("structured_theory", total_marks=80),
            entries=[
                make_entry(question_ref="1", marks=40, correct_option=None),
                make_entry(question_ref="2", marks=40, correct_option=None),
            ],
            general_marking_principles=[],
            science_marking_principles=[],
        )
        self.assertEqual(validate_mark_scheme(mark_scheme).status, "pass")

    def test_mark_scheme_total_mismatch_fails(self) -> None:
        mark_scheme = MarkScheme(
            paper=make_paper("structured_theory", total_marks=80),
            entries=[
                make_entry(question_ref="1", marks=40, correct_option=None),
                make_entry(question_ref="2", marks=39, correct_option=None),
            ],
            general_marking_principles=[],
            science_marking_principles=[],
        )
        summary = validate_mark_scheme(mark_scheme)
        self.assertEqual(summary.status, "fail")
        self.assertIn(
            "MARK_SCHEME_TOTAL_MISMATCH", {issue.code for issue in summary.issues}
        )

    def test_incomplete_mark_scheme_total_warns_without_zero_fill(self) -> None:
        mark_scheme = MarkScheme(
            paper=make_paper("structured_theory", total_marks=80),
            entries=[
                make_entry(question_ref="1", marks=40, correct_option=None),
                make_entry(question_ref="2", marks=None, correct_option=None),
            ],
            general_marking_principles=[],
            science_marking_principles=[],
        )
        summary = validate_mark_scheme(mark_scheme)
        codes = {issue.code for issue in summary.issues}
        self.assertEqual(summary.status, "pass_with_warnings")
        self.assertIn("MARK_SCHEME_MARKS_INCOMPLETE", codes)
        self.assertNotIn("MARK_SCHEME_TOTAL_MISMATCH", codes)

    def test_structure_check_accepts_sequential_leaf_references(self) -> None:
        mark_scheme = MarkScheme(
            paper=make_paper("structured_theory", 3),
            entries=[make_entry(question_ref=f"6(c)({r})", correct_option=None) for r in ("i", "ii", "iii")],
            general_marking_principles=[], science_marking_principles=[],
        )
        check = validate_mark_scheme_against_question_bank(mark_scheme, make_structured_bank())
        self.assertEqual(check.status, "pass")
        self.assertEqual(check.matched_reference_count, 3)

    def test_duplicate_reference_also_reports_missing_leaf(self) -> None:
        mark_scheme = MarkScheme(
            paper=make_paper("structured_theory", 3),
            entries=[make_entry(question_ref=f"6(c)({r})", correct_option=None) for r in ("i", "ii", "ii")],
            general_marking_principles=[], science_marking_principles=[],
        )
        codes = {issue.code for issue in validate_mark_scheme(mark_scheme, make_structured_bank()).issues}
        self.assertIn("QUESTION_REF_DUPLICATE", codes)
        self.assertIn("MARK_SCHEME_REF_MISSING", codes)

    def test_extra_reference_is_reported(self) -> None:
        refs = ("i", "ii", "iii", "iv")
        mark_scheme = MarkScheme(
            paper=make_paper("structured_theory", 4),
            entries=[make_entry(question_ref=f"6(c)({r})", correct_option=None) for r in refs],
            general_marking_principles=[], science_marking_principles=[],
        )
        check = validate_mark_scheme_against_question_bank(mark_scheme, make_structured_bank())
        self.assertEqual(check.extra_references, ["6(c)(iv)"])
        self.assertIn("MARK_SCHEME_REF_NOT_IN_QUESTION_PAPER", {i.code for i in check.issues})

    def test_leaf_mark_mismatch_is_reported(self) -> None:
        mark_scheme = MarkScheme(
            paper=make_paper("structured_theory", 4),
            entries=[make_entry(question_ref=f"6(c)({r})", marks=2 if r == "ii" else 1, correct_option=None) for r in ("i", "ii", "iii")],
            general_marking_principles=[], science_marking_principles=[],
        )
        check = validate_mark_scheme_against_question_bank(mark_scheme, make_structured_bank())
        self.assertEqual(check.mark_mismatches, 1)
        self.assertIn("QUESTION_MARK_SCHEME_MARK_MISMATCH", {i.code for i in check.issues})

    def test_parent_without_marks_is_not_required(self) -> None:
        mark_scheme = MarkScheme(
            paper=make_paper("structured_theory", 3),
            entries=[make_entry(question_ref=f"6(c)({r})", correct_option=None) for r in ("i", "ii", "iii")],
            general_marking_principles=[], science_marking_principles=[],
        )
        check = validate_mark_scheme_against_question_bank(mark_scheme, make_structured_bank())
        self.assertNotIn("6(c)", check.missing_references)

    def test_standalone_question_reference_matches(self) -> None:
        bank = make_question_bank([make_question("4", marks=6)])
        mark_scheme = MarkScheme(
            paper=make_paper("structured_theory", 6),
            entries=[make_entry(question_ref="4", marks=6, correct_option=None)],
            general_marking_principles=[], science_marking_principles=[],
        )
        self.assertEqual(validate_mark_scheme_against_question_bank(mark_scheme, bank).status, "pass")

    def test_forty_question_mcq_structure_matches(self) -> None:
        bank = make_question_bank([make_question(str(i)) for i in range(1, 41)])
        mark_scheme = MarkScheme(
            paper=make_paper(),
            entries=[make_entry(question_ref=str(i)) for i in range(1, 41)],
            general_marking_principles=[], science_marking_principles=[],
        )
        check = validate_mark_scheme_against_question_bank(mark_scheme, bank)
        self.assertEqual((check.status, check.matched_reference_count), ("pass", 40))

    def test_different_document_identity_is_not_applicable(self) -> None:
        bank = make_question_bank([make_question("1")], "0620_s20_qp_41.pdf")
        mark_scheme = MarkScheme(
            paper=make_paper(), entries=[make_entry()],
            general_marking_principles=[], science_marking_principles=[],
        )
        check = validate_mark_scheme_against_question_bank(mark_scheme, bank)
        self.assertFalse(check.applicable)
        self.assertEqual(check.status, "not_applicable")
        structural_codes = {
            "MARK_SCHEME_REF_NOT_IN_QUESTION_PAPER",
            "MARK_SCHEME_REF_MISSING",
            "QUESTION_MARK_SCHEME_MARK_MISMATCH",
        }
        codes = {issue.code for issue in validate_mark_scheme(mark_scheme, bank).issues}
        self.assertTrue(structural_codes.isdisjoint(codes))

    def test_reference_prompt_requires_coverage_without_inventing_rows(self) -> None:
        context = _mark_scheme_reference_context(make_structured_bank())
        self.assertIn("mark-bearing leaf references expected in the paper", context)
        self.assertIn("FINAL CANONICAL-REFERENCE COVERAGE CHECK", context)
        self.assertIn("compare every extracted question_ref", context)
        self.assertIn("(i), (ii), (iii)", context)
        self.assertIn('extraction_status="needs_review"', context)
        self.assertIn("reaction-name or reaction-type answer", context)
        self.assertIn("Do not invent a row", context)

    def test_explicit_drawing_request_keeps_visual_warning_safeguard(self) -> None:
        question = make_question("3", marks=1).model_copy(
            update={"question_text": "Draw the displayed structure."}
        )
        bank = make_question_bank([question])
        mark_scheme = MarkScheme(
            paper=make_paper("structured_theory", 1),
            entries=[make_entry(question_ref="3", correct_option=None)],
            general_marking_principles=[],
            science_marking_principles=[],
        )
        codes = {
            issue.code
            for issue in validate_mark_scheme_against_question_bank(
                mark_scheme, bank
            ).issues
        }
        self.assertIn("MARK_SCHEME_CONTENT_ALIGNMENT_SUSPICIOUS", codes)

    def test_constrained_reconstruction_assigns_ordered_refs_locally(self) -> None:
        context = build_mark_scheme_alignment_context(make_structured_bank())
        metadata = parse_cambridge_filename("0620_s20_ms_41.pdf")
        assert metadata is not None
        result = _reconstruct_constrained_mark_scheme(
            make_constrained([make_content(), make_content(), make_content()]),
            context,
            metadata,
        )
        self.assertEqual(
            [entry.question_ref for entry in result.entries],
            ["6(c)(i)", "6(c)(ii)", "6(c)(iii)"],
        )

    def test_constrained_content_slot_rejects_question_ref(self) -> None:
        with self.assertRaises(ValidationError):
            MarkSchemeEntryContent(
                **make_content().model_dump(), question_ref="1(a)"
            )

    def test_constrained_reconstruction_rejects_too_few_slots(self) -> None:
        metadata = parse_cambridge_filename("0620_s20_ms_41.pdf")
        assert metadata is not None
        with self.assertRaisesRegex(
            AnalysisValidationError, "CONSTRAINED_ENTRY_COUNT_MISMATCH"
        ):
            _reconstruct_constrained_mark_scheme(
                make_constrained([make_content(), make_content()]),
                build_mark_scheme_alignment_context(make_structured_bank()),
                metadata,
            )

    def test_constrained_reconstruction_rejects_too_many_slots(self) -> None:
        metadata = parse_cambridge_filename("0620_s20_ms_41.pdf")
        assert metadata is not None
        with self.assertRaisesRegex(
            AnalysisValidationError, "CONSTRAINED_ENTRY_COUNT_MISMATCH"
        ):
            _reconstruct_constrained_mark_scheme(
                make_constrained([make_content() for _ in range(4)]),
                build_mark_scheme_alignment_context(make_structured_bank()),
                metadata,
            )

    def test_standalone_question_reconstructs_one_local_slot(self) -> None:
        context = build_mark_scheme_alignment_context(
            make_question_bank([make_question("4", marks=6)])
        )
        metadata = parse_cambridge_filename("0620_s20_ms_61.pdf")
        assert metadata is not None
        result = _reconstruct_constrained_mark_scheme(
            make_constrained([make_content(marks=6)]), context, metadata
        )
        self.assertEqual([entry.question_ref for entry in result.entries], ["4"])

    def test_alignment_context_excludes_null_mark_parent(self) -> None:
        context = build_mark_scheme_alignment_context(make_structured_bank())
        self.assertEqual(
            [item.question_ref for item in context],
            ["6(c)(i)", "6(c)(ii)", "6(c)(iii)"],
        )
        self.assertNotIn("6(c)", [item.question_ref for item in context])

    def test_constrained_mode_requires_matching_structured_identity(self) -> None:
        metadata = parse_cambridge_filename("0620_s20_ms_41.pdf")
        assert metadata is not None
        matching = make_question_bank([make_question("1")], "0620_s20_qp_41.pdf")
        mismatched = make_question_bank([make_question("1")], "0620_s20_qp_42.pdf")
        self.assertTrue(_uses_reference_constrained_extraction(metadata, matching))
        self.assertFalse(_uses_reference_constrained_extraction(metadata, mismatched))

    def test_paper_two_keeps_independent_extraction_mode(self) -> None:
        metadata = parse_cambridge_filename("0620_s20_ms_21.pdf")
        assert metadata is not None
        matching = make_question_bank([make_question("1")], "0620_s20_qp_21.pdf")
        self.assertFalse(_uses_reference_constrained_extraction(metadata, matching))

    def test_constrained_result_serializes_as_public_mark_scheme(self) -> None:
        context = build_mark_scheme_alignment_context(make_structured_bank())
        metadata = parse_cambridge_filename("0620_s20_ms_41.pdf")
        assert metadata is not None
        result = _reconstruct_constrained_mark_scheme(
            make_constrained([make_content() for _ in context]), context, metadata
        )
        payload = json.loads(mark_scheme_json(result))
        self.assertIn("question_ref", payload["entries"][0])
        self.assertNotIn("alignment_context", payload)
        self.assertNotIn("extraction_mode", payload)

    def test_reaction_name_with_visual_structure_warns(self) -> None:
        question = make_question("3").model_copy(
            update={"question_text": "State the name of this type of reaction."}
        )
        bank = make_question_bank([question])
        mark_scheme = MarkScheme(
            paper=make_paper("structured_theory", 1),
            entries=[
                make_entry(
                    question_ref="3",
                    correct_option=None,
                    answer_text="Displayed structural formula",
                    has_visual_answer=True,
                )
            ],
            general_marking_principles=[],
            science_marking_principles=[],
        )
        codes = {
            issue.code
            for issue in validate_mark_scheme_against_question_bank(
                mark_scheme, bank
            ).issues
        }
        self.assertIn("MARK_SCHEME_CONTENT_ALIGNMENT_SUSPICIOUS", codes)


if __name__ == "__main__":
    unittest.main()
