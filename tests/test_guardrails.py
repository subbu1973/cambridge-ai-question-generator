import json
import unittest

from services.guardrails import (
    GuardrailResult,
    SourceOfTruth,
    allowed_assessment_objectives_for_component,
    authoritative_source_for,
    component_for_paper,
    guard_can_link_documents,
    guard_can_map_to_syllabus,
    guard_can_use_syllabus,
    guard_question_bank_syllabus_compatibility,
    is_curriculum_level_allowed_for_component,
)
from services.openai_service import (
    CambridgeSyllabus,
    ExtractedQuestion,
    MarkScheme,
    MarkSchemeEntry,
    MarkSchemePaper,
    MarkSchemeValidationSummary,
    QuestionBank,
    QuestionBankPaper,
    SyllabusComponent,
    SyllabusValidationSummary,
    ValidationSummary,
    link_question_bank_and_mark_scheme,
)


def validation(status="pass"):
    return ValidationSummary(
        status=status,
        errors=1 if status == "fail" else 0,
        warnings=0,
        infos=0,
        issues=[],
        expected_question_count=1,
        extracted_question_count=1,
        expected_total_marks=1,
        extracted_total_marks=1,
    )


def make_bank(year="2024", component="4", code="0620", status="pass"):
    filename = f"{code}_s{year[-2:]}_qp_{component}1.pdf"
    return QuestionBank(
        paper=QuestionBankPaper(
            original_filename=filename,
            subject="Chemistry",
            level="IGCSE Grade 9/10",
            syllabus_code=code,
            year=year,
            session="May/June",
            paper=f"{component}1",
            paper_number=component,
            variant="1",
            paper_type=(
                "multiple_choice"
                if component in {"1", "2"}
                else "practical_planning"
                if component == "6"
                else "structured_practical"
                if component == "5"
                else "structured_theory"
            ),
            total_marks=1,
            duration_minutes=75,
            total_questions=1,
        ),
        questions=[
            ExtractedQuestion(
                question_number="1",
                source_page=1,
                topic="Chemistry",
                subtopic=None,
                marks=1,
                question_type="structured",
                question_text="Question",
                options=None,
                has_diagram=False,
                has_table=False,
                has_graph=False,
                has_calculation=False,
                extraction_status="complete",
            )
        ],
        validation=validation(status),
    )


def make_mark_scheme(year="2024", component="4", status="pass"):
    return MarkScheme(
        paper=MarkSchemePaper(
            original_filename=f"0620_s{year[-2:]}_ms_{component}1.pdf",
            syllabus_code="0620",
            year=year,
            session_code="s",
            session="May/June",
            paper=f"{component}1",
            paper_number=component,
            variant="1",
            document_type="mark_scheme",
            identity_key=f"0620|{year}|s|{component}|1",
            paper_type="structured_theory",
            total_marks=1,
        ),
        entries=[
            MarkSchemeEntry(
                question_ref="1",
                marks=1,
                correct_option=None,
                answer_text="Answer",
                mark_points=[],
                selection_rule=None,
                allow_ecf=False,
                has_visual_answer=False,
                source_page=2,
                extraction_status="complete",
            )
        ],
        general_marking_principles=[],
        science_marking_principles=[],
        validation=MarkSchemeValidationSummary(
            status=status,
            errors=1 if status == "fail" else 0,
            warnings=0,
            issues=[],
        ),
    )


def make_syllabus(code="0620", status="pass"):
    components = [
        SyllabusComponent(
            paper_number=number,
            name=name,
            duration_minutes=duration,
            total_marks=marks,
            assessment_objectives=aos,
            candidate_route=route,
            notes=[],
        )
        for number, name, duration, marks, aos, route in [
            ("1", "Multiple Choice (Core)", 45, 40, ["AO1", "AO2"], "core"),
            ("2", "Multiple Choice (Extended)", 45, 40, ["AO1", "AO2"], "extended"),
            ("3", "Theory (Core)", 75, 80, ["AO1", "AO2"], "core"),
            ("4", "Theory (Extended)", 75, 80, ["AO1", "AO2"], "extended"),
            ("5", "Practical Test", 75, 40, ["AO3"], "all"),
            ("6", "Alternative to Practical", 60, 40, ["AO3"], "all"),
        ]
    ]
    return CambridgeSyllabus(
        syllabus_code=code,
        subject="Chemistry",
        qualification="Cambridge IGCSE",
        syllabus_version="2",
        exam_year_from=2023,
        exam_year_to=2025,
        sessions=["June", "November", "March (India only)"],
        topics=[],
        assessment_objectives=[],
        components=components,
        source_filename=f"{code}_2023_2025.pdf",
        validation=SyllabusValidationSummary(
            status=status,
            errors=1 if status == "fail" else 0,
            warnings=0,
            infos=0,
            issues=[],
        ),
    )


def make_linked(year="2024", component="4"):
    result = link_question_bank_and_mark_scheme(
        make_bank(year, component), make_mark_scheme(year, component)
    )
    assert result.linked_question_bank is not None
    return result.linked_question_bank


class GuardrailTests(unittest.TestCase):
    def test_valid_artifacts_pass(self):
        self.assertEqual(
            guard_can_link_documents(make_bank(), make_mark_scheme()).status, "pass"
        )
        self.assertEqual(
            guard_can_map_to_syllabus(make_linked(), make_syllabus()).status, "pass"
        )

    def test_question_bank_validation_failure_blocks(self):
        result = guard_can_link_documents(make_bank(status="fail"), make_mark_scheme())
        self.assertFalse(result.allowed)
        self.assertIn("QUESTION_BANK_VALIDATION_FAILED", {i.code for i in result.issues})

    def test_mark_scheme_validation_failure_blocks(self):
        result = guard_can_link_documents(make_bank(), make_mark_scheme(status="fail"))
        self.assertIn("MARK_SCHEME_VALIDATION_FAILED", {i.code for i in result.issues})
        self.assertFalse(result.allowed)

    def test_syllabus_validation_failure_blocks(self):
        result = guard_can_use_syllabus(make_syllabus(status="fail"))
        self.assertIn("SYLLABUS_VALIDATION_FAILED", {i.code for i in result.issues})
        self.assertFalse(result.allowed)

    def test_syllabus_code_mismatch_blocks(self):
        result = guard_question_bank_syllabus_compatibility(
            make_bank(), make_syllabus("9701")
        )
        self.assertEqual(result.status, "fail")
        self.assertIn("SYLLABUS_CODE_MISMATCH", {i.code for i in result.issues})

    def test_historical_question_is_allowed_with_warning(self):
        result = guard_question_bank_syllabus_compatibility(
            make_bank("2020"), make_syllabus()
        )
        self.assertTrue(result.allowed)
        self.assertEqual(result.status, "pass_with_warnings")
        self.assertEqual(result.compatibility.year_compatibility, "historical_out_of_range")
        self.assertIn("SYLLABUS_YEAR_OUT_OF_RANGE", {i.code for i in result.issues})

    def test_in_range_question_passes_without_year_warning(self):
        result = guard_question_bank_syllabus_compatibility(
            make_bank("2024"), make_syllabus()
        )
        self.assertEqual(result.compatibility.year_compatibility, "in_range")
        self.assertEqual(result.status, "pass")

    def test_future_question_is_allowed_with_warning(self):
        result = guard_question_bank_syllabus_compatibility(
            make_bank("2026"), make_syllabus()
        )
        self.assertTrue(result.allowed)
        self.assertEqual(result.compatibility.year_compatibility, "future_out_of_range")

    def test_paper_four_component_exposes_extended_ao_scope(self):
        result = guard_question_bank_syllabus_compatibility(make_bank(), make_syllabus())
        self.assertEqual(result.compatibility.candidate_route, "extended")
        self.assertEqual(result.compatibility.allowed_assessment_objectives, ["AO1", "AO2"])

    def test_paper_six_component_exposes_ao3(self):
        bank = make_bank(component="6")
        bank.paper.paper_type = "Alternative to Practical"
        result = guard_question_bank_syllabus_compatibility(bank, make_syllabus())
        self.assertEqual(result.compatibility.candidate_route, "all")
        self.assertEqual(result.compatibility.allowed_assessment_objectives, ["AO3"])
        self.assertTrue(result.allowed)

    def test_core_and_supplement_component_rules(self):
        syllabus = make_syllabus()
        expected = {
            ("1", "core"): True,
            ("1", "supplement"): False,
            ("2", "core"): True,
            ("2", "supplement"): True,
            ("3", "supplement"): False,
            ("4", "supplement"): True,
        }
        for (paper, level), allowed in expected.items():
            component = component_for_paper(syllabus, paper)
            assert component is not None
            self.assertEqual(
                is_curriculum_level_allowed_for_component(component, level), allowed
            )

    def test_identity_mismatch_blocks_link_guard(self):
        result = guard_can_link_documents(make_bank(), make_mark_scheme(component="6"))
        self.assertFalse(result.allowed)
        self.assertIn("DOCUMENT_IDENTITY_MISMATCH", {i.code for i in result.issues})

    def test_linked_source_identity_mismatch_blocks_mapping_guard(self):
        linked = make_linked().model_copy(
            update={"mark_scheme_source_filename": "0620_s24_ms_61.pdf"}, deep=True
        )
        result = guard_can_map_to_syllabus(linked, make_syllabus())
        self.assertIn("LINKED_SOURCE_IDENTITY_MISMATCH", {i.code for i in result.issues})
        self.assertFalse(result.allowed)

    def test_guardrails_do_not_mutate_sources(self):
        bank, scheme, linked, syllabus = (
            make_bank(), make_mark_scheme(), make_linked(), make_syllabus()
        )
        before = [item.model_dump_json() for item in (bank, scheme, linked, syllabus)]
        guard_can_link_documents(bank, scheme)
        guard_can_map_to_syllabus(linked, syllabus)
        after = [item.model_dump_json() for item in (bank, scheme, linked, syllabus)]
        self.assertEqual(after, before)

    def test_guardrail_result_serialization_round_trip(self):
        result = guard_question_bank_syllabus_compatibility(
            make_bank("2020"), make_syllabus()
        )
        restored = GuardrailResult.model_validate(json.loads(result.model_dump_json()))
        self.assertEqual(restored, result)

    def test_source_of_truth_precedence(self):
        self.assertEqual(
            authoritative_source_for("syllabus_content"),
            SourceOfTruth.SYLLABUS_CONTENT,
        )
        component = component_for_paper(make_syllabus(), "6")
        assert component is not None
        self.assertEqual(allowed_assessment_objectives_for_component(component), ["AO3"])


if __name__ == "__main__":
    unittest.main()
