import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from services.openai_service import (
    ExtractedQuestion,
    LinkedQuestionBank,
    MarkScheme,
    MarkSchemeEntry,
    MarkSchemePaper,
    MultipleChoiceOptions,
    QuestionBank,
    QuestionBankPaper,
    QuestionPart,
    link_question_bank_and_mark_scheme,
    linked_question_bank_json,
    save_linked_question_bank,
)


def make_question(number: str, marks: int = 1, parts=None, status="complete"):
    return ExtractedQuestion(
        question_number=number,
        source_page=1,
        topic="Chemistry",
        subtopic=None,
        marks=marks,
        question_type="multiple_choice" if parts is None else "structured",
        question_text=f"Question {number}",
        options=MultipleChoiceOptions(A="A", B="B", C="C", D="D"),
        has_diagram=False,
        has_table=False,
        has_graph=False,
        has_calculation=False,
        extraction_status=status,
        question_id=f"0620_s20_q{int(number):02d}" if number.isdigit() else None,
        parts=parts or [],
    )


def make_bank(questions, component="21"):
    return QuestionBank(
        paper=QuestionBankPaper(
            original_filename=f"0620_s20_qp_{component}.pdf",
            subject="Chemistry",
            level="IGCSE Grade 9/10",
            syllabus_code="0620",
            year="2020",
            session="May/June",
            paper=component,
            paper_number=component[0],
            variant=component[1],
            paper_type="multiple_choice" if component[0] == "2" else "structured_theory",
            total_marks=sum(question.marks or 0 for question in questions),
            duration_minutes=45,
            total_questions=len(questions),
        ),
        questions=questions,
    )


def make_entry(ref, marks=1, status="complete", **updates):
    data = dict(
        question_ref=ref,
        marks=marks,
        correct_option="A",
        answer_text="A",
        mark_points=[],
        selection_rule=None,
        allow_ecf=False,
        has_visual_answer=False,
        source_page=2,
        extraction_status=status,
    )
    data.update(updates)
    return MarkSchemeEntry(**data)


def make_mark_scheme(entries, component="21"):
    return MarkScheme(
        paper=MarkSchemePaper(
            original_filename=f"0620_s20_ms_{component}.pdf",
            syllabus_code="0620",
            year="2020",
            session_code="s",
            session="May/June",
            paper=component,
            paper_number=component[0],
            variant=component[1],
            document_type="mark_scheme",
            identity_key=f"0620|2020|s|{component[0]}|{component[1]}",
            paper_type="multiple_choice" if component[0] == "2" else "structured_theory",
            total_marks=sum(entry.marks or 0 for entry in entries),
        ),
        entries=entries,
        general_marking_principles=[],
        science_marking_principles=[],
    )


def make_structured_bank():
    leaves = [
        QuestionPart(
            label=label,
            text=f"Part {label}",
            marks=1,
            source_page=3,
            extraction_status="complete",
        )
        for label in ("i", "ii", "iii")
    ]
    parent = QuestionPart(
        label="c",
        text="Grouping parent",
        marks=None,
        source_page=3,
        subparts=leaves,
        extraction_status="complete",
    )
    return make_bank([make_question("6", marks=3, parts=[parent])], "41")


class LinkingTests(unittest.TestCase):
    def test_matching_paper_two_links_forty_refs(self):
        bank = make_bank([make_question(str(i)) for i in range(1, 41)])
        scheme = make_mark_scheme([make_entry(str(i)) for i in range(1, 41)])
        linked = link_question_bank_and_mark_scheme(bank, scheme).linked_question_bank
        assert linked is not None
        self.assertEqual(linked.summary.linked_refs, 40)
        self.assertEqual(linked.summary.status, "pass")
        self.assertEqual(linked.links[0].question_options.A, "A")
        self.assertEqual(linked.links[0].correct_option, "A")

    def test_matching_structured_leaf_refs_all_link(self):
        bank = make_structured_bank()
        refs = ["6(c)(i)", "6(c)(ii)", "6(c)(iii)"]
        scheme = make_mark_scheme([make_entry(ref) for ref in refs], "41")
        linked = link_question_bank_and_mark_scheme(bank, scheme).linked_question_bank
        assert linked is not None
        self.assertEqual([link.question_ref for link in linked.links], refs)
        self.assertTrue(all(link.question_path for link in linked.links))

    def test_mark_mismatch_fails_summary(self):
        bank = make_bank([make_question("1", marks=2)])
        scheme = make_mark_scheme([make_entry("1", marks=1)])
        linked = link_question_bank_and_mark_scheme(bank, scheme).linked_question_bank
        assert linked is not None
        self.assertEqual(linked.links[0].link_status, "mark_mismatch")
        self.assertFalse(linked.links[0].marks_match)
        self.assertEqual(linked.summary.status, "fail")

    def test_missing_mark_scheme_ref_creates_question_only(self):
        bank = make_bank([make_question("1"), make_question("2")])
        scheme = make_mark_scheme([make_entry("1")])
        linked = link_question_bank_and_mark_scheme(bank, scheme).linked_question_bank
        assert linked is not None
        self.assertEqual(linked.links[1].link_status, "question_only")
        self.assertEqual(linked.summary.question_only_refs, 1)
        self.assertEqual(linked.summary.status, "fail")

    def test_extra_mark_scheme_ref_is_preserved(self):
        bank = make_bank([make_question("1")])
        scheme = make_mark_scheme([make_entry("1"), make_entry("2")])
        linked = link_question_bank_and_mark_scheme(bank, scheme).linked_question_bank
        assert linked is not None
        self.assertEqual(linked.links[-1].link_status, "mark_scheme_only")
        self.assertEqual(linked.summary.mark_scheme_only_refs, 1)

    def test_identity_mismatch_returns_no_linked_bank(self):
        result = link_question_bank_and_mark_scheme(
            make_bank([make_question("1")], "21"),
            make_mark_scheme([make_entry("1")], "22"),
        )
        self.assertEqual(result.status, "identity_mismatch")
        self.assertIsNone(result.linked_question_bank)

    def test_duplicate_mark_scheme_refs_prevent_linking(self):
        result = link_question_bank_and_mark_scheme(
            make_bank([make_question("1")]),
            make_mark_scheme([make_entry("1"), make_entry("1")]),
        )
        self.assertEqual(result.status, "duplicate_references")
        self.assertIsNone(result.linked_question_bank)

    def test_needs_review_produces_warning_summary(self):
        bank = make_bank([make_question("1")])
        scheme = make_mark_scheme([make_entry("1", status="needs_review")])
        linked = link_question_bank_and_mark_scheme(bank, scheme).linked_question_bank
        assert linked is not None
        self.assertEqual(linked.links[0].link_status, "needs_review")
        self.assertEqual(linked.summary.status, "pass_with_warnings")

    def test_standalone_paper_six_question_links(self):
        bank = make_bank([make_question("4", marks=6)], "61")
        scheme = make_mark_scheme([make_entry("4", marks=6)], "61")
        linked = link_question_bank_and_mark_scheme(bank, scheme).linked_question_bank
        assert linked is not None
        self.assertEqual(linked.links[0].question_ref, "4")
        self.assertEqual(linked.links[0].link_status, "linked")

    def test_linking_does_not_mutate_sources(self):
        bank = make_structured_bank()
        scheme = make_mark_scheme(
            [make_entry(ref) for ref in ("6(c)(i)", "6(c)(ii)", "6(c)(iii)")],
            "41",
        )
        bank_before = bank.model_dump_json()
        scheme_before = scheme.model_dump_json()
        link_question_bank_and_mark_scheme(bank, scheme)
        self.assertEqual(bank.model_dump_json(), bank_before)
        self.assertEqual(scheme.model_dump_json(), scheme_before)

    def test_linked_serialization_round_trip(self):
        result = link_question_bank_and_mark_scheme(
            make_bank([make_question("1")]), make_mark_scheme([make_entry("1")])
        )
        assert result.linked_question_bank is not None
        restored = LinkedQuestionBank.model_validate_json(
            linked_question_bank_json(result.linked_question_bank)
        )
        self.assertEqual(restored, result.linked_question_bank)

    def test_linked_save_uses_separate_directory(self):
        result = link_question_bank_and_mark_scheme(
            make_bank([make_question("1")]), make_mark_scheme([make_entry("1")])
        )
        assert result.linked_question_bank is not None
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch(
                "services.openai_service.LINKED_PROCESSED_DIR", Path(temp_dir)
            ):
                saved = save_linked_question_bank(result.linked_question_bank)
            self.assertEqual(saved.name, "0620_s20_21_linked.json")
            self.assertTrue(saved.is_file())
            self.assertIn("links", json.loads(saved.read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
