import unittest

from services.openai_service import (
    ExtractedQuestion,
    MultipleChoiceOptions,
    QuestionBank,
    QuestionBankPaper,
    QuestionPart,
    QuestionVisual,
    validate_question_bank,
)


def make_question(number: int, **updates) -> ExtractedQuestion:
    data = {
        "question_number": str(number),
        "source_page": number,
        "topic": "Chemistry",
        "subtopic": None,
        "marks": 1,
        "question_type": "multiple_choice",
        "question_text": "Which statement is correct?",
        "options": MultipleChoiceOptions(A="A", B="B", C="C", D="D"),
        "has_diagram": False,
        "has_table": False,
        "has_graph": False,
        "has_calculation": False,
        "extraction_status": "complete",
    }
    data.update(updates)
    return ExtractedQuestion(**data)


def make_bank(
    questions: list[ExtractedQuestion],
    *,
    total_questions: int | None = None,
    total_marks: int | None = None,
    paper_number: str = "2",
) -> QuestionBank:
    return QuestionBank(
        paper=QuestionBankPaper(
            original_filename="0620_w20_qp_21.pdf",
            subject="Chemistry",
            level="IGCSE",
            syllabus_code="0620",
            year="2020",
            session="Oct/Nov",
            paper="21",
            paper_number=paper_number,
            variant="1",
            total_marks=total_marks,
            total_questions=(
                len(questions) if total_questions is None else total_questions
            ),
        ),
        questions=questions,
    )


class ValidationTests(unittest.TestCase):
    def test_valid_40_question_mcq_paper_passes(self) -> None:
        bank = make_bank(
            [make_question(number) for number in range(1, 41)],
            total_marks=40,
        )
        self.assertEqual(validate_question_bank(bank).status, "pass")

    def test_mcq_missing_option_d_fails(self) -> None:
        question = make_question(1, options=None)
        summary = validate_question_bank(make_bank([question], total_marks=1))
        self.assertEqual(summary.status, "fail")
        self.assertIn("MCQ_OPTIONS_INCOMPLETE", {i.code for i in summary.issues})

    def test_paper_mark_total_mismatch_fails(self) -> None:
        questions = [make_question(number) for number in range(1, 41)]
        questions[-1].marks = 0
        bank = make_bank(questions, total_questions=40, total_marks=40)
        summary = validate_question_bank(bank)
        self.assertIn("PAPER_MARK_TOTAL_MISMATCH", {i.code for i in summary.issues})

    def test_structured_leaf_total_matches(self) -> None:
        parts = [
            QuestionPart(
                label="a",
                text="Part a",
                marks=6,
                extraction_status="complete",
            ),
            QuestionPart(
                label="b",
                text="Part b",
                marks=None,
                subparts=[
                    QuestionPart(
                        label="i",
                        text="Part i",
                        marks=3,
                        extraction_status="complete",
                    ),
                    QuestionPart(
                        label="ii",
                        text="Part ii",
                        marks=4,
                        extraction_status="complete",
                    ),
                ],
                extraction_status="complete",
            ),
        ]
        question = make_question(
            1,
            marks=13,
            question_type="structured_theory",
            options=None,
            parts=parts,
        )
        self.assertEqual(
            validate_question_bank(make_bank([question], paper_number="4")).status,
            "pass",
        )

    def test_structured_leaf_total_mismatch_fails(self) -> None:
        question = make_question(
            1,
            marks=13,
            question_type="structured_theory",
            options=None,
            parts=[
                QuestionPart(
                    label="a",
                    text="Part a",
                    marks=12,
                    extraction_status="complete",
                )
            ],
        )
        summary = validate_question_bank(make_bank([question], paper_number="4"))
        self.assertIn("QUESTION_MARK_TOTAL_MISMATCH", {i.code for i in summary.issues})

    def test_parent_null_marks_with_children_is_valid(self) -> None:
        parent = QuestionPart(
            label="a",
            text="Shared text",
            marks=None,
            subparts=[
                QuestionPart(
                    label="i", text="One", marks=1, extraction_status="complete"
                ),
                QuestionPart(
                    label="ii", text="Two", marks=2, extraction_status="complete"
                ),
            ],
            extraction_status="complete",
        )
        question = make_question(
            1,
            marks=3,
            question_type="structured_theory",
            options=None,
            parts=[parent],
        )
        self.assertEqual(
            validate_question_bank(make_bank([question], paper_number="4")).status,
            "pass",
        )

    def test_standalone_practical_planning_question_is_valid(self) -> None:
        question = make_question(
            1,
            marks=6,
            question_type="practical_planning",
            options=None,
            parts=[],
        )
        self.assertEqual(
            validate_question_bank(
                make_bank([question], total_marks=6, paper_number="6")
            ).status,
            "pass",
        )

    def test_graph_visual_synchronizes_flag(self) -> None:
        question = make_question(
            1,
            visuals=[
                QuestionVisual(
                    visual_type="graph",
                    source_page=1,
                    description="Graph of concentration against time",
                    required_to_answer=True,
                )
            ],
            has_graph=False,
        )
        self.assertTrue(question.has_graph)
        self.assertEqual(validate_question_bank(make_bank([question])).status, "pass")


if __name__ == "__main__":
    unittest.main()
