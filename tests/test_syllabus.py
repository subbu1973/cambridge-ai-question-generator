import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from services.openai_service import (
    CambridgeSyllabus,
    EXPECTED_0620_TOPIC_TITLES,
    SyllabusAssessmentObjective,
    SyllabusComponent,
    UnsupportedSyllabusError,
    _CambridgeSyllabusExtraction,
    _SyllabusLearningOutcomeContent,
    _SyllabusSubtopicContent,
    _SyllabusTopicContent,
    _build_cambridge_syllabus,
    cambridge_syllabus_json,
    extract_cambridge_syllabus,
    generate_syllabus_outcome_id,
    save_cambridge_syllabus,
    validate_cambridge_syllabus,
)


def make_extraction() -> _CambridgeSyllabusExtraction:
    topics = []
    for number, title in EXPECTED_0620_TOPIC_TITLES.items():
        outcomes = [
            _SyllabusLearningOutcomeContent(
                outcome_number="1",
                curriculum_level="core",
                text=f"Core outcome for topic {number}",
                source_page=int(number) + 20,
            )
        ]
        if number == "1":
            outcomes.append(
                _SyllabusLearningOutcomeContent(
                    outcome_number="2",
                    curriculum_level="supplement",
                    text="Supplement outcome",
                    source_page=21,
                )
            )
        topics.append(
            _SyllabusTopicContent(
                topic_number=number,
                title=title,
                subtopics=[
                    _SyllabusSubtopicContent(
                        subtopic_number=f"{number}.1",
                        title=f"Subtopic {number}.1",
                        learning_outcomes=outcomes,
                    )
                ],
            )
        )
    return _CambridgeSyllabusExtraction(
        detected_syllabus_code="0620",
        detected_document_type="syllabus",
        topics=topics,
        assessment_objectives=[
            SyllabusAssessmentObjective(
                code="AO1",
                title="Knowledge with understanding",
                description_points=["Demonstrate knowledge."],
            ),
            SyllabusAssessmentObjective(
                code="AO2",
                title="Handling information and problem-solving",
                description_points=["Handle information."],
            ),
            SyllabusAssessmentObjective(
                code="AO3",
                title="Experimental skills and investigations",
                description_points=["Use experimental skills."],
            ),
        ],
        components=[
            SyllabusComponent(
                paper_number="1",
                name="Multiple Choice (Core)",
                duration_minutes=45,
                total_marks=40,
                assessment_objectives=["AO1", "AO2"],
                candidate_route="core",
                notes=[],
            )
        ],
    )


def make_syllabus() -> CambridgeSyllabus:
    return _build_cambridge_syllabus(make_extraction(), "0620_2023_2025.pdf")


class SyllabusTests(unittest.TestCase):
    def test_valid_twelve_topic_syllabus_passes(self):
        syllabus = make_syllabus()
        self.assertEqual(len(syllabus.topics), 12)
        self.assertEqual(syllabus.validation.status, "pass")

    def test_duplicate_topic_number_fails(self):
        syllabus = make_syllabus()
        syllabus.topics.append(syllabus.topics[0].model_copy(deep=True))
        summary = validate_cambridge_syllabus(syllabus)
        self.assertIn("DUPLICATE_TOPIC_NUMBER", {i.code for i in summary.issues})
        self.assertEqual(summary.status, "fail")

    def test_duplicate_subtopic_number_fails(self):
        syllabus = make_syllabus()
        duplicate = syllabus.topics[0].subtopics[0].model_copy(deep=True)
        syllabus.topics[1].subtopics.append(duplicate)
        summary = validate_cambridge_syllabus(syllabus)
        self.assertIn("DUPLICATE_SUBTOPIC_NUMBER", {i.code for i in summary.issues})

    def test_duplicate_learning_outcome_id_fails(self):
        syllabus = make_syllabus()
        duplicate = syllabus.topics[0].subtopics[0].learning_outcomes[0].model_copy(
            deep=True
        )
        syllabus.topics[1].subtopics[0].learning_outcomes.append(duplicate)
        summary = validate_cambridge_syllabus(syllabus)
        self.assertIn("DUPLICATE_OUTCOME_ID", {i.code for i in summary.issues})

    def test_core_and_supplement_remain_separate(self):
        outcomes = make_syllabus().topics[0].subtopics[0].learning_outcomes
        self.assertEqual(
            [outcome.curriculum_level for outcome in outcomes],
            ["core", "supplement"],
        )

    def test_outcome_id_is_deterministic(self):
        self.assertEqual(
            generate_syllabus_outcome_id("9.4", "supplement", "4"),
            "0620_2023_2025_9.4_supplement_4",
        )

    def test_source_pages_are_sorted_and_deduplicated(self):
        extraction = make_extraction()
        extraction.topics[0].subtopics[0].learning_outcomes.extend(
            [
                _SyllabusLearningOutcomeContent(
                    outcome_number="3",
                    curriculum_level="core",
                    text="Another outcome",
                    source_page=19,
                ),
                _SyllabusLearningOutcomeContent(
                    outcome_number="4",
                    curriculum_level="core",
                    text="Repeated page",
                    source_page=21,
                ),
            ]
        )
        syllabus = _build_cambridge_syllabus(extraction, "0620.pdf")
        self.assertEqual(syllabus.topics[0].subtopics[0].source_pages, [19, 21])
        self.assertEqual(syllabus.topics[0].source_pages, [19, 21])

    def test_missing_topic_twelve_fails(self):
        syllabus = make_syllabus()
        syllabus.topics = [t for t in syllabus.topics if t.topic_number != "12"]
        summary = validate_cambridge_syllabus(syllabus)
        self.assertIn("EXPECTED_TOPIC_MISSING", {i.code for i in summary.issues})

    def test_unexpected_topic_thirteen_warns(self):
        syllabus = make_syllabus()
        unexpected = syllabus.topics[-1].model_copy(
            update={"topic_number": "13", "title": "Unexpected"}, deep=True
        )
        syllabus.topics.append(unexpected)
        summary = validate_cambridge_syllabus(syllabus)
        self.assertIn("UNEXPECTED_TOPIC_NUMBER", {i.code for i in summary.issues})

    def test_9701_filename_is_rejected_before_openai(self):
        with patch("services.openai_service.create_openai_client") as client:
            with self.assertRaisesRegex(
                UnsupportedSyllabusError, "UNSUPPORTED_SYLLABUS_FOR_CURRENT_POC"
            ):
                extract_cambridge_syllabus(
                    Path("missing.pdf"), "9701_2025_syllabus.pdf"
                )
            client.assert_not_called()

    def test_serialization_round_trip(self):
        syllabus = make_syllabus()
        restored = CambridgeSyllabus.model_validate(
            json.loads(cambridge_syllabus_json(syllabus))
        )
        self.assertEqual(restored, syllabus)

    def test_inconsistent_outcome_id_fails(self):
        syllabus = make_syllabus()
        syllabus.topics[0].subtopics[0].learning_outcomes[0].outcome_id = "wrong"
        summary = validate_cambridge_syllabus(syllabus)
        self.assertIn("OUTCOME_ID_INCONSISTENT", {i.code for i in summary.issues})

    def test_invalid_exam_year_range_fails(self):
        syllabus = make_syllabus().model_copy(
            update={"exam_year_from": 2026, "exam_year_to": 2025}, deep=True
        )
        summary = validate_cambridge_syllabus(syllabus)
        self.assertIn("INVALID_EXAM_YEAR_RANGE", {i.code for i in summary.issues})

    def test_authoritative_topic_title_is_required(self):
        syllabus = make_syllabus()
        syllabus.topics[0].title = "Invented internal title"
        summary = validate_cambridge_syllabus(syllabus)
        self.assertIn("UNEXPECTED_TOPIC_TITLE", {i.code for i in summary.issues})

    def test_syllabus_save_uses_separate_canonical_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch(
                "services.openai_service.SYLLABUS_PROCESSED_DIR", Path(temp_dir)
            ):
                saved = save_cambridge_syllabus(make_syllabus())
            self.assertEqual(saved.name, "0620_2023_2025.json")
            self.assertTrue(saved.is_file())


if __name__ == "__main__":
    unittest.main()
