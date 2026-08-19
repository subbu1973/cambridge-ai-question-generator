import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from services.openai_service import (
    ExtractedQuestion,
    MultipleChoiceOptions,
    QuestionBank,
    QuestionBankPaper,
    QuestionPart,
    SyllabusLearningOutcome,
    SyllabusSubtopic,
    SyllabusTopic,
)
from services.syllabus_mapping import (
    QuestionSyllabusMapping,
    SemanticOutcomeSelection,
    SemanticQuestionMapping,
    TopicClassificationBatch,
    TopicClassificationSlot,
    _candidate_outcomes,
    _map_one_question,
    build_question_syllabus_mapping,
    build_inherited_question_contexts,
    map_linked_question_bank_to_syllabus,
    question_syllabus_mapping_json,
    save_question_syllabus_mapping,
    validate_question_syllabus_mapping,
)
from test_guardrails import make_linked, make_syllabus


CORE_ID = "0620_2023_2025_1.1_core_1"
SUPPLEMENT_ID = "0620_2023_2025_1.1_supplement_2"
SILICA_ID = "0620_2023_2025_2.6_supplement_4"
EMPIRICAL_ID = "0620_2023_2025_3.3_supplement_7"
REDOX_ID = "0620_2023_2025_6.4_core_3"
PERIODIC_ID = "0620_2023_2025_8.1_core_5"
ETHANOL_ID = "0620_2023_2025_11.6_supplement_4"
SEPARATION_ID = "0620_2023_2025_12.4_core_1"


def mapping_syllabus(code="0620"):
    syllabus = make_syllabus(code)
    syllabus.topics = [
        SyllabusTopic(
            topic_number="1",
            title="States of matter",
            subtopics=[
                SyllabusSubtopic(
                    subtopic_number="1.1",
                    title="Solids, liquids and gases",
                    learning_outcomes=[
                        SyllabusLearningOutcome(
                            outcome_id=CORE_ID,
                            topic_number="1",
                            subtopic_number="1.1",
                            outcome_number="1",
                            curriculum_level="core",
                            text="Describe solids, liquids and gases.",
                            source_page=20,
                        ),
                        SyllabusLearningOutcome(
                            outcome_id=SUPPLEMENT_ID,
                            topic_number="1",
                            subtopic_number="1.1",
                            outcome_number="2",
                            curriculum_level="supplement",
                            text="Explain changes of state using kinetic theory.",
                            source_page=20,
                        ),
                    ],
                    source_pages=[20],
                )
            ],
            source_pages=[20],
        )
    ]
    return syllabus


def live_regression_syllabus():
    syllabus = mapping_syllabus()
    definitions = [
        ("2", "Atoms, elements and compounds", "2.6", "Giant covalent structures", SILICA_ID, "supplement", "Describe structural similarity between diamond and silicon dioxide."),
        ("3", "Stoichiometry", "3.3", "Formulae", EMPIRICAL_ID, "supplement", "Calculate empirical and molecular formulae from appropriate data."),
        ("6", "Chemical reactions", "6.4", "Redox", REDOX_ID, "core", "Define reduction as loss of oxygen and oxidation as gain of oxygen."),
        ("8", "The Periodic Table", "8.1", "Periodic Table", PERIODIC_ID, "core", "Predict properties from an element's position in the Periodic Table."),
        ("11", "Organic chemistry", "11.6", "Alcohols", ETHANOL_ID, "supplement", "Describe advantages and disadvantages of ethanol manufacture by fermentation and hydration of ethene."),
        ("12", "Experimental techniques", "12.4", "Separation and purification", SEPARATION_ID, "core", "Describe separation and purification methods including fractional distillation."),
    ]
    syllabus.topics = []
    for topic_number, topic_title, subtopic_number, subtopic_title, outcome_id, level, text in definitions:
        syllabus.topics.append(SyllabusTopic(
            topic_number=topic_number,
            title=topic_title,
            subtopics=[SyllabusSubtopic(
                subtopic_number=subtopic_number,
                title=subtopic_title,
                learning_outcomes=[SyllabusLearningOutcome(
                    outcome_id=outcome_id,
                    topic_number=topic_number,
                    subtopic_number=subtopic_number,
                    outcome_number=outcome_id.rsplit("_", 1)[-1],
                    curriculum_level=level,
                    text=text,
                    source_page=20,
                )],
                source_pages=[20],
            )],
            source_pages=[20],
        ))
    return syllabus


def nested_context_bank(top_text, parent_text, leaf_text):
    return QuestionBank(
        paper=QuestionBankPaper(
            original_filename="0620_s20_qp_41.pdf", subject="Chemistry",
            level="IGCSE", syllabus_code="0620", year="2020",
            session="May/June", paper="41", paper_number="4", variant="1",
            paper_type="structured_theory", total_marks=1,
            duration_minutes=75, total_questions=1,
        ),
        questions=[ExtractedQuestion(
            question_number="7", source_page=1, topic="Organic chemistry",
            subtopic="Alcohols", marks=None, question_type="structured",
            question_text=top_text, options=None, has_diagram=False,
            has_table=False, has_graph=False, has_calculation=False,
            extraction_status="complete", parts=[QuestionPart(
                label="a", text=parent_text, marks=None, source_page=1,
                extraction_status="complete", subparts=[QuestionPart(
                    label="i", text=leaf_text, marks=1, source_page=1,
                    extraction_status="complete",
                )],
            )],
        )],
    )


class FakeMappingClient:
    def __init__(self, semantic_results, topic_entries=None):
        self.semantic_results = iter(semantic_results)
        self.topic_entries = topic_entries
        self.prompts = []
        self.responses = self

    def parse(self, *, input, text_format, **_kwargs):
        self.prompts.append(input[0]["content"])
        if text_format is TopicClassificationBatch:
            parsed = TopicClassificationBatch(entries=(
                self.topic_entries
                if self.topic_entries is not None
                else [TopicClassificationSlot(
                    candidate_topic_numbers=["8"], confidence=0.8,
                )]
            ))
        else:
            parsed = next(self.semantic_results)
        return SimpleNamespace(output_parsed=parsed)


def semantic(ids, confidence=0.9, compatibility="compatible", primary=None, review=False):
    return SemanticQuestionMapping(
        selections=[
            SemanticOutcomeSelection(
                outcome_id=outcome_id,
                confidence=confidence,
                evidence="Question and marking evidence assess this outcome.",
            )
            for outcome_id in ids
        ],
        primary_outcome_id=primary if primary is not None else (ids[0] if ids else None),
        compatibility=compatibility,
        mapper_notes=None,
        needs_review=review,
    )


class SyllabusMappingTests(unittest.TestCase):
    def test_successful_topic_classifier_topics_feed_normal_candidate_pass(self):
        client = FakeMappingClient([semantic([PERIODIC_ID], confidence=0.95)])
        with (
            patch("services.syllabus_mapping.create_openai_client", return_value=client),
            patch(
                "services.syllabus_mapping._deterministic_topic_fallback",
                side_effect=AssertionError(
                    "fallback must not replace successful classification"
                ),
            ),
        ):
            attempt = map_linked_question_bank_to_syllabus(
                make_linked("2024"), live_regression_syllabus()
            )

        self.assertEqual(attempt.mapping.links[0].primary_outcome_id, PERIODIC_ID)
        normal_prompt = next(
            prompt for prompt in client.prompts if "normal candidate pass" in prompt
        )
        self.assertIn(PERIODIC_ID, normal_prompt)
        self.assertNotIn(SILICA_ID, normal_prompt)

    def test_wrong_topic_classifier_slot_count_falls_back_safely(self):
        client = FakeMappingClient(
            [semantic([PERIODIC_ID], confidence=0.95)], topic_entries=[]
        )
        with (
            patch("services.syllabus_mapping.create_openai_client", return_value=client),
            patch(
                "services.syllabus_mapping._deterministic_topic_fallback",
                return_value=["8"],
            ) as fallback,
            self.assertLogs("services.syllabus_mapping", level="ERROR") as logs,
        ):
            attempt = map_linked_question_bank_to_syllabus(
                make_linked("2024"), live_regression_syllabus()
            )

        fallback.assert_called_once()
        self.assertEqual(attempt.mapping.links[0].primary_outcome_id, PERIODIC_ID)
        self.assertIn("using deterministic topic fallback", " ".join(logs.output))

    def test_exact_calculation_outcome_is_prioritised_over_broad_relation(self):
        client = FakeMappingClient([semantic([CORE_ID])])
        _map_one_question(
            client,
            {"question_text": "Calculate a value."},
            [
                {
                    "outcome_id": "exact",
                    "outcome_text": "Calculate using supplied data.",
                },
                {
                    "outcome_id": "broad",
                    "outcome_text": "State whether a value is positive.",
                },
            ],
        )
        prompt = client.prompts[-1]
        self.assertIn(
            "EXACT ASSESSED SKILL > DIRECT KNOWLEDGE ASSESSMENT", prompt
        )
        self.assertIn("calculation using supplied bond energies", prompt)
        self.assertIn("outranks a broad outcome", prompt)

    def test_direct_ionic_bond_outcome_is_prioritised_over_indirect_support(self):
        client = FakeMappingClient([semantic([CORE_ID])])
        _map_one_question(
            client, {"question_text": "Interpret a representation."}, []
        )
        prompt = client.prompts[-1]
        self.assertIn("explicit ionic-bond formation", prompt)
        self.assertIn("outranks an indirect Periodic Table trend", prompt)

    def test_mcq_distractor_concepts_are_not_automatically_multi_mapped(self):
        linked = make_linked(component="2")
        linked.links[0].question_text = "Which statement is correct?"
        linked.links[0].question_options = MultipleChoiceOptions(
            A="Statement one",
            B="Statement two",
            C="Statement three",
            D="Statement four",
        )
        linked.links[0].correct_option = "B"
        client = FakeMappingClient([semantic([PERIODIC_ID], confidence=0.95)])
        with patch(
            "services.syllabus_mapping.create_openai_client", return_value=client
        ):
            map_linked_question_bank_to_syllabus(
                linked, live_regression_syllabus()
            )
        prompt = next(
            prompt for prompt in client.prompts if "normal candidate pass" in prompt
        )
        self.assertIn('"question_options": {', prompt)
        self.assertIn("keyed correct-option evidence together", prompt)
        self.assertIn("incorrect option mentions it", prompt)

    def test_legitimate_multi_concept_mcq_remains_allowed(self):
        client = FakeMappingClient([semantic([CORE_ID])])
        _map_one_question(
            client, {"question_options": {"A": "1", "B": "2"}}, []
        )
        prompt = client.prompts[-1]
        self.assertIn(
            "combination multiple-choice item may map to multiple outcomes", prompt
        )
        self.assertIn(
            "evaluating multiple directly assessed syllabus statements", prompt
        )

    def test_silicon_dioxide_candidate_recall_is_not_periodic_table_only(self):
        candidates = _candidate_outcomes(
            ["8", "2"], live_regression_syllabus(),
            make_syllabus().components[3],
        )
        self.assertIn(SILICA_ID, {candidate["outcome_id"] for candidate in candidates})

    def test_direct_redox_outcome_is_primary_and_mapped(self):
        mapping = build_question_syllabus_mapping(
            make_linked("2020"), live_regression_syllabus(),
            [semantic([REDOX_ID], confidence=0.98, primary=REDOX_ID)],
        )
        self.assertEqual(mapping.links[0].primary_outcome_id, REDOX_ID)
        self.assertEqual(mapping.links[0].mapping_status, "mapped")

    def test_high_confidence_without_review_reason_is_mapped(self):
        mapping = build_question_syllabus_mapping(
            make_linked(), mapping_syllabus(),
            [semantic([CORE_ID], confidence=0.98, review=True)],
        )
        self.assertEqual(mapping.links[0].mapping_status, "mapped")
        self.assertFalse(mapping.links[0].review_reasons)

    def test_fractional_distillation_parent_context_is_inherited(self):
        contexts = build_inherited_question_contexts(nested_context_bank(
            "Liquid air is separated into oxygen and nitrogen.",
            "The process used is fractional distillation.",
            "State the property that allows these gases to be separated.",
        ))
        self.assertIn("fractional distillation", contexts["7(a)(i)"])
        candidates = _candidate_outcomes(
            ["12"], live_regression_syllabus(), make_syllabus().components[3]
        )
        self.assertIn(SEPARATION_ID, {item["outcome_id"] for item in candidates})

    def test_empirical_formula_context_maps_compatible(self):
        contexts = build_inherited_question_contexts(nested_context_bank(
            "A compound contains carbon and hydrogen.",
            "It contains 85.7% carbon and 14.3% hydrogen.",
            "Calculate the empirical formula of this compound.",
        ))
        mapping = build_question_syllabus_mapping(
            make_linked("2020"), live_regression_syllabus(),
            [semantic([EMPIRICAL_ID], confidence=0.96)],
            question_contexts={"1": contexts["7(a)(i)"]},
        )
        self.assertIn("85.7% carbon", mapping.links[0].question_context)
        self.assertEqual(mapping.links[0].mapping_status, "mapped")
        self.assertEqual(mapping.links[0].current_syllabus_compatibility, "compatible")

    def test_ethanol_manufacture_context_maps_compatible(self):
        contexts = build_inherited_question_contexts(nested_context_bank(
            "Ethanol can be manufactured by two different methods.",
            "Method 1 is fermentation of glucose; Method 2 reacts ethene with steam.",
            "Give one advantage of using fermentation compared with Method 2.",
        ))
        mapping = build_question_syllabus_mapping(
            make_linked("2020"), live_regression_syllabus(),
            [semantic([ETHANOL_ID], confidence=0.95)],
            question_contexts={"1": contexts["7(a)(i)"]},
        )
        self.assertIn("ethene with steam", mapping.links[0].question_context)
        self.assertEqual(mapping.links[0].primary_outcome_id, ETHANOL_ID)
        self.assertEqual(mapping.links[0].mapping_status, "mapped")

    def test_low_confidence_secondary_is_not_accepted_or_counted(self):
        result = SemanticQuestionMapping(
            selections=[
                SemanticOutcomeSelection(outcome_id=CORE_ID, confidence=0.92),
                SemanticOutcomeSelection(outcome_id=SUPPLEMENT_ID, confidence=0.54),
            ],
            primary_outcome_id=CORE_ID, compatibility="compatible",
            needs_review=False,
        )
        mapping = build_question_syllabus_mapping(
            make_linked(), mapping_syllabus(), [result]
        )
        self.assertEqual([item.outcome_id for item in mapping.links[0].mapped_outcomes], [CORE_ID])
        self.assertEqual(mapping.links[0].mapping_status, "mapped")
        self.assertEqual(mapping.summary.multi_mapped_refs, 0)
        self.assertEqual(mapping.summary.syllabus_outcomes_used, 1)

    def test_broad_fallback_can_recover_exact_outcome(self):
        client = FakeMappingClient([
            semantic([], compatibility="uncertain"),
            semantic([SILICA_ID], confidence=0.94),
        ])
        with patch("services.syllabus_mapping.create_openai_client", return_value=client):
            attempt = map_linked_question_bank_to_syllabus(
                make_linked("2020"), live_regression_syllabus()
            )
        self.assertEqual(attempt.mapping.links[0].primary_outcome_id, SILICA_ID)
        self.assertEqual(attempt.mapping.links[0].mapping_status, "mapped")
        self.assertTrue(attempt.mapping.links[0].fallback_used)
        self.assertIn("broad fallback", client.prompts[-1])

    def test_not_compatible_requires_failed_broad_fallback(self):
        client = FakeMappingClient([
            semantic([], compatibility="uncertain"),
            semantic([], compatibility="not_compatible"),
        ])
        with patch("services.syllabus_mapping.create_openai_client", return_value=client):
            attempt = map_linked_question_bank_to_syllabus(
                make_linked("2020"), live_regression_syllabus()
            )
        self.assertEqual(attempt.mapping.links[0].mapping_status, "not_compatible")
        self.assertFalse(attempt.mapping.links[0].mapped_outcomes)
        self.assertTrue(attempt.mapping.links[0].fallback_used)

    def test_validation_rejects_accepted_outcome_below_threshold(self):
        linked, syllabus = make_linked(), mapping_syllabus()
        mapping = build_question_syllabus_mapping(
            linked, syllabus, [semantic([CORE_ID], confidence=0.92)]
        )
        mapping.links[0].mapped_outcomes[0].confidence = 0.54
        validation = validate_question_syllabus_mapping(mapping, linked, syllabus)
        codes = {issue.code for issue in validation.issues}
        self.assertIn("MAPPED_OUTCOME_BELOW_ACCEPTANCE_THRESHOLD", codes)
        self.assertIn("PRIMARY_OUTCOME_BELOW_ACCEPTANCE_THRESHOLD", codes)

    def test_high_confidence_review_requires_explicit_reason(self):
        linked, syllabus = make_linked(), mapping_syllabus()
        mapping = build_question_syllabus_mapping(
            linked, syllabus, [semantic([CORE_ID], confidence=0.92)]
        )
        mapping.links[0].mapping_status = "needs_review"
        validation = validate_question_syllabus_mapping(mapping, linked, syllabus)
        self.assertIn(
            "HIGH_CONFIDENCE_REVIEW_REASON_MISSING",
            {issue.code for issue in validation.issues},
        )

    def test_guardrail_failure_does_not_create_openai_client(self):
        linked = make_linked()
        syllabus = mapping_syllabus("9701")
        with patch("services.syllabus_mapping.create_openai_client") as client:
            result = map_linked_question_bank_to_syllabus(linked, syllabus)
        self.assertEqual(result.status, "guardrail_failed")
        self.assertIsNone(result.mapping)
        client.assert_not_called()

    def test_historical_paper_is_not_historically_aligned(self):
        mapping = build_question_syllabus_mapping(
            make_linked("2020"), mapping_syllabus(), [semantic([CORE_ID])]
        )
        self.assertEqual(mapping.year_compatibility, "historical_out_of_range")
        self.assertFalse(mapping.historical_alignment)
        self.assertTrue(mapping.links[0].current_syllabus_compatibility == "compatible")

    def test_in_range_paper_is_historically_aligned(self):
        mapping = build_question_syllabus_mapping(
            make_linked("2024"), mapping_syllabus(), [semantic([CORE_ID])]
        )
        self.assertEqual(mapping.year_compatibility, "in_range")
        self.assertTrue(mapping.historical_alignment)

    def test_paper_four_supplement_mapping_is_accepted(self):
        mapping = build_question_syllabus_mapping(
            make_linked(component="4"), mapping_syllabus(),
            [semantic([SUPPLEMENT_ID])],
        )
        self.assertEqual(mapping.validation.status, "pass")
        self.assertEqual(mapping.links[0].mapping_status, "mapped")

    def test_paper_one_supplement_mapping_fails_validation(self):
        mapping = build_question_syllabus_mapping(
            make_linked(component="1"), mapping_syllabus(),
            [semantic([SUPPLEMENT_ID])],
        )
        self.assertIn(
            "OUTCOME_NOT_ALLOWED_FOR_COMPONENT",
            {issue.code for issue in mapping.validation.issues},
        )
        self.assertEqual(mapping.validation.status, "fail")

    def test_unknown_mapper_outcome_id_is_reported(self):
        mapping = build_question_syllabus_mapping(
            make_linked(), mapping_syllabus(), [semantic(["unknown_id"])]
        )
        self.assertIn(
            "UNKNOWN_SYLLABUS_OUTCOME_ID",
            {issue.code for issue in mapping.validation.issues},
        )

    def test_multiple_valid_outcomes_are_preserved(self):
        mapping = build_question_syllabus_mapping(
            make_linked(), mapping_syllabus(),
            [semantic([CORE_ID, SUPPLEMENT_ID], primary=CORE_ID)],
        )
        self.assertEqual(mapping.links[0].mapping_status, "mapped_multiple")
        self.assertEqual(len(mapping.links[0].mapped_outcomes), 2)
        self.assertEqual(mapping.summary.multi_mapped_refs, 1)

    def test_primary_outcome_missing_from_selection_fails(self):
        mapping = build_question_syllabus_mapping(
            make_linked(), mapping_syllabus(),
            [semantic([CORE_ID], primary=SUPPLEMENT_ID)],
        )
        self.assertIn(
            "PRIMARY_OUTCOME_NOT_MAPPED",
            {issue.code for issue in mapping.validation.issues},
        )

    def test_mid_confidence_requires_review(self):
        mapping = build_question_syllabus_mapping(
            make_linked(), mapping_syllabus(), [semantic([CORE_ID], confidence=0.75)]
        )
        self.assertEqual(mapping.links[0].mapping_status, "needs_review")

    def test_low_confidence_is_uncertain(self):
        mapping = build_question_syllabus_mapping(
            make_linked(), mapping_syllabus(), [semantic([CORE_ID], confidence=0.5)]
        )
        self.assertEqual(mapping.links[0].mapping_status, "uncertain")
        self.assertEqual(mapping.links[0].current_syllabus_compatibility, "uncertain")

    def test_zero_outcomes_is_unmapped(self):
        mapping = build_question_syllabus_mapping(
            make_linked(), mapping_syllabus(), [semantic([], compatibility="uncertain")]
        )
        self.assertEqual(mapping.links[0].mapping_status, "unmapped")
        self.assertFalse(mapping.links[0].mapped_outcomes)

    def test_not_compatible_has_no_fake_outcome(self):
        mapping = build_question_syllabus_mapping(
            make_linked(), mapping_syllabus(),
            [semantic([], compatibility="not_compatible")],
        )
        self.assertEqual(mapping.links[0].mapping_status, "not_compatible")
        self.assertFalse(mapping.links[0].mapped_outcomes)

    def test_mapping_does_not_mutate_sources(self):
        linked, syllabus = make_linked(), mapping_syllabus()
        linked_before, syllabus_before = linked.model_dump_json(), syllabus.model_dump_json()
        build_question_syllabus_mapping(linked, syllabus, [semantic([CORE_ID])])
        self.assertEqual(linked.model_dump_json(), linked_before)
        self.assertEqual(syllabus.model_dump_json(), syllabus_before)

    def test_serialization_round_trip(self):
        mapping = build_question_syllabus_mapping(
            make_linked(), mapping_syllabus(), [semantic([CORE_ID])]
        )
        restored = QuestionSyllabusMapping.model_validate(
            json.loads(question_syllabus_mapping_json(mapping))
        )
        self.assertEqual(restored, mapping)

    def test_mapping_save_uses_separate_path(self):
        mapping = build_question_syllabus_mapping(
            make_linked("2020"), mapping_syllabus(), [semantic([CORE_ID])]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch(
                "services.syllabus_mapping.MAPPING_PROCESSED_DIR", Path(temp_dir)
            ):
                saved = save_question_syllabus_mapping(mapping)
            self.assertEqual(
                saved.name, "0620_s20_41_to_0620_2023_2025.json"
            )
            self.assertTrue(saved.is_file())


if __name__ == "__main__":
    unittest.main()
