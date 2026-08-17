import unittest

from services.openai_service import (
    is_cambridge_mark_scheme,
    is_cambridge_question_paper,
    match_cambridge_documents,
    parse_cambridge_filename,
)


class CambridgeMetadataTests(unittest.TestCase):
    def test_mark_scheme_parses(self) -> None:
        metadata = parse_cambridge_filename("0620_s20_ms_41.pdf")
        self.assertIsNotNone(metadata)
        assert metadata is not None
        self.assertEqual(metadata.document_type, "mark_scheme")
        self.assertEqual(metadata.session_code, "s")
        self.assertEqual(metadata.session, "May/June")
        self.assertEqual(metadata.identity_key, "0620|2020|s|4|1")

    def test_question_paper_parses(self) -> None:
        metadata = parse_cambridge_filename("0620_w20_qp_41.pdf")
        self.assertIsNotNone(metadata)
        assert metadata is not None
        self.assertEqual(metadata.document_type, "question_paper")
        self.assertEqual(metadata.session, "Oct/Nov")
        self.assertEqual(metadata.paper_number, "4")
        self.assertEqual(metadata.variant, "1")

    def test_february_march_session_parses(self) -> None:
        metadata = parse_cambridge_filename("0620_m20_qp_41.pdf")
        self.assertIsNotNone(metadata)
        assert metadata is not None
        self.assertEqual(metadata.session_code, "m")
        self.assertEqual(metadata.session, "Feb/Mar")

    def test_matching_summer_documents(self) -> None:
        result = match_cambridge_documents(
            parse_cambridge_filename("0620_s20_qp_41.pdf"),
            parse_cambridge_filename("0620_s20_ms_41.pdf"),
        )
        self.assertTrue(result.is_match)
        self.assertEqual(result.status, "match")

    def test_different_sessions_do_not_match(self) -> None:
        result = match_cambridge_documents(
            parse_cambridge_filename("0620_w20_qp_41.pdf"),
            parse_cambridge_filename("0620_s20_ms_41.pdf"),
        )
        self.assertFalse(result.is_match)
        self.assertEqual(result.status, "session_mismatch")
        self.assertIn("Oct/Nov 2020", result.message)
        self.assertIn("May/June 2020", result.message)

    def test_variant_two_does_not_match_variant_one(self) -> None:
        result = match_cambridge_documents(
            parse_cambridge_filename("0620_w20_qp_41.pdf"),
            parse_cambridge_filename("0620_w20_ms_42.pdf"),
        )
        self.assertFalse(result.is_match)
        self.assertEqual(result.status, "variant_mismatch")

    def test_variant_three_does_not_match_variant_one(self) -> None:
        result = match_cambridge_documents(
            parse_cambridge_filename("0620_w20_qp_41.pdf"),
            parse_cambridge_filename("0620_w20_ms_43.pdf"),
        )
        self.assertFalse(result.is_match)
        self.assertEqual(result.status, "variant_mismatch")

    def test_paper_six_documents_match(self) -> None:
        result = match_cambridge_documents(
            parse_cambridge_filename("0620_w20_qp_61.pdf"),
            parse_cambridge_filename("0620_w20_ms_61.pdf"),
        )
        self.assertTrue(result.is_match)

    def test_malformed_filename_is_safe(self) -> None:
        self.assertIsNone(parse_cambridge_filename("not-a-cambridge-file.pdf"))
        result = match_cambridge_documents(
            None, parse_cambridge_filename("0620_w20_ms_41.pdf")
        )
        self.assertEqual(result.status, "metadata_unavailable")

    def test_mark_scheme_cannot_be_question_paper(self) -> None:
        result = match_cambridge_documents(
            parse_cambridge_filename("0620_w20_ms_41.pdf"),
            parse_cambridge_filename("0620_w20_ms_41.pdf"),
        )
        self.assertEqual(result.status, "document_type_mismatch")

    def test_question_paper_cannot_be_mark_scheme(self) -> None:
        result = match_cambridge_documents(
            parse_cambridge_filename("0620_w20_qp_41.pdf"),
            parse_cambridge_filename("0620_w20_qp_41.pdf"),
        )
        self.assertEqual(result.status, "document_type_mismatch")

    def test_detection_helpers(self) -> None:
        self.assertTrue(is_cambridge_question_paper("0620_w20_qp_41.pdf"))
        self.assertTrue(is_cambridge_mark_scheme("0620_s20_ms_41.pdf"))
        self.assertFalse(is_cambridge_mark_scheme("0620_w20_qp_41.pdf"))

    def test_year_mismatch(self) -> None:
        result = match_cambridge_documents(
            parse_cambridge_filename("0620_w20_qp_41.pdf"),
            parse_cambridge_filename("0620_w21_ms_41.pdf"),
        )
        self.assertEqual(result.status, "year_mismatch")


if __name__ == "__main__":
    unittest.main()
