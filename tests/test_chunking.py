import unittest

from langchain_core.documents import Document

from chunking import extract_pdf_section, split_documents_structured, split_markdown_by_headers


class ChunkingTests(unittest.TestCase):
    def test_extract_pdf_section_keeps_detected_heading(self):
        text = "Chapitre 3 Méthodologie\nLe texte du rapport commence ici."
        self.assertEqual(extract_pdf_section(text), "Chapitre 3 Méthodologie")

    def test_markdown_is_split_by_headers(self):
        document = Document(
            page_content="# Introduction\nTexte A\n## Méthode\nTexte B",
            metadata={"source": "README.md"},
        )
        sections = split_markdown_by_headers(document)
        self.assertEqual([section.metadata["section"] for section in sections], ["Introduction", "Méthode"])

    def test_structured_chunk_contains_parent_and_project_context(self):
        document = Document(
            page_content="Une phrase importante. " * 100,
            metadata={
                "source": "Example Project.pdf",
                "page": 0,
                "project": "Example Data Pipeline",
                "section": "Architecture",
            },
        )
        chunks = split_documents_structured([document])
        self.assertTrue(chunks)
        first = chunks[0]
        self.assertIn("Projet : Example Data Pipeline", first.page_content)
        self.assertIn("parent_id", first.metadata)
        self.assertIn("Une phrase importante", first.metadata["parent_content"])
        self.assertEqual(first.metadata["chunk_index"], 0)


if __name__ == "__main__":
    unittest.main()
