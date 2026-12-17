import unittest

from langchain_core.documents import Document

from hybrid_search import SimpleBM25, reciprocal_rank_fusion
from reranker import _parse_ranking


class RetrievalTests(unittest.TestCase):
    def test_bm25_returns_only_matching_documents(self):
        aws = Document(page_content="Projet AWS déployé avec Python")
        nlp = Document(page_content="Reconnaissance de texte par LSTM")
        self.assertEqual(SimpleBM25([aws, nlp]).get_relevant_documents("AWS", 2), [aws])

    def test_bm25_searches_file_names_too(self):
        cloud = Document(page_content="Contenu du rapport", metadata={"source": "Example AWS Report.pdf"})
        nlp = Document(page_content="Reconnaissance de texte par LSTM")
        self.assertEqual(SimpleBM25([cloud, nlp]).get_relevant_documents("AWS", 2), [cloud])

    def test_rrf_rewards_document_present_in_both_rankings(self):
        first = Document(page_content="AWS")
        second = Document(page_content="NLP")
        result = reciprocal_rank_fusion([[second, first], [first]], k=1)
        self.assertEqual(result, [first])

    def test_reranker_json_parser_keeps_valid_unique_ids(self):
        response = '{"ranking": [{"id": 2}, {"id": 1}, {"id": 2}, {"id": 10}]}'
        self.assertEqual(_parse_ranking(response, 3), [2, 1])


if __name__ == "__main__":
    unittest.main()
