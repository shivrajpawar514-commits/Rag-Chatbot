"""
Unit and Integration Tests for GroundDoc-RAG Chatbot.
"""

import os
import sys
from pathlib import Path

# Ensure rag-chatbot root is at head of sys.path
RAG_ROOT = Path(__file__).resolve().parent.parent
if str(RAG_ROOT) in sys.path:
    sys.path.remove(str(RAG_ROOT))
sys.path.insert(0, str(RAG_ROOT))

# Remove current working directory if it causes collision with app.py
if "" in sys.path:
    sys.path.remove("")

import unittest
from app import config

class TestRagChatbot(unittest.TestCase):

    def setUp(self):
        self.test_config = {
            "llm_temperature": 0.2,
            "llm_max_tokens": 512,
            "chunk_size": 800,
            "chunk_overlap": 100,
            "retrieval_top_k": 3,
            "rerank_enabled": False,
            "query_router_enabled": True
        }

    def test_dynamic_config_save_and_load(self):
        """Test dynamic configuration updates."""
        config.save_dynamic_config(self.test_config)
        self.assertEqual(config.LLM_TEMPERATURE, 0.2)
        self.assertEqual(config.LLM_MAX_TOKENS, 512)
        self.assertEqual(config.CHUNK_SIZE, 800)
        self.assertEqual(config.RETRIEVAL_TOP_K, 3)

    def test_system_prompt_integrity(self):
        """Verify prompt template contains required {context} placeholder."""
        self.assertIn("{context}", config.DEFAULT_SYSTEM_PROMPT)

    def test_config_paths(self):
        """Verify document and vectorstore paths are configured."""
        self.assertTrue(hasattr(config, "DOCUMENTS_DIR"))
        self.assertTrue(hasattr(config, "VECTORSTORE_DIR"))

if __name__ == "__main__":
    unittest.main()
