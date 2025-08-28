import pytest
import os
import tempfile
import shutil
from unittest.mock import Mock, patch
from src.tools.tavily_search import TavilySearchTool
from src.tools.vector_store import VectorStore
from src.tools.memory_manager import MemoryManager
from src.models.schemas import SearchResult


class TestTavilySearchTool:
    """Test cases for Tavily search tool"""

    def setup_method(self):
        """Setup test environment"""
        self.search_tool = TavilySearchTool()

    @patch('src.tools.tavily_search.TavilyClient')
    def test_search_success(self, mock_tavily_client):
        """Test successful search"""
        # Mock Tavily response
        mock_response = {
            'results': [
                {
                    'title': 'Test Article',
                    'url': 'https://example.com/article1',
                    'content': 'This is test content about renewable energy.',
                    'score': 0.95,
                    'published_date': '2024-08-27'
                },
                {
                    'title': 'Another Article',
                    'url': 'https://example.com/article2',
                    'content': 'More content about solar power trends.',
                    'score': 0.87,
                    'published_date': '2024-08-26'
                }
            ]
        }

        mock_tavily_client.return_value.search.return_value = mock_response

        # Test search
        results = self.search_tool.search("renewable energy trends", max_results=5)

        # Assertions
        assert len(results) == 2
        assert results[0].title == 'Test Article'
        assert results[0].relevance_score == 0.95
        assert results[1].url == 'https://example.com/article2'

    @patch('src.tools.tavily_search.TavilyClient')
    def test_search_error_handling(self, mock_tavily_client):
        """Test search error handling"""
        # Mock Tavily error
        mock_tavily_client.return_value.search.side_effect = Exception("API Error")

        # Test search with error
        results = self.search_tool.search("test query")

        # Should return empty list on error
        assert results == []

    def test_search_caching(self):
        """Test search result caching"""
        # Mock first search
        with patch.object(self.search_tool.client, 'search') as mock_search:
            mock_search.return_value = {
                'results': [{'title': 'Test', 'url': 'test.com', 'content': 'content', 'score': 0.9}]}

            # First search
            results1 = self.search_tool.search("test query")

            # Second search (should use cache)
            results2 = self.search_tool.search("test query")

            # Should only call API once due to caching
            assert mock_search.call_count == 1
            assert len(results1) == len(results2)

    def test_multi_query_search(self):
        """Test multi-query search functionality"""
        with patch.object(self.search_tool, 'search') as mock_search:
            # Mock different results for different queries
            def search_side_effect(query, max_results=5):
                if "renewable" in query:
                    return [SearchResult(title="Renewable Article", url="renewable.com", content="renewable content",
                                         relevance_score=0.9)]
                else:
                    return [SearchResult(title="Solar Article", url="solar.com", content="solar content",
                                         relevance_score=0.8)]

            mock_search.side_effect = search_side_effect

            # Test multi-query search
            queries = ["renewable energy", "solar power"]
            results = self.search_tool.multi_query_search(queries, max_results_per_query=3)

            # Should have results from both queries
            assert len(results) == 2
            assert any("Renewable" in r.title for r in results)
            assert any("Solar" in r.title for r in results)


class TestVectorStore:
    """Test cases for Vector Store"""

    def setup_method(self):
        """Setup test environment with temporary database"""
        self.temp_dir = tempfile.mkdtemp()

        # Create vector store with temporary directory
        with patch('src.tools.vector_store.config') as mock_config:
            mock_config.CHROMA_DB_PATH = self.temp_dir
            self.vector_store = VectorStore()

    def teardown_method(self):
        """Cleanup test environment"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_add_and_search_documents(self):
        """Test adding documents and similarity search"""
        # Test documents
        test_docs = [
            {
                'title': 'Renewable Energy Overview',
                'url': 'https://example.com/renewable',
                'content': 'Renewable energy sources include solar, wind, and hydroelectric power.',
                'relevance_score': 0.95
            },
            {
                'title': 'Solar Power Technology',
                'url': 'https://example.com/solar',
                'content': 'Solar panels convert sunlight into electricity using photovoltaic cells.',
                'relevance_score': 0.88
            }
        ]

        # Add documents
        self.vector_store.add_documents(test_docs, session_id="test_session")

        # Search for similar content
        results = self.vector_store.similarity_search("solar energy", n_results=2, session_id="test_session")

        # Assertions
        assert len(results) > 0
        assert any("solar" in result['content'].lower() for result in results)

    def test_get_collection_stats(self):
        """Test collection statistics"""
        # Add some documents first
        test_docs = [
            {'title': 'Test Doc', 'url': 'test.com', 'content': 'Test content', 'relevance_score': 0.9}
        ]
        self.vector_store.add_documents(test_docs)

        # Get stats
        stats = self.vector_store.get_collection_stats()

        # Assertions
        assert 'total_documents' in stats
        assert stats['total_documents'] >= 1
        assert 'collection_name' in stats

    def test_empty_search(self):
        """Test search with no documents"""
        results = self.vector_store.similarity_search("nonexistent query")
        assert results == []


class TestMemoryManager:
    """Test cases for Memory Manager"""

    def setup_method(self):
        """Setup test environment"""
        self.temp_dir = tempfile.mkdtemp()
        self.memory_manager = MemoryManager(cache_dir=self.temp_dir)

    def teardown_method(self):
        """Cleanup test environment"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_store_and_load_session(self):
        """Test storing and loading session data"""
        session_id = "test_session_123"
        test_data = {
            "query": "test research query",
            "results": ["result1", "result2"],
            "confidence": 0.85
        }

        # Store session
        self.memory_manager.store_session(session_id, test_data, ttl_hours=1)

        # Load session
        loaded_data = self.memory_manager.load_session(session_id)

        # Assertions
        assert loaded_data is not None
        assert loaded_data["query"] == test_data["query"]
        assert loaded_data["confidence"] == test_data["confidence"]

    def test_expired_session_handling(self):
        """Test handling of expired sessions"""
        session_id = "expired_session"
        test_data = {"test": "data"}

        # Store session with very short TTL
        self.memory_manager.store_session(session_id, test_data, ttl_hours=0)

        # Try to load expired session
        loaded_data = self.memory_manager.load_session(session_id)

        # Should return None for expired session
        assert loaded_data is None

    def test_nonexistent_session(self):
        """Test loading nonexistent session"""
        result = self.memory_manager.load_session("nonexistent_session")
        assert result is None

    def test_search_result_caching(self):
        """Test search result caching functionality"""
        query = "test search query"
        test_results = [
            {"title": "Result 1", "url": "example1.com", "content": "content 1"},
            {"title": "Result 2", "url": "example2.com", "content": "content 2"}
        ]

        # Cache search results
        self.memory_manager.cache_search_results(query, test_results, ttl_hours=1)

        # Retrieve cached results
        cached_results = self.memory_manager.get_cached_search(query)

        # Assertions
        assert cached_results is not None
        assert len(cached_results) == 2
        assert cached_results[0]["title"] == "Result 1"

    def test_cleanup_expired_sessions(self):
        """Test cleanup of expired sessions"""
        # Create multiple sessions with different expiry times
        self.memory_manager.store_session("active_session", {"data": "active"}, ttl_hours=24)
        self.memory_manager.store_session("expired_session", {"data": "expired"}, ttl_hours=0)

        # Run cleanup
        self.memory_manager.cleanup_expired_sessions()

        # Check that active session still exists and expired session is gone
        assert self.memory_manager.load_session("active_session") is not None
        assert self.memory_manager.load_session("expired_session") is None


class TestIntegration:
    """Integration tests for tool interactions"""

    def setup_method(self):
        """Setup integration test environment"""
        self.temp_dir = tempfile.mkdtemp()

    def teardown_method(self):
        """Cleanup integration test environment"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch('src.tools.tavily_search.TavilyClient')
    def test_search_to_vector_store_pipeline(self, mock_tavily_client):
        """Test complete pipeline from search to vector storage"""
        # Mock Tavily response
        mock_response = {
            'results': [
                {
                    'title': 'AI Research Paper',
                    'url': 'https://arxiv.org/paper123',
                    'content': 'This paper discusses advanced AI research methodologies and findings.',
                    'score': 0.92,
                    'published_date': '2024-08-27'
                }
            ]
        }
        mock_tavily_client.return_value.search.return_value = mock_response

        # Create tools
        search_tool = TavilySearchTool()

        with patch('src.tools.vector_store.config') as mock_config:
            mock_config.CHROMA_DB_PATH = self.temp_dir
            vector_store = VectorStore()

        # Execute pipeline
        search_results = search_tool.search("AI research methodologies")

        # Convert to dict format for vector store
        doc_dicts = [
            {
                'title': result.title,
                'url': result.url,
                'content': result.content,
                'relevance_score': result.relevance_score
            }
            for result in search_results
        ]

        # Store in vector database
        vector_store.add_documents(doc_dicts, session_id="integration_test")

        # Search vector store
        similar_docs = vector_store.similarity_search("AI methodologies", n_results=1, session_id="integration_test")

        # Assertions
        assert len(search_results) == 1
        assert len(similar_docs) == 1
        assert "AI" in similar_docs[0]['content']


# Pytest fixtures
@pytest.fixture
def sample_search_results():
    """Fixture providing sample search results"""
    return [
        SearchResult(
            title="Renewable Energy Trends 2024",
            url="https://example.com/renewable-2024",
            content="The renewable energy sector continues to grow with solar and wind leading the way.",
            relevance_score=0.95,
            published_date="2024-08-27"
        ),
        SearchResult(
            title="Solar Panel Efficiency Improvements",
            url="https://example.com/solar-efficiency",
            content="New photovoltaic technologies are achieving higher efficiency rates.",
            relevance_score=0.88,
            published_date="2024-08-26"
        )
    ]


@pytest.fixture
def temp_vector_store():
    """Fixture providing temporary vector store"""
    temp_dir = tempfile.mkdtemp()

    with patch('src.tools.vector_store.config') as mock_config:
        mock_config.CHROMA_DB_PATH = temp_dir
        vector_store = VectorStore()

    yield vector_store

    # Cleanup
    shutil.rmtree(temp_dir, ignore_errors=True)


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
