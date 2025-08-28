import chromadb
from chromadb.utils import embedding_functions
from src.config import config
from typing import List, Dict, Any, Optional
import logging
import os

logger = logging.getLogger(__name__)


class VectorStore:
    """ChromaDB vector database - Updated for ChromaDB >= 0.4.0"""

    def __init__(self, collection_name: str = "research_knowledge"):
        # Ensure database directory exists
        self.db_path = config.CHROMA_DB_PATH
        os.makedirs(self.db_path, exist_ok=True)

        # ✅ NEW: Simple PersistentClient initialization (no Settings object)
        self.client = chromadb.PersistentClient(path=self.db_path)

        # Initialize embedding function
        self.embedding_function = self._get_embedding_function()

        # Setup collection
        self.collection_name = collection_name
        self.collection = self._get_or_create_collection()

        logger.info(f"ChromaDB initialized at: {self.db_path}")
        logger.info(f"Collection: {self.collection_name}")

    def _get_embedding_function(self):
        """Get optimized embedding function"""
        try:
            # Use sentence-transformers for better embeddings
            return embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2",
                normalize_embeddings=True
            )
        except Exception as e:
            logger.warning(f"Failed to load sentence-transformers, using default: {e}")
            return embedding_functions.DefaultEmbeddingFunction()

    def _get_or_create_collection(self):
        """Get existing collection or create new one"""
        try:
            # Try to get existing collection
            collection = self.client.get_collection(
                name=self.collection_name,
                embedding_function=self.embedding_function
            )
            logger.info(f"Loaded existing collection: {self.collection_name}")
            return collection

        except Exception:
            # Create new collection
            collection = self.client.create_collection(
                name=self.collection_name,
                embedding_function=self.embedding_function,
                metadata={
                    "description": "Research agent knowledge base",
                    "embedding_model": "all-MiniLM-L6-v2"
                }
            )
            logger.info(f"Created new collection: {self.collection_name}")
            return collection

    def add_documents(self, documents: List[Dict[str, Any]], session_id: str = "default") -> bool:
        """Add documents to vector database"""
        try:
            if not documents:
                logger.warning("No documents to add")
                return False

            ids = []
            documents_text = []
            metadatas = []

            for i, doc in enumerate(documents):
                # Generate unique document ID
                content_hash = hash(doc.get('content', ''))
                doc_id = f"{session_id}_{i}_{abs(content_hash)}"
                ids.append(doc_id)

                # Extract text content
                content = doc.get('content', '')
                if len(content) > 8000:  # Truncate very long content
                    content = content[:8000] + "..."
                documents_text.append(content)

                # Enhanced metadata
                metadata = {
                    'title': doc.get('title', 'Unknown')[:500],
                    'url': doc.get('url', ''),
                    'session_id': session_id,
                    'relevance_score': float(doc.get('relevance_score', 0.0)),
                    'published_date': doc.get('published_date', ''),
                    'source_type': doc.get('source_type', 'search_result'),
                    'content_length': len(content),
                    'query_used': doc.get('query_used', '')
                }
                metadatas.append(metadata)

            # Add to collection in batches
            batch_size = 100
            for i in range(0, len(ids), batch_size):
                batch_ids = ids[i:i + batch_size]
                batch_docs = documents_text[i:i + batch_size]
                batch_meta = metadatas[i:i + batch_size]

                self.collection.add(
                    documents=batch_docs,
                    metadatas=batch_meta,
                    ids=batch_ids
                )

            logger.info(f"Added {len(documents)} documents to vector store")
            return True

        except Exception as e:
            logger.error(f"Error adding documents to vector store: {e}")
            return False

    def similarity_search(self,
                          query: str,
                          n_results: int = 5,
                          session_id: Optional[str] = None,
                          min_similarity: float = 0.0) -> List[Dict[str, Any]]:
        """Enhanced similarity search with filtering"""
        try:
            # Build where clause for filtering
            where_clause = {}
            if session_id:
                where_clause["session_id"] = session_id

            # Execute search
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                where=where_clause if where_clause else None,
                include=['documents', 'metadatas', 'distances']
            )

            # Format and filter results
            formatted_results = []
            if results['documents'] and len(results['documents']) > 0:
                for i in range(len(results['documents'][0])):
                    similarity_score = 1 - results['distances'][0][i]

                    # Filter by similarity threshold
                    if similarity_score >= min_similarity:
                        formatted_results.append({
                            'content': results['documents'][0][i],
                            'metadata': results['metadatas'][0][i],
                            'similarity_score': similarity_score,
                            'distance': results['distances'][0][i]
                        })

            # Sort by similarity score
            formatted_results.sort(key=lambda x: x['similarity_score'], reverse=True)

            logger.info(f"Found {len(formatted_results)} similar documents for query: '{query}'")
            return formatted_results

        except Exception as e:
            logger.error(f"Error in similarity search: {e}")
            return []

    def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics"""
        try:
            count = self.collection.count()

            stats = {
                "total_documents": count,
                "collection_name": self.collection_name,
                "database_path": self.db_path,
                "embedding_model": "all-MiniLM-L6-v2"
            }

            return stats

        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {
                "total_documents": 0,
                "collection_name": self.collection_name,
                "error": str(e)
            }

    def reset_database(self) -> bool:
        """Reset the entire database (use with caution)"""
        try:
            self.client.reset()
            logger.warning("Database has been reset - all data deleted")

            # Recreate collection
            self.collection = self._get_or_create_collection()
            return True

        except Exception as e:
            logger.error(f"Error resetting database: {e}")
            return False


# Global instance
vector_store = VectorStore()
