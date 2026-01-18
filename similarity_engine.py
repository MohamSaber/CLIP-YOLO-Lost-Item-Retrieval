"""
Similarity Search Engine Module
Handles FAISS indexing and similarity search

FAISS is used for:
Compressing vectors
Storing them in efficient structures
Using smart indexing to avoid scanning all vectors

"""
import faiss
import numpy as np
from typing import List, Tuple, Dict
import config


class SimilarityEngine:
    """
    FAISS-based similarity search engine
    """
    
    def __init__(self, dimension: int = config.EMBEDDING_DIMENSION):
        """
        Initialize FAISS index
        
        Args:
            dimension: Embedding dimension
        """
        self.dimension = dimension
        
        # Create FAISS index
        if config.FAISS_INDEX_TYPE == "Flat":
            self.index = faiss.IndexFlatIP(dimension)  # Inner Product (cosine similarity)
        else:
            # For large-scale, use IVF
            quantizer = faiss.IndexFlatIP(dimension)
            self.index = faiss.IndexIVFFlat(quantizer, dimension, 100)
        
        self.metadata = []  # Store frame info
        
        print(f"🔎 FAISS index initialized ({config.FAISS_INDEX_TYPE})")
        
    def add_embeddings(self, embeddings: np.ndarray, metadata: List[Dict]):
        """
        Add embeddings to the index
        
        Args:
            embeddings: Embedding vectors
            metadata: Associated metadata (frame_idx, timestamp, etc.)
        """
        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.dimension}, "
                f"got {embeddings.shape[1]}"
            )
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Add to index
        self.index.add(embeddings)
        self.metadata.extend(metadata)
        
        print(f"✅ Added {len(embeddings)} embeddings to index")
        print(f"📊 Total embeddings in index: {self.index.ntotal}")
        
    def search(self, query_embedding: np.ndarray, 
               top_k: int = config.TOP_K_RESULTS) -> Tuple[np.ndarray, np.ndarray]:
        """
        Search for similar embeddings
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of top results to return
            
        Returns:
            Tuple of (similarities, indices)
        """
        if self.index.ntotal == 0:
            raise ValueError("Index is empty. Add embeddings first.")
        
        # Normalize query
        query_embedding = query_embedding.astype(np.float32)
        faiss.normalize_L2(query_embedding)
        
        # Search
        similarities, indices = self.index.search(query_embedding, top_k)
        
        return similarities, indices
    
    def get_metadata(self, indices: np.ndarray) -> List[Dict]:
        """
        example of metadata
        'frame_idx': 47,
        'timestamp': 23.5,
        'class': 'person',
        'bbox': [120, 50, 250, 400],
        'confidence': 0.94,
        'similarity': 0.87  ← Added from search
        """
        results = []
        for idx in indices[0]:
            if 0 <= idx < len(self.metadata):
                results.append(self.metadata[idx])
            else:
                results.append({})
        
        return results
    
    def get_total_embeddings(self) -> int:
        """
        Get total number of embeddings in index
        
        Returns:
            Number of embeddings
        """
        return self.index.ntotal
    
    
    