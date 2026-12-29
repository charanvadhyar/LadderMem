from .base import Memory, Passage
from .full_context import FullContextMemory
from .graph_memory import (GraphMemory, LadderMemNoChain, LadderMemNoLadder, LadderMemRandomScore,
                           LadderMemSummariesOnly, RAGWithSummaries, LadderMemNoLinks,
                           LadderMemVerified, LadderMemVerifiedNoChain)
from .rag import RAGMemory

class RAGRandomMemory(RAGMemory):
    """RAG that forgets a random choice of chunks under a budget."""
    name = "rag_random"

    def __init__(self, embedder: str = "bm25", tokenizer: str | None = None, seed: int = 0, **_):
        super().__init__(embedder=embedder, tokenizer=tokenizer, forget_policy="random", seed=seed)


SYSTEMS = {"full_context": FullContextMemory, "rag": RAGMemory, "rag_random": RAGRandomMemory,
           "laddermem": GraphMemory, "laddermem_summaries": LadderMemSummariesOnly,
           "laddermem_noladder": LadderMemNoLadder, "laddermem_nochain": LadderMemNoChain,
           "laddermem_random": LadderMemRandomScore, "rag_summaries": RAGWithSummaries,
           "laddermem_nolinks": LadderMemNoLinks, "laddermem_verified": LadderMemVerified,
           "laddermem_verified_nochain": LadderMemVerifiedNoChain}

__all__ = ["Memory", "Passage", "FullContextMemory", "GraphMemory", "RAGMemory", "RAGRandomMemory", "SYSTEMS"]
