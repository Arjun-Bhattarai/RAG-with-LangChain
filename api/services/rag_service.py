from integration.integration import RAGPipeline
from src.core.config import RAGConfig


class RAGService:

    def __init__(self, rag=None):
        self.rag = rag or RAGPipeline(config=RAGConfig.from_env())

    def query(self, query: str):
        return self.rag.run(
            query=query,
            evaluate=False,
        )
