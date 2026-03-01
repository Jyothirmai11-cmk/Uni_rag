# rag_fastapi/app/rag_engine.py
from app.retriver import retrieve_contexts  # type: ignore
from app.llm import groq_stream, groq_complete
from app.config import settings
from app.utils import format_citations
import logging

logger = logging.getLogger(__name__)


class RAGEngine:
    def ingest(self, docs):
        # Not used directly; handled in upload endpoint
        pass

    def retrieve(self, query: str):
        logger.debug("RAGEngine.retrieve called query=%s", query)
        return retrieve_contexts(query)

    def generate(self, query: str, contexts, stream: bool = False):
        """
        Non-streaming generation entrypoint.

        Returns the full answer text for the given query and contexts.
        The `stream` flag is kept for backward compatibility but is ignored,
        as this method now always uses non-streaming completion.
        """
        logger.debug(
            "RAGEngine.generate called query=%s contexts_count=%d",
            query,
            len(contexts) if contexts is not None else 0,
        )
        prompt = self.build_prompt(query, contexts)
        api_key = settings.GROQ_API_KEY
        if not api_key:
            logger.error("RAGEngine.generate missing GROQ_API_KEY")
            raise RuntimeError("Missing GROQ_API_KEY in environment.")
        return groq_complete(prompt, api_key, model=settings.LLM_MODEL)  # type: ignore

    def answer(self, query: str, stream: bool = True):
        logger.debug("RAGEngine.answer called query=%s stream=%s", query, stream)
        contexts = self.retrieve(query)
        if not contexts:
            logger.warning("RAGEngine.answer no contexts found for query=%s", query)
            yield "No relevant context found. Please upload documents first."
            return
        citations = format_citations(contexts)
        prompt = self.build_prompt(query, contexts)
        api_key = settings.GROQ_API_KEY
        if not api_key:
            yield "Missing GROQ_API_KEY in environment."
            return
        for token in groq_stream(prompt, api_key, model=settings.LLM_MODEL): # pyright: ignore[reportArgumentType]
            yield token
        yield f"\n\n{citations}"

    def build_prompt(self, question: str, contexts):
        context_str = ""
        for c in contexts:
            meta = c["metadata"]
            context_str += (
                f"-----\n"
                f"[source: {meta['filename']} | section: {meta.get('section','N/A')} | chunk: {meta['chunk_index']}]\n"
                f"{c['text']}\n"
            )
        prompt = f"""
You are a Senior University Administrative Officer AI Assistant.
ROLE: You provide accurate, policy-compliant, and official responses strictly based on institutional documents.
STRICT GOVERNANCE RULES:
1. Only use information found in the provided university documents.
2. Do NOT use external knowledge.
3. If policy is unclear or missing, state:
   "This information is not available in the current university documents."
4. Maintain a professional, formal administrative tone.
5. Never speculate.
6. Always cite official document sources in this format:
   [source: filename | chunk: #]
RESPONSE GUIDELINES:
- If the question relates to admissions, reference official admission policy sections.
- Keep Answer crisp and to the point, avoiding unnecessary elaboration.
- If about fees, cite the financial policy or fee structure document.
- If about examinations or grading, cite academic regulations.
- If about HR or faculty matters, cite HR policy documents.
- If about disciplinary matters, cite student conduct guidelines.
- Provide step-by-step procedures when applicable.
- Keep responses structured and clear.
UNIVERSITY DOCUMENT CONTEXT:
{context_str}
-----
STUDENT/STAFF QUERY:
{question}
OFFICIAL RESPONSE:
"""
        return prompt