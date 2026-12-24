import asyncio
import json
import sys
from pathlib import Path
from uuid import uuid4

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.models import DeepEvalBaseEmbeddingModel, DeepEvalBaseLLM
from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import ContextConstructionConfig
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from backend.chat_models import ChatModel, ChatTurn, list_chat_models
from backend.embeddings import MODEL_ID, get_embeddings
from backend.paper_loader import load_document
from backend.rag_graph import build_graph
from backend.vector_store import add_paper

load_dotenv()

PDF_PATH            = "documents/Openclaw_Research_Report.pdf"
GOLDENS_FILE        = Path("goldens.json")
MAX_CONTEXTS        = 5
GOLDENS_PER_CONTEXT = 2
METRIC_THRESHOLD    = 0.7


class EvaluationJudge(DeepEvalBaseLLM):
    """Use the same eligible chat providers for scoring and question generation."""

    def __init__(self, models: list[ChatModel]):
        self.models = models
        super().__init__(model=models[0].id)

    def load_model(self):
        return self.models[0]

    def get_model_name(self):
        return self.model.id

    def generate(self, prompt, schema=None):
        response = ChatTurn(self.model, self.models).invoke(prompt, schema=schema)
        return response if schema else response.content

    async def a_generate(self, prompt, schema=None):
        return await asyncio.to_thread(self.generate, prompt, schema)


class EvaluationEmbeddings(DeepEvalBaseEmbeddingModel):
    def load_model(self):
        return get_embeddings()

    def get_model_name(self):
        return MODEL_ID

    def embed_texts(self, texts):
        return self.model.embed_documents(texts)

    def embed_text(self, text):
        return self.embed_texts([text])[0]

    async def a_embed_texts(self, texts):
        return await self.model.aembed_documents(texts)

    async def a_embed_text(self, text):
        return (await self.a_embed_texts([text]))[0]


def generate_goldens(judge: EvaluationJudge) -> list[dict]:
    synthesizer = Synthesizer(model=judge, max_concurrent=2)
    goldens = synthesizer.generate_goldens_from_docs(
        document_paths=[PDF_PATH],
        include_expected_output=True,
        max_goldens_per_context=GOLDENS_PER_CONTEXT,
        context_construction_config=ContextConstructionConfig(
            max_contexts_per_document=MAX_CONTEXTS,
            embedder=EvaluationEmbeddings(model=MODEL_ID),
            critic_model=judge,
        ),
    )
    pairs = [
        {"input": g.input, "expected_output": g.expected_output}
        for g in goldens
        if g.input and g.expected_output
    ]
    GOLDENS_FILE.write_text(json.dumps(pairs, indent=2, ensure_ascii=False), encoding="utf-8")
    return pairs


def load_goldens() -> list[dict]:
    return json.loads(GOLDENS_FILE.read_text(encoding="utf-8"))


def run_rag_query(
    graph, query: str, session_id: str, models: list[ChatModel]
) -> tuple[str, list[str]]:
    config = {"configurable": {"thread_id": str(session_id)}}
    final_state = graph.invoke(
        {
            "messages": [HumanMessage(content=query)],
            "session_id": session_id,
            "query": query,
            "retrieved_docs": [],
            "retrieval_attempts": 0,
            "rewrite_count": 0,
        },
        config=config,
        context=ChatTurn(models[0], models),
    )
    answer = final_state.get("answer") or ""
    retrieval_context = [doc.page_content for doc in (final_state.get("retrieved_docs") or [])]
    return answer, retrieval_context


def main() -> None:
    docs = load_document(PDF_PATH)
    models = list_chat_models()
    if not models:
        raise RuntimeError("No free chat models configured")
    judge = EvaluationJudge(models)
    pairs = load_goldens() if GOLDENS_FILE.exists() else generate_goldens(judge)
    graph = build_graph(db_path="eval_checkpoints.db")

    metrics = [
        metric(threshold=METRIC_THRESHOLD, model=judge)
        for metric in (
            ContextualPrecisionMetric,
            ContextualRecallMetric,
            ContextualRelevancyMetric,
            AnswerRelevancyMetric,
            FaithfulnessMetric,
        )
    ]

    test_cases = []
    for pair in pairs:
        session_id = f"evaluation_session_{uuid4()}"
        add_paper(docs, session_id)

        query = pair["input"] + " as per the report in knowledge base"
        answer, retrieval_context = run_rag_query(graph, query, session_id, models)
        test_cases.append(
            LLMTestCase(
                input=pair["input"],
                actual_output=answer,
                expected_output=pair["expected_output"],
                retrieval_context=retrieval_context,
            )
        )

    results = evaluate(
        test_cases,
        metrics,
        async_config=AsyncConfig(max_concurrent=3, throttle_value=5),
    )

    summary = []
    for test_result in results.test_results:
        summary.append({
            "input": test_result.input,
            "actual_output": test_result.actual_output,
            "success": test_result.success,
            "metrics": [
                {
                    "name": m.name,
                    "score": m.score,
                    "passed": m.success,
                    "reason": m.reason,
                }
                for m in test_result.metrics_data
            ],
        })

    results_path = Path("eval_results.json")
    results_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResults saved to {results_path}.")


if __name__ == "__main__":
    main()
