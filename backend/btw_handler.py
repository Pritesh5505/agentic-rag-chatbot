import os
from collections.abc import Generator

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from tavily import TavilyClient

from backend.chat_models import ChatTurn
from backend.models import BtwRouteDecision

load_dotenv()


def handle_btw(query: str, turn: ChatTurn) -> Generator[str, None, None]:
    """Off-topic side channel — never touches the vector store or checkpointer."""
    route_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Decide if answering this question requires a real-time web search (recent events, "
         "current prices, breaking news) or if your general knowledge is sufficient."),
        ("human", "{query}"),
    ])
    decision = turn.invoke(route_prompt.format_messages(query=query), schema=BtwRouteDecision)

    if decision.needs_web_search:
        client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
        results = client.search(query, max_results=3)
        context = "\n\n".join(r["content"] for r in results["results"])
        sources = "\n".join(f"- {r['url']}" for r in results["results"])

        system = (
            "Answer the question using the web search results below. Be concise.\n\n"
            f"Results:\n{context}\n\nSources:\n{sources}"
        )
    else:
        system = "Answer the question concisely from your general knowledge."

    yield from turn.stream([("system", system), ("human", query)])
