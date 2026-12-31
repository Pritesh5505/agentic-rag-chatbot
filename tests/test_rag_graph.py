from unittest.mock import Mock, patch

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from backend.models import RelevancyDecision, RouterDecision
from backend.rag_graph import build_graph


@pytest.fixture
def graph():
    graph = build_graph(":memory:")
    yield graph
    graph.checkpointer.conn.close()


def ask(graph, turn, query):
    return graph.invoke(
        {
            "messages": [HumanMessage(content=query)],
            "session_id": "paper",
            "query": query,
            "retrieved_docs": [],
            "retrieval_attempts": 0,
            "rewrite_count": 0,
        },
        {"configurable": {"thread_id": "paper"}},
        context=turn,
    )


@pytest.mark.parametrize("verb", ["summarise", "summarize", "summaries"])
def test_whole_paper_uses_ordered_chunks_without_search(graph, verb):
    turn = Mock(caption="test")
    turn.invoke.return_value = AIMessage(content="Summary")
    chunks = [
        ("G-Eval", {"text": f"Section {i}.", "page": i // 3, "start_index": i % 3})
        for i in reversed(range(52))
    ]
    with patch("backend.vector_store._session_metadata", return_value=chunks):
        state = ask(graph, turn, f"Can you {verb} the whole paper for me?")
    assert state["answer"] == "Summary"
    assert len(state["retrieved_docs"]) == 52
    turn.invoke.assert_called_once()
    context = turn.invoke.call_args.args[0][-1]["content"]
    assert context.index("Section 0.") < context.index("Section 1.") < context.index("Section 51.")


def test_summary_asks_which_paper_without_mixing_sources(graph):
    turn = Mock(caption="test")
    chunks = [("One", {"text": "first"}), ("Two", {"text": "second"})]
    with patch("backend.vector_store._session_metadata", return_value=chunks):
        state = ask(graph, turn, "Summarize the entire paper")
    assert "Which paper" in state["answer"]
    turn.invoke.assert_not_called()


@patch("backend.rag_graph.vs_search")
def test_retrieval_never_replays_tool_calls(search, graph):
    search.return_value = [Document(page_content="Evidence")]
    turn = Mock(caption="test")
    turn.invoke.side_effect = [
        RouterDecision(route="retrieve"),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call_1",
                    "name": "retrieve_from_vectorstore",
                    "args": {"query": "results", "k": 4},
                }
            ],
        ),
        RelevancyDecision(is_relevant=True, reason="match"),
        AIMessage(content="First answer"),
        RouterDecision(route="retrieve"),
        AIMessage(content="Unsupported draft"),
        RelevancyDecision(is_relevant=True, reason="match"),
        AIMessage(content="Second answer"),
    ]
    assert ask(graph, turn, "Results?")["answer"] == "First answer"
    state = ask(graph, turn, "Methods?")
    assert state["answer"] == "Second answer"
    assert search.call_count == 2
    assert all(message.content != "Unsupported draft" for message in state["messages"])
    for call in turn.invoke.call_args_list:
        for message in call.args[0]:
            assert not isinstance(message, ToolMessage)
            assert not getattr(message, "tool_calls", None)


@patch("backend.rag_graph.vs_search")
def test_rewrite_changes_search_only(search, graph):
    search.side_effect = [[], [Document(page_content="Evidence")]]
    turn = Mock(caption="test")
    turn.invoke.side_effect = [
        RouterDecision(route="retrieve"),
        AIMessage(content="No tool call"),
        AIMessage(content="New keywords"),
        AIMessage(content="No tool call"),
        RelevancyDecision(is_relevant=True, reason="match"),
        AIMessage(content="Answer"),
    ]
    state = ask(graph, turn, "Original question")
    assert state["query"] == "Original question"
    assert search.call_args.kwargs["query"] == "New keywords"
    assert [m.content for m in state["messages"]] == ["Original question", "Answer"]


def test_long_summary_discloses_sampling_and_includes_final_page(graph):
    turn = Mock(caption="test")
    turn.invoke.return_value = AIMessage(content="Summary")
    chunks = [("Paper", {"text": str(i), "page": i}) for i in range(120)]
    with patch("backend.vector_store._session_metadata", return_value=chunks):
        state = ask(graph, turn, "Summarize the whole paper")
    docs = state["retrieved_docs"]
    assert "sampled" in state["answer"]
    assert len(docs) == 60
    assert (docs[0].page_content, docs[-1].page_content) == ("0", "119")


def test_history_hides_previous_drafts():
    from backend.rag_graph import chat_history

    question = HumanMessage(content="Question")
    draft = AIMessage(content="Placeholder", response_metadata={"model_provider": "test"})
    answer = AIMessage(content="Final", response_metadata={"model_caption": "test"})
    assert chat_history([question, draft, answer]) == [question, answer]
