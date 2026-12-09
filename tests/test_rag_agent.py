import logging

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from src.agent import RAGAgent, _extract_used_sources, build_rag_chain, query_rag
from src.sql_tool import ToolResult


def _fake_vectorstore(documents, metadatas):
    class FakeCollection:
        def get(self, include):
            return {"documents": documents, "metadatas": metadatas}

    class FakeVectorstore:
        _collection = FakeCollection()

        def __init__(self, **kwargs):
            self.kwargs = kwargs

    return FakeVectorstore


def _stub_sql_tool(monkeypatch, agent, documents, detail):
    calls = []

    def run(question, employee_id, access_level="employee"):
        calls.append((question, employee_id, access_level))
        return ToolResult(agent.database_tool.name, documents, detail)

    monkeypatch.setattr(agent.database_tool, "run", run)
    return calls


def _stub_post(monkeypatch, payload):
    calls = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return payload

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return Response()

    monkeypatch.setattr("src.web_search_tool.requests.post", fake_post)
    return calls


class FakeRetriever:
    def __init__(self, documents=None):
        self.documents = documents or [
            Document(
                page_content="Leave policy context",
                metadata={"source": "leave_policy_report.pdf", "page": 0},
            )
        ]
        self.last_question = None

    def invoke(self, question):
        self.last_question = question
        return list(self.documents)


class FakeChain:
    """Small LCEL-shaped chain: input/chat_history in, answer/context out."""

    def __init__(self, base_retriever):
        self.base_retriever = base_retriever
        self.received_values = None
        self.retrieved_documents = None

    def invoke(self, values):
        assert set(values) == {"input", "chat_history"}
        self.received_values = values
        documents = self.base_retriever.invoke(values["input"])
        self.retrieved_documents = documents
        return {"answer": "Use the service desk.", "context": documents}


class FakeLLM:
    def __init__(self, route="POLICY", standalone=None):
        self.route = route
        self.standalone = standalone
        self.prompts = []

    def invoke(self, prompt):
        prompt_text = prompt.to_string() if hasattr(prompt, "to_string") else str(prompt)
        self.prompts.append(prompt_text)
        if "Rewrite the latest employee question" in prompt_text:
            return type("Response", (), {"content": self.standalone or "Which leave request is pending?"})()
        if "Choose the one operation" in prompt_text:
            return type("Response", (), {"content": self.route})()
        return type("Response", (), {"content": "SELECT SUM(amount) FROM expense_claims "
                                              "WHERE employee_id = :employee_id"})()


def test_dynamic_router_runs_sql_for_transactional_question(monkeypatch):
    retriever = FakeRetriever()
    chain = FakeChain(retriever)
    llm = FakeLLM(route="SQL")
    agent = RAGAgent(chain, retriever, "EMP00001", llm)
    database_document = Document(
        page_content='SQL query result: {"sum": 35.0}',
        metadata={"source": "database:expense_claims"},
    )
    calls = _stub_sql_tool(
        monkeypatch,
        agent,
        [database_document],
        "SELECT SUM(amount) FROM expense_claims WHERE employee_id = :employee_id",
    )

    result = query_rag(agent, "How much did I spend on travel?")

    assert calls == [("How much did I spend on travel?", "EMP00001", "employee")]
    assert "How much did I spend on travel?" in llm.prompts[0]
    assert chain.received_values["input"] == "How much did I spend on travel?"
    assert retriever.last_question == "How much did I spend on travel?"
    assert "database:expense_claims" in result["sources"]
    assert "leave_policy_report.pdf (p. 1)" in result["sources"]
    assert result["tools_used"] == ["hybrid_retriever", "llm_sql_database"]


def test_dynamic_router_skips_sql_for_pure_policy_question(monkeypatch):
    retriever = FakeRetriever()
    chain = FakeChain(retriever)
    agent = RAGAgent(chain, retriever, "EMP00001", FakeLLM(route="POLICY"))

    def unexpected_sql_call(*_args, **_kwargs):
        raise AssertionError("SQL should not run for a policy question")

    monkeypatch.setattr(agent.database_tool, "run", unexpected_sql_call)
    result = query_rag(agent, "What is the leave policy?")

    assert chain.received_values["input"] == "What is the leave policy?"
    assert result["sources"] == ["leave_policy_report.pdf (p. 1)"]
    assert result["tools_used"] == ["hybrid_retriever"]
    assert result["sql"] is None


def test_router_selects_sql_for_hybrid_question_and_noisy_output(monkeypatch):
    retriever = FakeRetriever()
    chain = FakeChain(retriever)
    llm = FakeLLM(route="The best route is SQL. + POLICY")
    agent = RAGAgent(chain, retriever, "EMP00001", llm)
    calls = _stub_sql_tool(
        monkeypatch,
        agent,
        [Document(page_content="Claim total: $40", metadata={"source": "database:expense_claims"})],
        "SELECT SUM(amount) FROM expense_claims WHERE employee_id = :employee_id",
    )

    result = query_rag(
        agent,
        "How much did I claim for Meals, and what is the policy allowance?",
    )

    assert calls and calls[0][2] == "employee"
    assert result["tools_used"] == ["hybrid_retriever", "llm_sql_database"]
    assert "automatically\nretrieves relevant policy documents too" in llm.prompts[0]
    assert "remaining personal allowances or budgets" in llm.prompts[0]


@pytest.mark.parametrize(
    ("detail", "expected_status"),
    [
        ("SELECT amount FROM expense_claims WHERE employee_id = :employee_id", "SQL query executed successfully and returned 0 matching rows."),
        ("SQL not run: database unavailable", "SQL lookup could not run (SQL not run: database unavailable)."),
    ],
)
def test_empty_sql_result_injects_query_status_document(monkeypatch, detail, expected_status):
    retriever = FakeRetriever()
    llm = FakeLLM(route="SQL.")
    agent = RAGAgent(None, retriever, "EMP00001", llm)
    chain = FakeChain(agent.context_retriever)
    agent.chain = chain
    _stub_sql_tool(monkeypatch, agent, [], detail)

    query_rag(agent, "How much did I claim for Meals?")

    status_documents = [
        document for document in chain.retrieved_documents
        if document.metadata.get("source") == "database:query_status"
    ]
    assert len(status_documents) == 1
    assert status_documents[0].page_content == expected_status


def test_extract_used_sources_strips_footer_and_filters_unretrieved_labels():
    answer, sources = _extract_used_sources(
        "The policy allows this.\nSOURCES: [policy.pdf (p. 1)] | `database:payroll_history` | made_up",
        {"policy.pdf (p. 1)", "database:payroll_history", "unused.pdf"},
    )
    assert answer == "The policy allows this."
    assert sources == ["policy.pdf (p. 1)", "database:payroll_history"]


def test_extract_used_sources_supports_none_and_missing_footer_fallback():
    assert _extract_used_sources(
        "Your profile says this.\nSOURCES: NONE", {"profile.pdf"}
    ) == ("Your profile says this.", [])
    assert _extract_used_sources("Answer without a footer", {"b.pdf", "a.pdf"}) == (
        "Answer without a footer", ["a.pdf", "b.pdf"]
    )


def test_query_rag_returns_only_sources_named_in_answer_footer():
    documents = [
        Document(page_content="Used policy", metadata={"source": "policy.pdf", "page": 0}),
        Document(page_content="Unused policy", metadata={"source": "other.pdf", "page": 0}),
    ]

    class CitedChain:
        def invoke(self, _values):
            return {
                "answer": "Answer from one source.\nSOURCES: [policy.pdf (p. 1)]",
                "context": documents,
            }

    result = query_rag(CitedChain(), "Question?")
    assert result["answer"] == "Answer from one source."
    assert result["sources"] == ["policy.pdf (p. 1)"]


def test_followup_is_condensed_before_router_and_sql_tool(monkeypatch):
    retriever = FakeRetriever()
    chain = FakeChain(retriever)
    llm = FakeLLM(route="SQL", standalone="Which of my expense claims are still pending approval?")
    agent = RAGAgent(chain, retriever, "EMP00001", llm)
    agent._chat_history = [
        HumanMessage(content="Show me my expense claims."),
        AIMessage(content="You have several expense claims this year."),
    ]
    calls = _stub_sql_tool(
        monkeypatch, agent, [], "SELECT ..."
    )

    agent.invoke("And which are still pending?")

    standalone = "Which of my expense claims are still pending approval?"
    assert calls == [(standalone, "EMP00001", "employee")]
    assert standalone in llm.prompts[-1]
    assert "And which are still pending?" not in llm.prompts[-1]
    assert chain.received_values["input"] == standalone
    assert len(chain.received_values["chat_history"]) == 2
    assert agent._chat_history[-2].content == "And which are still pending?"


def test_query_rag_lcel_fallback_uses_context_and_page_citations():
    documents = [
        Document(page_content="Policy", metadata={"source": "benefits_guide.pdf", "page": 1}),
        Document(page_content="Fact", metadata={"source": "company_guide:Payroll schedule", "page": 0}),
        Document(page_content="SQL", metadata={"source": "database:payroll_history"}),
    ]

    class LCELChain:
        def invoke(self, values):
            assert values == {"input": "Question?", "chat_history": []}
            return {"answer": "Answer", "context": documents}

    result = query_rag(LCELChain(), "Question?")
    assert result["sources"] == [
        "benefits_guide.pdf (p. 2)",
        "company_guide:Payroll schedule",
        "database:payroll_history",
    ]


def test_load_vectorstore_and_hybrid_retriever_work_without_google_key(monkeypatch):
    from src import retriever as retriever_module
    from langchain_community.retrievers import BM25Retriever

    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    fake_vectorstore = _fake_vectorstore(["Policy text here"], [{"source": "policy.pdf"}])
    monkeypatch.setattr(retriever_module, "Chroma", fake_vectorstore)
    vectorstore = retriever_module.load_vectorstore()
    assert vectorstore.kwargs["embedding_function"] is None
    retriever = retriever_module.create_hybrid_retriever(vectorstore)
    assert isinstance(retriever, BM25Retriever)


def test_rrf_falls_back_to_bm25_when_semantic_retrieval_raises(caplog):
    from src.retriever import RRFRetriever

    document = Document(page_content="BM25 result", metadata={"source": "policy.pdf"})

    class RaisingRetriever:
        def invoke(self, _query):
            raise RuntimeError("quota exhausted")

    class KeywordRetriever:
        def invoke(self, _query):
            return [document]

    retriever = RRFRetriever(
        retriever_a=RaisingRetriever(), retriever_b=KeywordRetriever(),
    )
    with caplog.at_level(logging.WARNING):
        assert retriever.invoke("policy") == [document]
    assert "Semantic retrieval failed" in caplog.text


def test_rrf_applies_semantic_weight():
    from src.retriever import RRFRetriever

    semantic_doc = Document(page_content="semantic", metadata={})
    keyword_doc = Document(page_content="keyword", metadata={})

    class StaticRetriever:
        def __init__(self, documents):
            self.documents = documents

        def invoke(self, _query):
            return self.documents

    retriever = RRFRetriever(
        retriever_a=StaticRetriever([semantic_doc]),
        retriever_b=StaticRetriever([keyword_doc]),
        semantic_weight=0.8,
    )
    assert [doc.page_content for doc in retriever.invoke("query")] == ["semantic", "keyword"]


def test_rrf_preserves_identical_snippets_from_different_sources():
    from src.retriever import RRFRetriever

    first = Document(
        page_content="Identical snippet", metadata={"source": "one.pdf", "page": 0}
    )
    second = Document(
        page_content="Identical snippet", metadata={"source": "two.pdf", "page": 3}
    )

    class StaticRetriever:
        def __init__(self, document):
            self.document = document

        def invoke(self, _query):
            return [self.document]

    retriever = RRFRetriever(
        retriever_a=StaticRetriever(first), retriever_b=StaticRetriever(second)
    )

    assert retriever.invoke("snippet") == [first, second]


def test_create_hybrid_retriever_raises_on_empty_store():
    from src import retriever as retriever_module

    fake_vectorstore = _fake_vectorstore([], [])
    with pytest.raises(ValueError, match="Vector store is empty"):
        retriever_module.create_hybrid_retriever(fake_vectorstore())


def test_build_rag_chain_uses_plain_langchain_core(monkeypatch):
    from langchain_core.messages import AIMessage
    from src import agent as agent_module

    document = Document(page_content="Company policy context", metadata={"source": "policy.pdf"})

    class ContextCheckingLLM:
        def invoke(self, prompt):
            assert "Company policy context" in prompt.to_string()
            assert "[policy.pdf]" in prompt.to_string()
            return AIMessage(content="Answer from context")

    monkeypatch.setattr(agent_module, "get_llm", lambda **_kwargs: ContextCheckingLLM())
    chain = build_rag_chain(FakeRetriever([document]), model="fake-model")
    result = chain.invoke({"input": "What is the policy?", "chat_history": []})

    assert result["answer"] == "Answer from context"
    assert result["context"] == [document]


def test_build_rag_agent_reuses_one_llm_for_answer_and_routing(monkeypatch):
    from src import agent as agent_module

    llm = FakeLLM()
    calls = []

    def get_llm_once(*_args, **_kwargs):
        calls.append(True)
        return llm

    monkeypatch.setattr(agent_module, "get_llm", get_llm_once)
    agent = agent_module.build_rag_agent(FakeRetriever())

    assert len(calls) == 1
    assert agent.chain.llm is llm
    assert agent.router_llm is llm
    assert agent.action_tool.llm is llm


def test_role_filtered_hybrid_retriever_filters_bm25_documents(monkeypatch):
    from src import retriever as retriever_module

    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    documents = [
        "Public office holiday schedule",
        "Confidential HR compensation investigation",
    ]
    metadatas = [
        {"source": "holidays.pdf", "access_level": "public"},
        {"source": "hr_notes.pdf", "access_level": "hr_only"},
    ]
    employee_retriever = retriever_module.create_hybrid_retriever(
        _fake_vectorstore(documents, metadatas)(), access_level="employee"
    )
    hr_retriever = retriever_module.create_hybrid_retriever(
        _fake_vectorstore(documents, metadatas)(), access_level="hr"
    )

    assert all("Confidential" not in doc.page_content for doc in employee_retriever.invoke("compensation"))
    assert any("Confidential" in doc.page_content for doc in hr_retriever.invoke("compensation"))


def test_web_search_tool_uses_tavily(monkeypatch):
    from src.web_search_tool import WebSearchTool

    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily")
    monkeypatch.setenv("SERPER_API_KEY", "test-serper")
    calls = _stub_post(monkeypatch, {
        "results": [{"title": "IRS", "url": "https://irs.gov/401k", "content": "Public limit"}]
    })
    result = WebSearchTool().run("IRS 401(k) limits")

    assert calls[0][0] == "https://api.tavily.com/search"
    assert calls[0][1]["json"]["api_key"] == "test-tavily"
    assert result.documents[0].page_content == "Public limit"
    assert result.documents[0].metadata == {
        "source": "web:https://irs.gov/401k", "title": "IRS"
    }


def test_web_search_tool_uses_serper_when_tavily_key_is_missing(monkeypatch):
    from src.web_search_tool import WebSearchTool

    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv("SERPER_API_KEY", "test-serper")
    calls = _stub_post(monkeypatch, {
        "organic": [{"title": "Labor law", "link": "https://dol.gov/rule", "snippet": "Public rule"}]
    })
    result = WebSearchTool().run("public labor law")

    assert calls[0][0] == "https://google.serper.dev/search"
    assert calls[0][1]["headers"]["X-API-KEY"] == "test-serper"
    assert result.documents[0].metadata == {
        "source": "web:https://dol.gov/rule", "title": "Labor law"
    }


def test_web_search_tool_returns_notice_when_no_provider_key_is_set(monkeypatch, caplog):
    from src.web_search_tool import WebSearchTool

    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with caplog.at_level(logging.WARNING):
        result = WebSearchTool().run("public question")

    assert len(result.documents) == 1
    assert result.documents[0].page_content == (
        "External web search is unavailable because no search API key is configured."
    )
    assert result.documents[0].metadata == {"source": "web:unavailable"}
    assert "no search API key is configured" in caplog.text


def test_web_search_tool_uses_gemini_google_search_grounding(monkeypatch):
    from src.web_search_tool import WebSearchTool

    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google")
    calls = _stub_post(monkeypatch, {
        "candidates": [{
            "content": {"parts": [{"text": "Grounded public answer."}]},
            "groundingMetadata": {"groundingChunks": [{
                "web": {"uri": "https://example.com/source", "title": "Official source"}
            }]},
        }]
    })

    result = WebSearchTool().run("public question")

    assert calls[0][0].endswith("/models/gemini-2.5-flash:generateContent")
    assert calls[0][1]["params"] == {"key": "test-google"}
    assert calls[0][1]["timeout"] == 20
    assert calls[0][1]["json"] == {
        "contents": [{"parts": [{"text": "public question"}]}],
        "tools": [{"google_search": {}}],
    }
    assert result.documents[0].page_content == "Grounded public answer."
    assert result.documents[0].metadata == {
        "source": "web:https://example.com/source", "title": "Official source"
    }


def test_web_search_tool_uses_generic_grounding_source_without_urls(monkeypatch):
    from src.web_search_tool import WebSearchTool

    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google")
    _stub_post(monkeypatch, {
        "candidates": [{
            "content": {"parts": [{"text": "Grounded text without source URLs."}]},
            "groundingMetadata": {"groundingChunks": []},
        }]
    })

    result = WebSearchTool().run("public question")

    assert len(result.documents) == 1
    assert result.documents[0].page_content == "Grounded text without source URLs."
    assert result.documents[0].metadata == {
        "source": "web:google_search", "title": "Google Search Grounding"
    }


def test_web_search_route_adds_web_documents_to_retrieval_context(monkeypatch):
    retriever = FakeRetriever()
    agent = RAGAgent(None, retriever, "EMP00001", FakeLLM(route="WEB_SEARCH"))
    chain = FakeChain(agent.context_retriever)
    agent.chain = chain
    web_document = Document(
        page_content="Public IRS limit information",
        metadata={"source": "web:https://irs.gov/limits", "title": "IRS limits"},
    )
    monkeypatch.setattr(
        agent.web_search_tool,
        "run",
        lambda _question: ToolResult("web_search", [web_document], None),
    )

    result = query_rag(agent, "What are the public IRS contribution limits?")

    assert any(
        doc.page_content == "Public IRS limit information"
        for doc in chain.retrieved_documents
    )
    assert "web:https://irs.gov/limits" in result["sources"]
    assert result["tools_used"] == ["web_search"]
