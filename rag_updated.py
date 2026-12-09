from fasthtml import common as fh
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings
from langchain_ollama.chat_models import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter  # type: ignore

# --------------------- RAG Setup (runs once at startup) ---------------------------------
with open("sotu.txt", "r") as f:
    sotu = f.read()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=20,
)
chunks = text_splitter.split_text(sotu)

embeddings = OllamaEmbeddings(model="nomic-embed-text")
vector_store = InMemoryVectorStore.from_texts(chunks, embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

llm = ChatOllama(model="llama3.2")

# --------------------- FastHTML App -----------------------------------------------------
CUSTOM_CSS = """
:root {
    --bg-page: #0f172a;
    --bg-card: #1e293b;
    --bg-input: #0f172a;
    --border: #334155;
    --text-main: #f8fafc;
    --text-muted: #94a3b8;
    --accent: #38bdf8;
    --accent-hover: #0ea5e9;
}

body {
    min-height: 100vh;
    background: radial-gradient(circle at top, #1e293b 0%, var(--bg-page) 70%);
    color: var(--text-main);
    padding: 2.5rem 1rem;
}

main.container {
    max-width: 720px;
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 2.25rem;
    box-shadow: 0 20px 45px rgba(0, 0, 0, 0.35);
}

main.container > h1 {
    font-size: 1.75rem;
    font-weight: 700;
    color: var(--text-main);
    margin-bottom: 0.4rem;
}

main.container > p:first-of-type {
    color: var(--text-muted);
    margin-bottom: 1.75rem;
}

form {
    display: flex;
    gap: 0.75rem;
    align-items: stretch;
    margin-bottom: 0.5rem;
}

form input[name="query"] {
    flex: 1;
    margin-bottom: 0;
    background: var(--bg-input);
    border: 1px solid var(--border);
    color: var(--text-main);
    border-radius: 10px;
    padding: 0.75rem 1rem;
}

form input[name="query"]:focus {
    border-color: var(--accent);
    box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.2);
}

form button[type="submit"] {
    width: auto;
    margin-bottom: 0;
    padding: 0.75rem 1.5rem;
    border-radius: 10px;
    background: var(--accent);
    border-color: var(--accent);
    color: #0f172a;
    font-weight: 700;
    cursor: pointer;
    transition: background 0.15s ease, transform 0.1s ease;
}

form button[type="submit"]:hover {
    background: var(--accent-hover);
    border-color: var(--accent-hover);
}

form button[type="submit"]:active {
    transform: scale(0.98);
}

.htmx-indicator {
    display: none;
    margin-top: 1rem;
    color: var(--accent);
    font-size: 0.95rem;
    font-weight: 500;
}

.htmx-request .htmx-indicator,
.htmx-request.htmx-indicator {
    display: block;
}

.answer-card {
    margin-top: 1.5rem;
    padding: 1.5rem;
    border-radius: 12px;
    background: var(--bg-input);
    border: 1px solid var(--border);
    box-shadow: none;
}

.answer-card h4 {
    color: var(--accent);
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.6rem;
}

.answer-card > p {
    color: var(--text-main);
    font-size: 1.05rem;
    line-height: 1.6;
    margin-bottom: 1.25rem;
}

.answer-card details {
    border-top: 1px solid var(--border);
    padding-top: 0.9rem;
    margin-bottom: 0;
}

.answer-card summary {
    color: var(--text-muted);
    font-size: 0.9rem;
    font-weight: 600;
    cursor: pointer;
}

.answer-card summary:hover {
    color: var(--text-main);
}

.source-chunk {
    font-size: 0.88rem;
    line-height: 1.5;
    color: #cbd5e1;
    padding: 0.85rem 1rem;
    margin-top: 0.75rem;
    border-left: 3px solid var(--accent);
    border-radius: 0 8px 8px 0;
    background: var(--bg-card);
}

.source-chunk strong {
    color: var(--accent);
}
"""
app, rt = fh.fast_app(live=False, hdrs=(fh.Style(CUSTOM_CSS),))


@rt("/")
def get():
    return fh.Titled(
        "2026 State of the Union — RAG Search",
        fh.P("Ask a question about the 2026 State of the Union address."),
        fh.Form(
            fh.Input(
                name="query",
                placeholder="What would the writing fellows committee like to know?",
                required=True,
                autofocus=True,
            ),
            fh.Button("Ask", type="submit"),
            hx_post="/ask",
            hx_target="#result",
            hx_swap="innerHTML",
            hx_indicator="#loading",
        ),
        fh.P("Searching document and generating answer...", id="loading", cls="htmx-indicator"),
        fh.Div(id="result"),
    )


@rt("/ask")
def post(query: str):
    retrieved_text = retriever.invoke(query)
    context = "\n\n".join(doc.page_content for doc in retrieved_text)

    messages = [
        (
            "system",
            "You are a helpful assistant that answers questions about the 2026 state of union address "
            "by president Trump. Use the following pieces of retrieved context to answer the questions. "
            "If you don't know the answer, just say that you don't know. Use two sentences maximum and "
            f"keep the answer concise. Here is the relevant context:\n{context}",
        ),
        ("user", query),
    ]
    results = llm.invoke(messages)

    source_items = [
        fh.Div(fh.Strong(f"Source {i + 1}: "), doc.page_content, cls="source-chunk")
        for i, doc in enumerate(retrieved_text)
    ]

    return fh.Article(
        fh.H4("Answer"),
        fh.P(results.content),
        fh.Details(
            fh.Summary(f"View Sources ({len(source_items)})"),
            *source_items,
        ),
        cls="answer-card",
    )


fh.serve()