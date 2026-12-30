import streamlit as st

from demo.retrieve import SemanticSearch


st.set_page_config(
    page_title="VectorForge",
    page_icon="🔍",
    layout="wide"
)

st.markdown(
    """
    <style>
        .stMainBlockContainer {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1300px;
        }

        [data-testid="stMetricValue"] {
            font-size: 1.65rem;
        }

        [data-testid="stVerticalBlock"] {
            gap: 0.8rem;
        }

        hr {
            margin: 0.6rem 0;
        }
    </style>
    """,
    unsafe_allow_html=True
)


@st.cache_resource
def load_engine():
    return SemanticSearch()


with st.spinner("Loading VectorForge..."):
    engine = load_engine()

with st.sidebar:
    st.header("Search settings")

    k = st.slider(
        "Number of results",
        min_value=1,
        max_value=20,
        value=5
    )

    nprobe = st.slider(
        "Clusters to search",
        min_value=1,
        max_value=engine.index.nlist,
        value=10,
        help=(
            "Increasing nprobe searches more clusters "
            "and generally improves retrieval recall."
        )
    )

    st.divider()

    st.subheader("Index information")

    st.metric(
        "Research papers",
        f"{engine.document_count:,}"
    )

    st.metric(
        "Indexed passages",
        f"{len(engine.chunks):,}"
    )

    st.write("**Algorithm** — IVF-Flat")
    st.write(f"**Clusters** — {engine.index.nlist}")
    st.write(f"**Dimensions** — {engine.index.store.dimension}")
    st.write("**Similarity** — Cosine")
    st.write(f"**Device** — {engine.device.upper()}")

    st.divider()

    st.caption("Embedding model")
    st.code("all-MiniLM-L6-v2", language=None)


st.title("VectorForge")

st.caption(
    "Semantic search across 5,183 scientific papers "
    "using a custom IVF-Flat vector search engine."
)

examples = {
    "Sleep and meditation":
        "Can meditation improve sleep in elderly people?",

    "Exercise and cognition":
        "How does exercise affect cognition in older adults?",

    "Cancer research":
        "What causes cancer cells to spread?"
}


def select_example(text):
    st.session_state["search_query"] = text
    st.session_state["run_example"] = True


st.write("Try an example")

columns = st.columns(len(examples))

for column, (label, text) in zip(columns, examples.items()):
    column.button(
        label,
        on_click=select_example,
        args=(text,),
        use_container_width=True
    )

with st.form("search_form"):
    query = st.text_input(
        "Search research papers",
        placeholder="Enter a research question...",
        key="search_query",
        label_visibility="collapsed"
    )

    submitted = st.form_submit_button(
        "Search papers",
        type="primary",
        use_container_width=True
    )

run_example = st.session_state.pop("run_example", False)


if submitted or run_example:
    if not query.strip():
        st.warning("Enter a research question.")
        st.session_state.pop("search_output", None)

    else:
        with st.spinner("Searching research papers..."):
            results, stats = engine.search(
                query,
                k=k,
                nprobe=nprobe
            )

        st.session_state["search_output"] = {
            "query": query,
            "results": results,
            "stats": stats,
            "k": k,
            "nprobe": nprobe
        }


if "search_output" in st.session_state:
    output = st.session_state["search_output"]

    results = output["results"]
    stats = output["stats"]

    st.divider()

    st.subheader("Search performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Retrieval time",
        f"{stats['search_ms']:.2f} ms"
    )

    col2.metric(
        "Embedding time",
        f"{stats['embedding_ms']:.2f} ms"
    )

    col3.metric(
        "Total processing",
        f"{stats['total_ms']:.2f} ms"
    )

    col4.metric(
        "Candidates scored",
        f"{stats['candidates']:,}"
    )

    fraction = stats["candidates"] / stats["total_vectors"]

    st.progress(fraction)

    st.caption(
        f"Searched {fraction:.2%} of indexed passages · "
        f"Skipped {1 - fraction:.2%} · "
        f"nprobe = {output['nprobe']}"
    )

    if k != output["k"] or nprobe != output["nprobe"]:
        st.info("Run the search again to apply the new settings.")

    st.divider()

    st.subheader(f"Results ({len(results)})")

    st.caption(f"Query — {output['query']}")

    if not results:
        st.warning("No matching documents were retrieved.")

    for rank, result in enumerate(results, start=1):
        with st.container(border=True):

            title_col, score_col = st.columns([6, 1])

            with title_col:
                st.markdown(
                    f"**{rank}. {result['title']}**"
                )

            with score_col:
                st.markdown(
                    f"**{result['similarity']:.4f}**"
                )
                st.caption("Cosine similarity")

            passage = result["passage"]

            preview = passage[:350]

            if len(passage) > 350:
                preview += "..."

            st.write(preview)

            if len(passage) > 350:
                with st.expander("Read full passage"):
                    st.write(passage)

            st.caption(
                f"Document ID: {result['document_id']} · "
                f"Chunk ID: {result['chunk_id']}"
            )