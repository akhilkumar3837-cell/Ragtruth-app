import os
import sys
import tempfile
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TruthRAG",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title { font-size: 2.5rem; font-weight: 800; color: #1a1a2e; }
    .subtitle   { font-size: 1.1rem; color: #6c757d; margin-bottom: 2rem; }
    .score-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px; padding: 1.5rem; color: white; text-align: center;
    }
    .score-number { font-size: 3rem; font-weight: 800; }
    .verdict-faithful    { background: #d4edda; border-left: 4px solid #28a745; padding: 8px 12px; margin: 4px 0; border-radius: 4px; }
    .verdict-neutral     { background: #fff3cd; border-left: 4px solid #ffc107; padding: 8px 12px; margin: 4px 0; border-radius: 4px; }
    .verdict-contradiction { background: #f8d7da; border-left: 4px solid #dc3545; padding: 8px 12px; margin: 4px 0; border-radius: 4px; }
    .answer-box {
        background: #f8f9fa; border-radius: 8px; padding: 1.2rem;
        border: 1px solid #dee2e6; font-size: 1rem; line-height: 1.7;
    }
    .refused-box {
        background: #fff3cd; border-radius: 8px; padding: 1.2rem;
        border: 2px solid #ffc107; font-size: 1rem;
    }
    .chunk-card {
        background: white; border-radius: 8px; padding: 1rem;
        border: 1px solid #e9ecef; margin: 0.5rem 0; font-size: 0.85rem;
    }
    .stButton > button {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white; border: none; border-radius: 8px;
        padding: 0.6rem 2rem; font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ── Session State ─────────────────────────────────────────────────────────────
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "history"  not in st.session_state:
    st.session_state.history  = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/search--v1.png", width=60)
    st.markdown("## ⚙️ TruthRAG Settings")
    st.divider()

    # FIX: label was the hardcoded API key value; env var name was also wrong.
    #      The label is now a human-readable string, and we set GROQ_API_KEY correctly.
    groq_key = st.text_input(
        "Groq API Key",
        type="password",
        help="Get a free key at console.groq.com",
        placeholder="gsk_…",
    )
    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key
        import config
        config.GROQ_API_KEY = groq_key

    st.divider()

    # Faithfulness Gate Toggle
    use_gate = st.toggle(
        "Enable Faithfulness Gate",
        value=True,
        help="Refuse to answer when faithfulness score is too low"
    )
    threshold = st.slider(
        "Faithfulness Threshold",
        min_value=0.0, max_value=1.0, value=0.5, step=0.05,
        help="Answers below this score are refused"
    )

    import config
    config.FAITHFULNESS_THRESHOLD = threshold

    st.divider()
    st.caption("TruthRAG • RAG + Hallucination Detection")
    st.caption("Built for university ML project")


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🔍 TruthRAG</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Retrieval-Augmented Generation with Semantic Hallucination Detection</div>',
    unsafe_allow_html=True
)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📄 Ingest Documents", "💬 Ask Questions", "📊 Evaluation"])


# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — INGEST
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Load Your Knowledge Base")

    input_mode = st.radio(
        "Input method",
        ["Upload files", "Paste text", "Use sample data"],
        horizontal=True,
    )

    docs_ready = False

    if input_mode == "Upload files":
        uploaded = st.file_uploader(
            "Upload .txt or .pdf files",
            type=["txt", "pdf"],
            accept_multiple_files=True,
        )
        if uploaded:
            st.success(f"{len(uploaded)} file(s) uploaded")
            docs_ready = True

    elif input_mode == "Paste text":
        pasted = st.text_area(
            "Paste your document text here",
            height=250,
            placeholder="Paste any text you want to query…",
        )
        docs_ready = bool(pasted.strip())

    else:  # Sample data
        st.info("📚 Will use built-in sample texts about machine learning concepts.")
        docs_ready = True

    col1, col2 = st.columns([1, 3])
    with col1:
        build_btn = st.button("🏗️ Build Index", disabled=not docs_ready)

    if build_btn:
        with st.spinner("Building FAISS index… (this may take 30–60 seconds)"):
            try:
                from ingestion import ingest

                if input_mode == "Upload files":
                    all_texts = []
                    for f in uploaded:
                        if f.name.endswith(".txt"):
                            all_texts.append(f.read().decode("utf-8"))
                        elif f.name.endswith(".pdf"):
                            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                                tmp.write(f.read())
                                tmp_path = tmp.name
                            from langchain_community.document_loaders import PyPDFLoader
                            loader = PyPDFLoader(tmp_path)
                            pages = loader.load()
                            all_texts.extend([p.page_content for p in pages])
                    vectorstore = ingest(texts=all_texts)

                elif input_mode == "Paste text":
                    vectorstore = ingest(texts=[pasted])

                else:
                    SAMPLE_TEXTS = [
                        """The Transformer architecture, introduced in 'Attention is All You Need' (2017),
                        relies on self-attention mechanisms to process sequences in parallel. Unlike RNNs,
                        Transformers do not process tokens sequentially, allowing efficient training on GPUs.
                        The key components are multi-head attention, positional encoding, and feed-forward layers.""",

                        """Retrieval-Augmented Generation (RAG) combines a retrieval system with a language model.
                        Given a query, relevant documents are fetched from a vector store and appended to the
                        prompt before generation. This grounds the model in factual context and reduces hallucination,
                        but the quality of retrieval heavily impacts final answer quality.""",

                        """Hallucination in large language models refers to the generation of factually incorrect
                        or unsupported content. NLI-based scorers detect hallucination by checking whether model
                        outputs are entailed by the source context. DeBERTa models achieve state-of-the-art
                        performance on natural language inference benchmarks like MNLI and SNLI.""",

                        """FAISS (Facebook AI Similarity Search) is a library for efficient similarity search
                        over dense vectors. It supports both exact and approximate nearest neighbor search,
                        with index types like Flat, IVF, and HNSW. FAISS is widely used in production RAG
                        systems due to its speed and scalability.""",

                        """Fine-tuning large language models using Direct Preference Optimization (DPO) allows
                        models to learn from human preference data without requiring a separate reward model.
                        DPO has been shown to produce models that follow instructions more reliably and
                        generate fewer hallucinations compared to standard supervised fine-tuning.""",
                    ]
                    vectorstore = ingest(texts=SAMPLE_TEXTS)

                st.session_state.vectorstore = vectorstore
                from pipeline import TruthRAGPipeline
                st.session_state.pipeline = TruthRAGPipeline(
                    vectorstore, use_faithfulness_gate=use_gate
                )
                st.success("✅ Index built successfully! Go to the 'Ask Questions' tab.")

            except Exception as e:
                st.error(f"Error building index: {e}")


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — QUERY
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Ask a Question")

    if st.session_state.pipeline is None:
        st.warning("⚠️ Please build an index first in the 'Ingest Documents' tab.")
    else:
        question = st.text_input(
            "Your question",
            placeholder="What is the Transformer architecture?",
        )

        ask_btn = st.button("🔍 Ask TruthRAG", disabled=not question)

        if ask_btn and question:
            with st.spinner("Retrieving, generating, and scoring …"):
                try:
                    result = st.session_state.pipeline.query(question)
                    st.session_state.history.append(result)
                except Exception as e:
                    st.error(f"Pipeline error: {e}")
                    result = None

            if result:
                faith = result["faithfulness"]
                score = result["faithfulness_score"]

                # ── Score Card ────────────────────────────────────────────
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    color = "#28a745" if score >= 0.75 else "#ffc107" if score >= 0.5 else "#dc3545"
                    st.markdown(f"""
                    <div class="score-card" style="background: {color};">
                        <div style="font-size:0.9rem;">Faithfulness Score</div>
                        <div class="score-number">{score:.0%}</div>
                    </div>""", unsafe_allow_html=True)
                with col2:
                    st.metric("Verdict", faith.label)
                with col3:
                    st.metric("✅ Grounded", faith.num_entailed)
                with col4:
                    st.metric("❌ Contradicted", faith.num_contradicted)

                st.divider()

                # ── Answer ────────────────────────────────────────────────
                col_ans, col_ctx = st.columns([3, 2])
                with col_ans:
                    st.markdown("#### 💬 Answer")
                    if result["refused"]:
                        st.markdown(
                            f'<div class="refused-box">{result["answer"]}</div>',
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown(
                            f'<div class="answer-box">{result["answer"]}</div>',
                            unsafe_allow_html=True
                        )

                    # Per-sentence verdicts
                    st.markdown("#### 🔬 Sentence-Level Verdicts")
                    for v in faith.verdicts:
                        css_class = {
                            "ENTAILMENT":    "verdict-faithful",
                            "NEUTRAL":       "verdict-neutral",
                            "CONTRADICTION": "verdict-contradiction",
                        }.get(v.label, "verdict-neutral")

                        icon = {"ENTAILMENT": "✅", "NEUTRAL": "⚠️", "CONTRADICTION": "❌"}.get(v.label, "❓")
                        st.markdown(
                            f'<div class="{css_class}">{icon} <b>{v.label}</b> ({v.score:.2f}) — {v.sentence}</div>',
                            unsafe_allow_html=True
                        )

                # ── Context Chunks ────────────────────────────────────────
                with col_ctx:
                    st.markdown("#### 📚 Retrieved Context")
                    for i, chunk in enumerate(result["context_chunks"]):
                        with st.expander(f"Chunk {i+1} (score: {result['retrieval_scores'][i]:.3f})"):
                            st.write(chunk)

        # ── History ───────────────────────────────────────────────────────
        if st.session_state.history:
            st.divider()
            st.markdown("#### 📜 Query History")
            hist_df = pd.DataFrame([
                {
                    "Question": r["question"][:60] + "…",
                    "Score": f"{r['faithfulness_score']:.0%}",
                    "Verdict": r["faithfulness"].label,
                    "Refused": "Yes" if r["refused"] else "No",
                }
                for r in st.session_state.history
            ])
            st.dataframe(hist_df, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — EVALUATION
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Evaluation Dashboard")

    if not st.session_state.history:
        st.info("Ask some questions first — your results will appear here.")
    else:
        history = st.session_state.history
        scores  = [r["faithfulness_score"] for r in history]
        labels  = [r["faithfulness"].label  for r in history]
        refused = [r["refused"]             for r in history]

        # ── Summary Metrics ───────────────────────────────────────────────
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Queries Run",       len(history))
        col2.metric("Avg Faithfulness",  f"{sum(scores)/len(scores):.0%}")
        col3.metric("Answers Refused",   sum(refused))
        col4.metric("Fully Faithful",    sum(1 for s in scores if s >= 0.75))

        st.divider()

        col_a, col_b = st.columns(2)

        # ── Faithfulness Over Time ─────────────────────────────────────────
        with col_a:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                y=scores, mode="lines+markers",
                marker=dict(
                    color=["#28a745" if s >= 0.75 else "#ffc107" if s >= 0.5 else "#dc3545" for s in scores],
                    size=10,
                ),
                line=dict(color="#667eea", width=2),
                name="Faithfulness",
            ))
            fig.add_hline(y=config.FAITHFULNESS_THRESHOLD, line_dash="dash",
                          line_color="red", annotation_text="Threshold")
            fig.update_layout(
                title="Faithfulness Score per Query",
                xaxis_title="Query #", yaxis_title="Score",
                yaxis=dict(range=[0, 1]), height=320,
            )
            st.plotly_chart(fig, use_container_width=True)

        # ── Verdict Distribution ───────────────────────────────────────────
        with col_b:
            label_counts = pd.Series(labels).value_counts()
            fig2 = px.pie(
                values=label_counts.values,
                names=label_counts.index,
                title="Verdict Distribution",
                color_discrete_map={
                    "✅ Faithful": "#28a745",
                    "⚠️ Partially Faithful": "#ffc107",
                    "❌ Hallucinated": "#dc3545",
                },
                height=320,
            )
            st.plotly_chart(fig2, use_container_width=True)

        # ── Full Results Table ─────────────────────────────────────────────
        st.markdown("#### Full Results")
        df = pd.DataFrame([
            {
                "#":            i + 1,
                "Question":     r["question"],
                "Score":        f"{r['faithfulness_score']:.0%}",
                "Grounded":     r["faithfulness"].num_entailed,
                "Neutral":      r["faithfulness"].num_neutral,
                "Contradicted": r["faithfulness"].num_contradicted,
                "Verdict":      r["faithfulness"].label,
                "Refused":      "✅" if r["refused"] else "—",
            }
            for i, r in enumerate(history)
        ])
        st.dataframe(df, use_container_width=True, hide_index=True)

        # Download
        csv = df.to_csv(index=False)
        st.download_button(
            "⬇️ Download Results CSV",
            data=csv,
            file_name="truthrag_results.csv",
            mime="text/csv",
        )