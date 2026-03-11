"""
Research Workbench - AI-Powered RAG with Local Embeddings
Complete refactor with modular tab-based interface.
4 Tabs: Assistant (Chat), Documents (Upload), Notes (Research), Stats (Usage).
Strictly uses 384-dimensional HuggingFace embeddings (no Gemini embedding).
"""

import streamlit as st
import tempfile
import os
from document_loader import load_pdf_document, chunk_documents
from vector_store import initialize_embeddings, get_or_create_vector_store, retrieve_similar_documents
from generator import generate_answer
from database import save_note, load_all_notes, save_document, load_all_documents
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def main():
    """Main application entry point with 4-tab modular interface."""
    
    st.set_page_config(
        page_title="🔬 Research Workbench",
        page_icon="📚",
        layout="wide"
    )

    # Custom CSS
    st.markdown("""
    <style>
    .chat-message {
        border-radius: 10px;
        padding: 10px;
        margin: 5px 0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    .chat-message.user {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    .chat-message.assistant {
        background-color: #f3e5f5;
        border-left: 4px solid #9c27b0;
    }
    </style>
    """, unsafe_allow_html=True)

    st.title("🔬 Research Workbench")
    st.markdown("Modular AI-powered document analysis with local 384-dimensional embeddings.")

    # Initialize session state
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "total_tokens" not in st.session_state:
        st.session_state.total_tokens = 0
    if "total_cost_thb" not in st.session_state:
        st.session_state.total_cost_thb = 0.0
    # Value Proxy pattern for input fields
    if "note_title_val" not in st.session_state:
        st.session_state.note_title_val = ""
    if "note_content_val" not in st.session_state:
        st.session_state.note_content_val = ""

    # Initialize embeddings (cached)
    embeddings = initialize_embeddings()

    # Modular Tab-Based Interface
    tab_chat, tab_docs, tab_notes, tab_stats = st.tabs(
        ["💬 Assistant", "📄 Documents", "📝 Notes", "📊 Stats"]
    )

    # ============================================================================
    # TAB 1: ASSISTANT (Chat Interface)
    # ============================================================================
    with tab_chat:
        st.header("🤖 AI Research Assistant")

        if st.session_state.vector_store is not None:
            # Display chat history
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.write(message["content"])
                    if message["role"] == "assistant":
                        if "tokens" in message:
                            st.caption(
                                f"⏱️ {message['tokens']} tokens | ฿{message['cost_thb']:.4f}"
                            )
                        if "sources" in message:
                            with st.expander("📚 Source References"):
                                for i, doc in enumerate(message["sources"], 1):
                                    st.markdown(f"**Source {i}:**")
                                    preview = (
                                        doc.page_content[:300] + "..."
                                        if len(doc.page_content) > 300
                                        else doc.page_content
                                    )
                                    st.text(preview)

            # Chat input
            if prompt := st.chat_input(
                "Ask about your documents...", key="chat_input_main_v1"
            ):
                st.session_state.messages.append({"role": "user", "content": prompt})

                with st.chat_message("user"):
                    st.write(prompt)

                with st.chat_message("assistant"):
                    with st.spinner("Analyzing..."):
                        try:
                            chat_history = st.session_state.messages[:-1]
                            retrieved_docs = retrieve_similar_documents(
                                st.session_state.vector_store, prompt, k=3
                            )
                            answer, input_tokens, output_tokens = generate_answer(
                                prompt, retrieved_docs, chat_history
                            )

                            total_tokens_turn = input_tokens + output_tokens
                            cost_usd = (total_tokens_turn / 1_000_000) * 0.4
                            cost_thb = cost_usd * 35

                            st.session_state.total_tokens += total_tokens_turn
                            st.session_state.total_cost_thb += cost_thb

                            st.write(answer)
                            st.caption(
                                f"⏱️ {total_tokens_turn} tokens | ฿{cost_thb:.4f}"
                            )

                            st.session_state.messages.append(
                                {
                                    "role": "assistant",
                                    "content": answer,
                                    "sources": retrieved_docs,
                                    "tokens": total_tokens_turn,
                                    "cost_thb": cost_thb,
                                }
                            )

                        except Exception as e:
                            error_msg = f"❌ Error: {str(e)}"
                            st.error(error_msg)
                            st.session_state.messages.append(
                                {"role": "assistant", "content": error_msg}
                            )
        else:
            st.info(
                "📄 No documents loaded yet. Upload PDFs in the **Documents** tab to begin."
            )

    # ============================================================================
    # TAB 2: DOCUMENTS (Multi-File Uploader with 50MB Limit)
    # ============================================================================
    with tab_docs:
        st.header("📄 Document Management")

        st.subheader("Upload PDFs")
        uploaded_files = st.file_uploader(
            "Select one or more PDFs (max 50MB total)",
            type="pdf",
            accept_multiple_files=True,
            key="doc_vault_v2",
        )

        if uploaded_files:
            # Calculate total size
            total_size = sum(f.size for f in uploaded_files)
            total_size_mb = total_size / (1024 * 1024)

            st.write(f"📊 Files selected: {len(uploaded_files)}")
            st.write(f"📏 Total size: {total_size_mb:.2f} MB / 50 MB")

            if total_size > 50 * 1024 * 1024:
                st.error("❌ Total limit (50MB) exceeded")
            else:
                if st.button(
                    "🔄 Process Documents", type="primary", key="process_doc_btn_v2"
                ):
                    with st.spinner("Processing documents..."):
                        try:
                            for uploaded_file in uploaded_files:
                                st.write(f"⏳ Processing: {uploaded_file.name}")

                                # Save metadata to SQLite
                                doc_id = save_document(
                                    uploaded_file.name, uploaded_file.size
                                )

                                # Write temp file
                                with tempfile.NamedTemporaryFile(
                                    delete=False, suffix=".pdf"
                                ) as tmp_file:
                                    tmp_file.write(uploaded_file.getvalue())
                                    pdf_path = tmp_file.name

                                try:
                                    # Load and chunk
                                    documents = load_pdf_document(pdf_path)
                                    chunked_documents = chunk_documents(
                                        documents, chunk_size=1000, chunk_overlap=200
                                    )

                                    # Get or create vector store and append
                                    vector_store = get_or_create_vector_store(
                                        db_path="./temp_chroma_db",
                                        chunked_documents=chunked_documents,
                                        embeddings=embeddings,
                                    )
                                    st.session_state.vector_store = vector_store

                                finally:
                                    os.unlink(pdf_path)

                                st.write(f"✅ {uploaded_file.name} processed!")

                            st.success("✅ All documents processed successfully!")
                            # Reset chat for new context
                            st.session_state.messages = []
                            st.session_state.total_tokens = 0
                            st.session_state.total_cost_thb = 0.0
                            st.rerun()

                        except Exception as e:
                            st.error(f"❌ Error: {str(e)}")

        st.divider()

        st.subheader("📂 Processed Documents")
        docs = load_all_documents()
        if docs:
            for doc in docs:
                size_kb = doc["size"] / 1024
                st.write(f"- {doc['filename']} ({size_kb:.1f} KB) - {doc['timestamp']}")
        else:
            st.info("No documents processed yet.")

        if st.button("🗑️ Clear Chat History", type="secondary", key="clear_chat_btn_v2"):
            st.session_state.messages = []
            st.session_state.total_tokens = 0
            st.session_state.total_cost_thb = 0.0
            st.rerun()

    # ============================================================================
    # TAB 3: NOTES (Research Notes Editor)
    # ============================================================================
    with tab_notes:
        st.header("📝 Research Notes")

        col_editor, col_save = st.columns([3, 1])

        with col_editor:
            note_title_input = st.text_input(
                "Note Title",
                value=st.session_state.note_title_val,
                placeholder="Enter research note title...",
                key="note_title_input_v2",
            )

            note_content_input = st.text_area(
                "Note Content",
                value=st.session_state.note_content_val,
                placeholder="Write your research notes here...",
                height=350,
                key="note_content_input_v2",
            )

        with col_save:
            st.write("")  # Spacing
            st.write("")  # Spacing
            save_clicked = st.button(
                "💾 Save Note", type="primary", key="save_note_btn_v2", use_container_width=True
            )

        # Handle save button
        if save_clicked:
            if note_title_input.strip() and note_content_input.strip():
                # Save to database
                note_id = save_note(note_title_input, note_content_input)

                # Initialize vector store if needed
                if st.session_state.vector_store is None:
                    st.session_state.vector_store = get_or_create_vector_store(
                        db_path="./notes_chroma_db",
                        chunked_documents=[],
                        embeddings=embeddings,
                    )

                # Create and chunk document
                doc = Document(
                    page_content=note_content_input,
                    metadata={
                        "title": note_title_input,
                        "source": "research_note",
                        "note_id": note_id,
                    },
                )

                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
                )
                chunks = text_splitter.split_documents([doc])

                # Add to vector store
                st.session_state.vector_store.add_documents(chunks)

                st.success(f"✅ Note saved and embedded! (ID: {note_id})")
                st.balloons()

                # Clear inputs using Value Proxy pattern and rerun
                st.session_state.note_title_val = ""
                st.session_state.note_content_val = ""
                st.rerun()
            else:
                st.warning("⚠️ Please enter both title and content.")

        st.divider()

        st.subheader("📖 Research Notes Gallery")
        notes = load_all_notes()
        if notes:
            for note in notes:
                with st.expander(f"📝 {note['title']} (ID: {note['id']})"):
                    st.caption(f"Saved: {note['timestamp']}")
                    st.text_area(
                        "Content",
                        value=note["content"],
                        height=150,
                        disabled=True,
                        key=f"note_view_v2_{note['id']}",
                    )
        else:
            st.info("No research notes yet.")

    # ============================================================================
    # TAB 4: STATS (Usage Statistics)
    # ============================================================================
    with tab_stats:
        st.header("📊 Session Usage Statistics")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Total Tokens",
                f"{st.session_state.total_tokens:,}",
                delta="Cumulative",
            )

        with col2:
            st.metric(
                "Total Cost (THB)",
                f"฿{st.session_state.total_cost_thb:.4f}",
                delta="1 USD = 35 THB",
            )

        with col3:
            avg_cost = (
                (st.session_state.total_cost_thb / st.session_state.total_tokens * 1_000_000)
                if st.session_state.total_tokens > 0
                else 0
            )
            st.metric(
                "Avg Cost / 1M Tokens",
                f"฿{avg_cost:.6f}",
                delta="gemini-2.5-flash-lite",
            )

        st.divider()

        st.subheader("Cost Breakdown")

        if st.session_state.total_cost_thb > 0:
            cost_usd = st.session_state.total_cost_thb / 35
            st.info(f"**USD:** ${cost_usd:.6f}")
            st.info(f"**THB:** ฿{st.session_state.total_cost_thb:.4f}")
        else:
            st.info("No tokens used yet in this session.")

        st.divider()

        st.subheader("Pricing Information")
        st.markdown(
            """
        - **Model:** Gemini 2.5 Flash Lite
        - **Embeddings:** HuggingFace (384 dims, local)
        - **Rate:** $0.4 per 1,000,000 tokens
        - **Exchange:** 1 USD = 35 THB
        - **Effective Rate:** ฿14 per 1,000,000 tokens
        """
        )


if __name__ == "__main__":
    main()
