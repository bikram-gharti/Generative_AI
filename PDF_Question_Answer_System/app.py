import streamlit as st
from main import (
    process_pdf_and_setup,
    answer_question,
    extract_text_from_pdf,
    chunk_text,
    create_vector_db
)

st.set_page_config(page_title="PDF AI", layout="wide")

if "pdf_names" not in st.session_state:
    st.session_state.pdf_names = []

if "pdf_loaded" not in st.session_state:
    st.session_state.pdf_loaded = False

if "ready" not in st.session_state:
    st.session_state.ready = False

if "chat" not in st.session_state:
    st.session_state.chat = []

st.title("📄 PDF AI Assistant")
st.markdown("""
### Chat with your PDF using AI

Upload a PDF, ask questions, and get accurate answers with source references.
""")

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("Upload PDF")

    files = st.file_uploader(
    "Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

    if files:

        if st.button("Process PDFs"):

            all_text = ""

            for file in files:
                path = f"temp_{file.name}"

                with open(path, "wb") as f:
                    f.write(file.read())

                text = extract_text_from_pdf(path)
                all_text += text + "\n"

                st.session_state.pdf_names.append(file.name)

            chunks = chunk_text(all_text)
            create_vector_db(chunks)

            st.session_state.ready = True
            st.session_state.pdf_loaded = True

            st.success("All PDFs processed successfully!")

    st.markdown("---")
    if st.session_state.pdf_names:
        st.markdown("### 📄 Uploaded PDFs")

        for name in st.session_state.pdf_names:
            st.write("📌", name)

    st.subheader("📊 Session Stats")

    st.metric(
        "Questions Asked",
        len([
            msg for msg in st.session_state.chat
            if msg["role"] == "user"
        ])
    )

    if "chat" not in st.session_state:
        st.session_state.chat = []

    if "last_sources" not in st.session_state:
        st.session_state.last_sources = []

    if st.button("Clear Chat"):
        st.session_state.chat = []
        st.session_state.last_sources = []
        st.rerun()

    st.markdown("---")
    st.subheader("💬 Chat History") 
    chat_container = st.container(height=400)
    with chat_container:

        if not st.session_state.chat:
            st.info("No chat yet")

        for i, msg in enumerate(st.session_state.chat):

            if msg["role"] == "user":
                st.markdown(f"🧑 **You:** {msg['content']}")

            else:
                st.markdown(f"🤖 **AI:** {msg['content'][:120]}...")

# ---------------- MAIN ----------------

if not st.session_state.ready:
    st.info("Upload and process a PDF first")

else:

    # Show previous chat history first
    for message in st.session_state.chat:
        with st.chat_message(message["role"]):

            if message["role"] == "assistant":
                st.markdown(message["content"])

            else:
                st.markdown(f"**{message['content']}**")

    # Chat input
    question = st.chat_input("Ask something about your PDF...")

    if question:

        # Save user message
        st.session_state.chat.append({
            "role": "user",
            "content": question
        })

        # Show user message immediately
        with st.chat_message("user"):
            st.markdown(question)

        # Generate answer
        with st.spinner("🤖 Analyzing document..."):
            result = answer_question(question)

        answer = result["answer"]

        # Save assistant response
        st.session_state.chat.append({
            "role": "assistant",
            "content": answer
        })

        # Save sources
        st.session_state.last_sources = result.get("sources", [])

        # Show assistant response immediately
        with st.chat_message("assistant"):
            st.markdown(answer)

        # Show sources
        if st.session_state.last_sources:
            with st.expander("📚 Sources Used"):
                for src in st.session_state.last_sources:
                    st.badge(src)

        st.rerun()