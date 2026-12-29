import re
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from Assistant import vector_store, rerank, rewrite_chain, answer_chain

FOLLOW_UP_WORDS = {"he", "she", "it", "they", "them", "that", "this",
                   "those", "his", "her", "its", "their"}

def make_search_query(query, history):
    words = set(re.findall(r"[a-z]+", query.lower()))
    is_follow_up = (words & FOLLOW_UP_WORDS
                    or query.lower().startswith(("and ", "what about", "how about")))
    if not history or not is_follow_up:
        return query
    rewritten = rewrite_chain.invoke(
        {"chat_history": history, "question": query}).strip()
    if len(rewritten) > 200 or "\n" in rewritten:  # it answered instead of rewriting
        return query
    return rewritten

st.title("Kaveri Demo Hospital Assistant")
st.caption("Demo project with a fictional hospital. Not medical advice. Emergency: call 112.")

if "messages" not in st.session_state:
    st.session_state.messages = []

st.chat_message("ai").write("Hello! Welcome to Kaveri Hospital. How can I help you today?")
for m in st.session_state.messages:
    st.chat_message(m.type).write(m.content)

query = st.chat_input("Ask about the hospital")
if query:
    history = st.session_state.messages[-10:]
    st.chat_message("human").write(query)
    if re.search(r"\b(last|previous) question\b", query.lower()):
        asked = [m.content for m in st.session_state.messages if m.type == "human"]
        answer = (f'Your last question was: "{asked[-1]}"' if asked
                    else "You haven't asked anything before this in the current chat.")
        st.chat_message("ai").write(answer)
        st.session_state.messages += [HumanMessage(query), AIMessage(answer)]
        st.stop()

    search_query = make_search_query(query, history)
    docs = rerank(search_query, vector_store.similarity_search(search_query, k=25))
    context = "\n\n".join(
        f"[page {d.metadata.get('page_number', 0)}]\n{d.page_content}" for d in docs)

    with st.chat_message("ai"):
        answer = st.write_stream(answer_chain.stream(
            {"context": context, "chat_history": history, "question": search_query}))
        with st.expander("Sources"):
            for d in docs:
                st.markdown(f"**Page {d.metadata.get('page_number', 0)}**")
                st.text(d.page_content)

    st.session_state.messages += [HumanMessage(query), AIMessage(answer)]