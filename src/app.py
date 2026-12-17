import streamlit as st

from rag import generate_answer


st.set_page_config(
    page_title="Assistant RAG - Projets",
    page_icon="🔎",
    layout="wide",
)

st.title("Assistant RAG sur documents de projets")

st.write(
    "Pose une question sur les PDF et README ingérés. "
    "Le système récupère les passages pertinents puis génère une réponse contextualisée."
)

question = st.text_input(
    "Question",
    placeholder="Exemple : Quels projets montrent une expérience en machine learning ?",
)

if st.button("Répondre") and question.strip():
    with st.spinner("Recherche dans les documents et génération de la réponse..."):
        answer, documents = generate_answer(question.strip())

    st.subheader("Réponse")
    st.write(answer)

    st.subheader("Sources utilisées")

    for i, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "source inconnue")
        file_type = doc.metadata.get("file_type", "type inconnu")
        page = doc.metadata.get("page", None)

        if page is not None:
            title = f"Source {i} — {file_type} — {source} — page {page + 1}"
        else:
            title = f"Source {i} — {file_type} — {source}"

        with st.expander(title):
            st.write(doc.page_content)
