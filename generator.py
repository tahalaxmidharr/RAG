# generator.py

from langchain_ollama import ChatOllama


def create_llm(model_name, temperature=0.2):
    """
    Create the local Ollama language model.

    Args:
        model_name: Name of the Ollama model.
        temperature: Controls randomness of the response.

    Returns:
        ChatOllama instance.
    """

    if not model_name:
        raise ValueError("Model name cannot be empty.")

    return ChatOllama(
        model=model_name,
        temperature=temperature
    )


def generate_answer(llm, query, documents, prompt_template):
    """
    Generate an answer using the user's question and retrieved documents.

    Args:
        llm: ChatOllama language model.
        query: User's question.
        documents: Retrieved LangChain Document objects.
        prompt_template: Prompt template used to construct the request.

    Returns:
        Generated answer as a string.
    """

    if llm is None:
        raise ValueError("LLM cannot be None.")

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    if not documents:
        return "I could not find relevant information in the study material."

    # Combine retrieved chunks into context
    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    # Create the final prompt
    prompt = prompt_template.format(
        context=context,
        question=query
    )

    # Send prompt to the LLM
    response = llm.invoke(prompt)

    return response.content