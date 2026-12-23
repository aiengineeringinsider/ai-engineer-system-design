from opentelemetry import trace

tracer = trace.get_tracer("rag-api")

def answer(question: str, retrieve, generate, model: str) -> str:
    with tracer.start_as_current_span("answer") as root:
        root.set_attribute("app.prompt_version", "answer-v7")
        with tracer.start_as_current_span("retrieve") as span:
            docs = retrieve(question)
            span.set_attribute("app.doc_ids", [d["id"] for d in docs])
            span.set_attribute("app.top_score", max((d["score"] for d in docs), default=0))
        with tracer.start_as_current_span(f"chat {model}") as span:
            span.set_attribute("gen_ai.operation.name", "chat")
            span.set_attribute("gen_ai.request.model", model)
            text, tokens_in, tokens_out = generate(question, docs)
            span.set_attribute("gen_ai.usage.input_tokens", tokens_in)
            span.set_attribute("gen_ai.usage.output_tokens", tokens_out)
        return text
