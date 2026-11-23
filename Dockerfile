# ShopAssist web app. Uses Groq's free API (Ollama isn't available inside the container).
#   docker build -t shopassist .
#   docker run -p 8000:8000 -e GROQ_API_KEY=... shopassist     -> http://localhost:8000
FROM python:3.12-slim

WORKDIR /app
COPY . .
# Editable install: the code finds knowledge/ and app/data/ relative to its own files,
# so it must run from /app rather than from site-packages.
RUN pip install --no-cache-dir -e .
# Download the embedding model at build time, so the first question isn't slow.
RUN python -c "from rag.knowledge import get_knowledge_base; get_knowledge_base()"

ENV SHOPASSIST_PROVIDER=groq
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
