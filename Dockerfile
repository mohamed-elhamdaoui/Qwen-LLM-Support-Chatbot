FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VLLM_BASE_URL=http://host.docker.internal:8000/v1 \
    VLLM_MODEL=support-bot \
    VLLM_API_KEY=not-needed

COPY requirements/app.txt requirements/app.txt
RUN pip install --no-cache-dir -r requirements/app.txt

COPY configs/generation.json configs/generation.json
COPY app/streamlit_app.py app/streamlit_app.py

EXPOSE 8501

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
