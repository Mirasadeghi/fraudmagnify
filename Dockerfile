FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY model.py train.py api.py dashboard.py pyproject.toml ./
COPY .streamlit ./.streamlit
COPY tests ./tests

EXPOSE 8003 8503

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8003"]
