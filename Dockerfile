FROM python:3.12-slim

WORKDIR /srv

# CPU-only torch index keeps the image several GB smaller than the
# default CUDA build — this service never needs a GPU.
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt

# Bake the embedding model into the image so containers start instantly
# and run without network access to the HF Hub.
RUN python -c "from sentence_transformers import SentenceTransformer; \
    SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY app ./app
COPY frontend ./frontend
COPY eval ./eval

# SQLite index lives here; mount a volume to persist across containers.
RUN mkdir -p data
VOLUME /srv/data

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
