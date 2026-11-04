FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ORACLE_CHECKPOINT=/app/api/best.pt \
    PORT=7860

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir torch==2.8.0 torchvision==0.23.0 \
      --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir fastapi==0.115.12 uvicorn[standard]==0.34.0 \
      python-multipart==0.0.20 numpy Pillow

COPY oracle /app/oracle
COPY api /app/api

EXPOSE 7860
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "7860"]
