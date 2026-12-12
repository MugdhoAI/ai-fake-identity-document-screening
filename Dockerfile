FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Optional AI packages (insightface, torch, transformers, easyocr):
# COPY requirements-ai.txt .
# RUN pip install --no-cache-dir -r requirements-ai.txt
COPY . .
RUN mkdir -p uploads results reports
EXPOSE 8000
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
