# 1. Start from a lightweight Python 3.11 image
FROM python:3.11-slim

# 2. Set the working folder inside the container
WORKDIR /app

# 3. Copy requirements first (lets Docker cache installs on future rebuilds)
COPY requirements.txt .

# 4. Install dependencies (CPU-only PyTorch + FastAPI + Transformers + slowapi)
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy your API code and model wrapper into the container
COPY app/ ./app/
COPY src/ ./src/

# 6. Pre-download the FinBERT model into the image so startup is fast
RUN python -c "from transformers import AutoTokenizer, AutoModelForSequenceClassification; AutoTokenizer.from_pretrained('ProsusAI/finbert'); AutoModelForSequenceClassification.from_pretrained('ProsusAI/finbert')"

# 7. Expose port 8000 (standard for FastAPI)
EXPOSE 8000

# 8. Start the FastAPI server using Uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]