# Financial News Sentiment API

Reads a financial headline and says if it is positive, negative, or neutral.

**Live demo:** https://financial-news-sentiment-api-735129819075.us-east1.run.app/docs

## Built with
- FinBERT (ProsusAI/finbert)
- FastAPI
- Docker
- Google Cloud Run

## Endpoints
- `GET /health` checks that the app is running
- `POST /predict` returns the sentiment (limit: 20 requests per minute)

## Example
Request:
```json
{"text": "Company profits rose sharply this quarter"}
```

Result: `positive` with 93% confidence.

## Run it locally
```bash
docker build -t financial-sentiment-api .
docker run -p 8000:8000 financial-sentiment-api
```
Then open http://localhost:8000/docs