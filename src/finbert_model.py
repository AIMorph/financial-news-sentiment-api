from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F

MODEL_NAME = "ProsusAI/finbert"

class FinBERTSentiment:
    def __init__(self, model_name: str = MODEL_NAME):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        self.labels = self.model.config.id2label  # {0: 'positive', 1: 'negative', 2: 'neutral'}

    def predict(self, text: str) -> dict:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1)[0]

        pred_idx = int(torch.argmax(probs).item())
        return {
            "label": self.labels[pred_idx],
            "confidence": round(float(probs[pred_idx].item()), 4),
            "scores": {
                self.labels[i]: round(float(probs[i].item()), 4)
                for i in range(len(probs))
            },
            "model": MODEL_NAME,
        }