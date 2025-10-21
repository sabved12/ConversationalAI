# Conversational AI for Customer Support (T5-based LLM)

## Features
- Intent clustering using MiniBatchKMeans
- Rare intent augmentation using T5 paraphrasing
- Fine-tuned T5 model for e-commerce & finance dialogues
- FastAPI backend for serving multi-turn conversations
- Dockerized deployment

## How to Run Locally

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Train the model (optional demo):
```bash
python src/train_model.py
```

3. Run the FastAPI server:
```bash
uvicorn src.app:app --reload
```

4. Test endpoint:
```bash
curl -X POST "http://127.0.0.1:8000/chat" -H "Content-Type: application/json" -d '{"input":"How do I reset my password?"}'
```

## Docker Deployment

```bash
docker build -t t5-chatbot .
docker run -p 8000:8000 t5-chatbot
```