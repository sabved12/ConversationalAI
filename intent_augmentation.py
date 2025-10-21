from sklearn.cluster import MiniBatchKMeans
from sentence_transformers import SentenceTransformer
from transformers import pipeline

queries = [
    "reset password", "forgot password",
    "change my billing info", "how to upgrade?",
]

embed_model = SentenceTransformer('paraphrase-MiniLM-L6-v2')
embeddings = embed_model.encode(queries, batch_size=8, convert_to_numpy=True)

kmeans = MiniBatchKMeans(n_clusters=2, batch_size=4, random_state=42)
clusters = kmeans.fit_predict(embeddings)

paraphraser = pipeline("text2text-generation", model="t5-small")
rare_query = "how to upgrade?"
augmented = paraphraser(rare_query, max_length=50, num_return_sequences=3)

print(f"Clustered Intents: {clusters}")
print(f"Augmented Queries: {[item['generated_text'] for item in augmented]}")