from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')

def score_resumes(jd_text, resume_texts):
    jd_embedding = model.encode([jd_text])
    resume_embeddings = model.encode(resume_texts)

    similarities = cosine_similarity(jd_embedding, resume_embeddings)[0]

    results = []
    for i, score in enumerate(similarities):
        results.append({
            'resume_index': i,
            'score': float(score)
        })

    results.sort(key=lambda x: x['score'], reverse=True)
    return results