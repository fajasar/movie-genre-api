import pickle
import re
import os
from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np

# Cargar modelo
with open("model.pkl", "rb") as f:
    bundle = pickle.load(f)

clf   = bundle['clf']
tfidf = bundle['tfidf']
mlb   = bundle['mlb']

# Stopwords inline (evita dependencia de NLTK en producción)
STOPWORDS = {
    'i','me','my','myself','we','our','ours','ourselves','you','your',
    'yours','yourself','yourselves','he','him','his','himself','she',
    'her','hers','herself','it','its','itself','they','them','their',
    'theirs','themselves','what','which','who','whom','this','that',
    'these','those','am','is','are','was','were','be','been','being',
    'have','has','had','having','do','does','did','doing','a','an',
    'the','and','but','if','or','because','as','until','while','of',
    'at','by','for','with','about','against','between','into','through',
    'during','before','after','above','below','to','from','up','down',
    'in','out','on','off','over','under','again','further','then',
    'once','here','there','when','where','why','how','all','both',
    'each','few','more','most','other','some','such','no','nor','not',
    'only','own','same','so','than','too','very','s','t','can','will',
    'just','don','should','now','d','ll','m','o','re','ve','y','ain',
    'aren','couldn','didn','doesn','hadn','hasn','haven','isn','ma',
    'mightn','mustn','needn','shan','shouldn','wasn','weren','won','wouldn'
}

def preprocess(text: str) -> str:
    text   = text.lower()
    text   = re.sub(r'[^a-z\s]', ' ', text)
    tokens = [t for t in text.split()
              if t not in STOPWORDS and len(t) > 2]
    return ' '.join(tokens)

app = FastAPI(
    title="Movie Genre Classifier",
    description="Predice géneros de películas a partir de la sinopsis",
    version="1.0.0"
)

class PlotInput(BaseModel):
    plot: str

class PredictionOutput(BaseModel):
    genres: dict
    top3: list

@app.get("/")
def root():
    return {"message": "Movie Genre Classifier API", "status": "ok"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictionOutput)
def predict(input: PlotInput):
    clean = preprocess(input.plot)
    X     = tfidf.transform([clean])
    probs = clf.predict_proba(X)[0]
    
    genres_dict = {
        genre: round(float(prob), 4)
        for genre, prob in zip(mlb.classes_, probs)
    }
    top3 = sorted(genres_dict.items(), key=lambda x: -x[1])[:3]
    top3 = [{"genre": g, "probability": p} for g, p in top3]
    
    return {"genres": genres_dict, "top3": top3}
