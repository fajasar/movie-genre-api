# Movie Genre Classifier API

API REST para clasificación de géneros de películas usando TF-IDF + Logistic Regression.

## Endpoint principal

**POST /predict**
```json
{
  "plot": "A detective investigates a mysterious murder in a small town"
}
```

**Respuesta:**
```json
{
  "genres": {"Action": 0.12, "Comedy": 0.05, ...},
  "top3": [
    {"genre": "Mystery", "probability": 0.78},
    {"genre": "Thriller", "probability": 0.65},
    {"genre": "Crime", "probability": 0.54}
  ]
}
```
