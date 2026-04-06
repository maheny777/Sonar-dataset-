# Le groupe de personne pour creer une projet :
-440H-TOL Maheny erefo josaia
-451H-TOL Mitovimana Emmanoel
-444H-TOL Manantena Faustin
-448 MIHARISOA Clarisette Louiyah 
-479 RAZAFIARISOA Eddienne Lorizia

# Sonar — Classification Mines vs Rochers

Classification de signaux sonar pour distinguer mines métalliques et roches.
Dataset : Gorman & Sejnowski (1988) — 208 échantillons · 60 features.

## Structure du projet

```
sonar_project/
├── README.md
├── requirements.txt
├── sonar_classification.py     ← script Python complet
├── sonar_classification.ipynb  ← notebook Jupyter (7 étapes)
├── realtime.py  ←  interface Streamlit (temps réel)
├── data/
│   ├── sonar_all-data.csv      ← dataset principal (208 × 61)
│   └── sonar_names.txt         ← description du dataset
└── sonar_outputs/              ← généré à l'exécution
    ├── 01_eda.png
    ├── 02_evaluation.png
    ├── 03_gridsearch.png
    ├── sonar_svm_model.pkl
    ├── sonar_scaler.pkl
    └── sonar_label_encoder.pkl
```

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

### Script Python
```bash
python sonar_classification.py
```

### Notebook Jupyter
```bash
jupyter notebook sonar_classification.ipynb
```
### Lancer ton interface
```bash
streamlit run realtime.py
```
   
### Prédiction sur un nouveau signal
```python
from sonar_classification import predict_signal
result = predict_signal([0.02, 0.037, ...])  # 60 valeurs
print(result)  # {'label': 'M', 'probability_mine': 91.2, 'probability_rock': 8.8}
```

## Résultats

| Modèle | Accuracy test |
|--------|--------------|
| Logistic Regression | 83.3% |
| KNN (k=5) | 69.0% |
| SVM (RBF) | 85.7% |
| Random Forest | 85.7% |
| MLP Neural Net | 64.3% |
| **SVM optimisé (GridSearchCV)** | **88.1%** |

Référence Gorman & Sejnowski (1988) : 84.7%
