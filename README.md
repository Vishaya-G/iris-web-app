# Iris Flower Classifier Web App
**Live app:** https://iris-web-app-favsq5iomxibveafkvtbep.streamlit.app/

A small Streamlit web app that predicts the species of an Iris flower from four measurements.

## Run it
Needs Python 3.10 to 3.13.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

To retrain the model and see the metrics again: `python train.py`

## Screenshots
### Valid input
![Valid input](screenshots/valid)

### Invalid input
![Invalid input](screenshots/invalid)

## Model card

### Model
Logistic regression (scikit-learn), saved with joblib as `model.joblib`.

### Purpose
A learning demo of how to deploy a model. It predicts one of three species: setosa, versicolor or virginica.

### Intended users
Students and beginners learning machine learning.

### Data
The classic Iris dataset (Fisher, 1936), included in scikit-learn: 150 flowers, 50 per species, four measurements in cm. Split: 120 for training, 30 for testing (stratified, `random_state=42`).

### Metrics (30 test flowers)
Accuracy: **96.7%** (29 of 30 correct)

| Species | Precision | Recall | F1 |
|---|---|---|---|
| setosa | 1.00 | 1.00 | 1.00 |
| versicolor | 1.00 | 0.90 | 0.95 |
| virginica | 0.91 | 1.00 | 0.95 |

The one mistake was a versicolor predicted as virginica.

### Known limitations
1. **Very small dataset.** With only 30 test flowers, one mistake changes accuracy by about 3 points, so real performance is uncertain.
2. **Only three species.** Any other flower is still labelled as one of the three, possibly with high probability.
3. **Out-of-range values are unreliable.** The app warns about them but still gives an answer.
4. **Old, narrow data.** Flowers from other places or measured differently may give worse results.
5. **Versicolor and virginica overlap**, so they can be confused.

### Where it should NOT be used
- Real botanical research, conservation or commercial plant identification.
- Deciding whether any plant is safe to eat, touch or use as medicine.
- Any decision with health, legal or financial consequences.
