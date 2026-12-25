"""Gradio web app: enter four flower measurements, get the predicted Iris species."""
import math
from pathlib import Path

import gradio as gr
import joblib
import numpy as np

saved = joblib.load(Path(__file__).parent / "model.joblib")
model = saved["model"]

NAMES = ["Sepal length", "Sepal width", "Petal length", "Petal width"]


def predict(sepal_length, sepal_width, petal_length, petal_width):
    values = []
    # Check every input first, so bad input shows a message instead of crashing
    for name, text in zip(NAMES, [sepal_length, sepal_width, petal_length, petal_width]):
        if text is None or not text.strip():
            return f"⚠️ {name} is empty. Please type a number, for example 5.1"
        try:
            number = float(text)
        except ValueError:
            return f"⚠️ {name} must be a number. You typed: '{text}'"
        if not math.isfinite(number) or number <= 0:
            return f"⚠️ {name} must be a number greater than 0."
        if number > 30:
            return f"⚠️ {name} = {number} cm is not realistic for an Iris. Check the value."
        values.append(number)

    probabilities = model.predict_proba(np.array([values]))[0]
    best = int(np.argmax(probabilities))
    result = (
        f"Prediction: Iris {saved['class_names'][best]}\n"
        f"Model probability: {probabilities[best]:.1%}"
    )

    outside = [
        name
        for name, v, low, high in zip(NAMES, values, saved["min"], saved["max"])
        if v < low or v > high
    ]
    if outside:
        result += (
            f"\n\n⚠️ Outside the training range: {', '.join(outside)}. "
            "Do not trust this prediction."
        )
    return result


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Textbox(label="Sepal length (cm)", placeholder="e.g. 5.1"),
        gr.Textbox(label="Sepal width (cm)", placeholder="e.g. 3.5"),
        gr.Textbox(label="Petal length (cm)", placeholder="e.g. 1.4"),
        gr.Textbox(label="Petal width (cm)", placeholder="e.g. 0.2"),
    ],
    outputs=gr.Textbox(label="Result"),
    title="Iris Flower Classifier",
    description="Enter four measurements in centimetres. A learning demo only.",
    examples=[["5.1", "3.5", "1.4", "0.2"], ["6.0", "2.9", "4.5", "1.5"], ["6.9", "3.1", "5.8", "2.2"]],
    cache_examples=False,
)

if __name__ == "__main__":
    demo.launch()
