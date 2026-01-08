"""
ML Pipeline: Data preprocessing, model training, and evaluation.

Demonstrates a complete ML pipeline workflow including:
- Data preprocessing and feature engineering
- Model training with hyperparameter configuration
- Model evaluation and metrics logging
- Model serialization for deployment
"""

import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SentimentPipeline:
    """End-to-end ML pipeline for sentiment classification."""

    def __init__(self, model_dir: str = "models"):
        self.model_dir = model_dir
        self.vectorizer = None
        self.model = None
        self.metrics = {}
        os.makedirs(model_dir, exist_ok=True)

    # =========================================================================
    # STEP 1: DATA PREPROCESSING
    # =========================================================================

    def preprocess_data(self, texts: list, labels: list = None) -> np.ndarray:
        """
        Preprocess text data using TF-IDF vectorization.

        Args:
            texts: List of text documents
            labels: Optional labels for training

        Returns:
            TF-IDF feature matrix
        """
        logger.info(f"Preprocessing {len(texts)} documents...")

        # Clean text
        cleaned_texts = [self._clean_text(text) for text in texts]

        if self.vectorizer is None:
            # Fit vectorizer during training
            self.vectorizer = TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                stop_words="english",
                min_df=2,
                max_df=0.95,
            )
            features = self.vectorizer.fit_transform(cleaned_texts)
            logger.info(f"Fitted vectorizer with {features.shape[1]} features")
        else:
            # Transform only during inference
            features = self.vectorizer.transform(cleaned_texts)

        return features

    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        text = text.lower().strip()
        # Remove special characters but keep spaces
        text = "".join(c if c.isalnum() or c.isspace() else " " for c in text)
        return " ".join(text.split())

    # =========================================================================
    # STEP 2: MODEL TRAINING
    # =========================================================================

    def train(
        self,
        texts: list,
        labels: list,
        test_size: float = 0.2,
        hyperparams: Dict[str, Any] = None,
    ) -> Dict[str, float]:
        """
        Train the sentiment classification model.

        Args:
            texts: Training text documents
            labels: Training labels (0=negative, 1=positive)
            test_size: Fraction of data for validation
            hyperparams: Model hyperparameters

        Returns:
            Dictionary of evaluation metrics
        """
        logger.info("Starting model training pipeline...")

        # Default hyperparameters
        params = {
            "C": 1.0,
            "max_iter": 1000,
            "solver": "lbfgs",
            "class_weight": "balanced",
        }
        if hyperparams:
            params.update(hyperparams)

        # Split data
        X_train_text, X_val_text, y_train, y_val = train_test_split(
            texts, labels, test_size=test_size, random_state=42, stratify=labels
        )

        logger.info(
            f"Training set: {len(X_train_text)}, Validation set: {len(X_val_text)}"
        )

        # Preprocess
        X_train = self.preprocess_data(X_train_text)
        X_val = self.vectorizer.transform([self._clean_text(t) for t in X_val_text])

        # Train model
        logger.info(f"Training LogisticRegression with params: {params}")
        self.model = LogisticRegression(**params)
        self.model.fit(X_train, y_train)

        # Evaluate
        self.metrics = self.evaluate(X_val, y_val)
        self.metrics["training_samples"] = len(X_train_text)
        self.metrics["validation_samples"] = len(X_val_text)
        self.metrics["hyperparameters"] = params
        self.metrics["timestamp"] = datetime.now().isoformat()

        logger.info(f"Training complete. Accuracy: {self.metrics['accuracy']:.4f}")

        return self.metrics

    # =========================================================================
    # STEP 3: MODEL EVALUATION
    # =========================================================================

    def evaluate(self, X_val: np.ndarray, y_val: list) -> Dict[str, float]:
        """
        Evaluate model performance with multiple metrics.

        Args:
            X_val: Validation feature matrix
            y_val: Validation labels

        Returns:
            Dictionary of metrics
        """
        y_pred = self.model.predict(X_val)

        metrics = {
            "accuracy": accuracy_score(y_val, y_pred),
            "precision": precision_score(y_val, y_pred, average="weighted"),
            "recall": recall_score(y_val, y_pred, average="weighted"),
            "f1_score": f1_score(y_val, y_pred, average="weighted"),
        }

        logger.info("Classification Report:")
        logger.info("\n" + classification_report(y_val, y_pred))

        return metrics

    # =========================================================================
    # STEP 4: MODEL DEPLOYMENT (SERIALIZATION)
    # =========================================================================

    def save_model(self, version: str = "v1") -> str:
        """
        Save model artifacts for deployment.

        Args:
            version: Model version string

        Returns:
            Path to saved model directory
        """
        model_path = os.path.join(self.model_dir, version)
        os.makedirs(model_path, exist_ok=True)

        # Save model
        joblib.dump(self.model, os.path.join(model_path, "model.joblib"))

        # Save vectorizer
        joblib.dump(self.vectorizer, os.path.join(model_path, "vectorizer.joblib"))

        # Save metrics and metadata
        metadata = {
            "version": version,
            "metrics": self.metrics,
            "vectorizer_features": (
                self.vectorizer.max_features if self.vectorizer else None
            ),
            "created_at": datetime.now().isoformat(),
        }
        with open(os.path.join(model_path, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Model saved to {model_path}")
        return model_path

    def load_model(self, version: str = "v1") -> None:
        """Load model artifacts from disk."""
        model_path = os.path.join(self.model_dir, version)

        self.model = joblib.load(os.path.join(model_path, "model.joblib"))
        self.vectorizer = joblib.load(os.path.join(model_path, "vectorizer.joblib"))

        with open(os.path.join(model_path, "metadata.json"), "r") as f:
            metadata = json.load(f)
            self.metrics = metadata.get("metrics", {})

        logger.info(f"Model loaded from {model_path}")

    # =========================================================================
    # INFERENCE
    # =========================================================================

    def predict(self, texts: list) -> list:
        """
        Make predictions on new text data.

        Args:
            texts: List of text documents

        Returns:
            List of predictions with probabilities
        """
        if self.model is None or self.vectorizer is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        cleaned = [self._clean_text(t) for t in texts]
        features = self.vectorizer.transform(cleaned)

        predictions = self.model.predict(features)
        probabilities = self.model.predict_proba(features)

        results = []
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            results.append(
                {
                    "text": texts[i][:100] + "..." if len(texts[i]) > 100 else texts[i],
                    "sentiment": "positive" if pred == 1 else "negative",
                    "confidence": float(max(prob)),
                }
            )

        return results


# =============================================================================
# SAMPLE DATA FOR DEMO
# =============================================================================


def get_sample_data() -> Tuple[list, list]:
    """Generate sample sentiment data for demo purposes."""
    positive_samples = [
        "This product is absolutely amazing! Best purchase ever.",
        "I love this app, it works perfectly and saves me so much time.",
        "Excellent customer service, they resolved my issue quickly.",
        "The quality exceeded my expectations. Highly recommend!",
        "Great experience from start to finish. Will buy again.",
        "This is exactly what I needed. Perfect solution!",
        "Outstanding performance and beautiful design.",
        "Very happy with this purchase. Worth every penny.",
        "The team was incredibly helpful and professional.",
        "Fantastic product, works even better than advertised.",
    ] * 10  # Replicate for more training data

    negative_samples = [
        "Terrible experience. The product broke after one day.",
        "Very disappointed with the quality. Not worth the price.",
        "Customer support was unhelpful and rude.",
        "This doesn't work as described. Waste of money.",
        "Poor quality materials, fell apart immediately.",
        "I regret this purchase. Don't buy this product.",
        "Horrible service, never shopping here again.",
        "The app crashes constantly. Very frustrating.",
        "Not as advertised, completely misleading description.",
        "Worst purchase I've ever made. Total disappointment.",
    ] * 10

    texts = positive_samples + negative_samples
    labels = [1] * len(positive_samples) + [0] * len(negative_samples)

    return texts, labels


if __name__ == "__main__":
    # Demo: Run the complete ML pipeline
    print("=" * 60)
    print("ML Pipeline Demo: Sentiment Classification")
    print("=" * 60)

    # Initialize pipeline
    pipeline = SentimentPipeline(model_dir="models")

    # Get sample data
    texts, labels = get_sample_data()
    print(f"\nLoaded {len(texts)} samples")

    # Train model
    metrics = pipeline.train(texts, labels, test_size=0.2)
    print(f"\nTraining Metrics:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1 Score:  {metrics['f1_score']:.4f}")

    # Save model for deployment
    model_path = pipeline.save_model(version="v1")
    print(f"\nModel saved to: {model_path}")

    # Test inference
    test_texts = [
        "This is the best thing I've ever bought!",
        "Completely broken and useless product.",
    ]

    print("\nTest Predictions:")
    predictions = pipeline.predict(test_texts)
    for pred in predictions:
        print(f"  '{pred['text']}' -> {pred['sentiment']} ({pred['confidence']:.2%})")
