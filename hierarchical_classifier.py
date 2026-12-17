"""Two-stage CatBoost classifier for malicious-vs-UPF prediction."""
import numpy as np


class HierarchicalUPFClassifier:
    """Malicious gate followed by a UPF classifier for non-malicious flows."""

    def __init__(self, binary_model, benign_model, threshold,
                 malicious_class_id, benign_class_ids, n_classes):
        self.binary_model = binary_model
        self.benign_model = benign_model
        self.threshold = float(threshold)
        self.malicious_class_id = int(malicious_class_id)
        self.benign_class_ids = [int(i) for i in benign_class_ids]
        self.n_classes = int(n_classes)

    def predict_proba(self, X):
        p_malicious = self.binary_model.predict_proba(X)[:, 1]
        p_benign_conditional = self.benign_model.predict_proba(X)
        out = np.zeros((len(X), self.n_classes), dtype=np.float64)
        out[:, self.malicious_class_id] = p_malicious
        for local_id, class_id in enumerate(self.benign_class_ids):
            out[:, class_id] = (1.0 - p_malicious) * p_benign_conditional[:, local_id]
        return out

    def predict(self, X):
        p_malicious = self.binary_model.predict_proba(X)[:, 1]
        local_benign = self.benign_model.predict(X).reshape(-1).astype(int)
        benign_global = np.asarray(self.benign_class_ids, dtype=int)[local_benign]
        pred = np.full(len(X), self.malicious_class_id, dtype=int)
        use_benign = p_malicious < self.threshold
        pred[use_benign] = benign_global[use_benign]
        return pred

    def confidence(self, X, predictions=None):
        probas = self.predict_proba(X)
        predictions = self.predict(X) if predictions is None else np.asarray(predictions)
        return probas[np.arange(len(probas)), predictions]
