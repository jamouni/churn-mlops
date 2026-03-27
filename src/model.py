import os
import joblib
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    auc,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import MODEL_DIR


def split_data(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def evaluate_model(model, X_test, y_test, model_name, output_dir=None):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    print(f"\nEvaluation for {model_name}")
    print(classification_report(y_test, y_pred))

    roc_auc = None
    if y_proba is not None:
        roc_auc = roc_auc_score(y_test, y_proba)
        print("ROC AUC Score:", roc_auc)

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    if output_dir:
        figures_dir = os.path.join(output_dir, "figures")
        os.makedirs(figures_dir, exist_ok=True)
        cm_path = os.path.join(figures_dir, f"{model_name.lower()}_confusion_matrix.png")
        plt.savefig(cm_path, bbox_inches="tight")
    plt.close()

    return {
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
    }


def plot_feature_importance(model, feature_names, model_name, output_dir=None):
    if not hasattr(model, "feature_importances_"):
        return None

    importances = model.feature_importances_

    plt.figure(figsize=(10, 8))
    sorted_idx = importances.argsort()
    plt.barh(range(len(sorted_idx)), importances[sorted_idx])
    plt.yticks(range(len(sorted_idx)), [feature_names[i] for i in sorted_idx], fontsize=8)
    plt.title(f"{model_name} Feature Importance")
    plt.tight_layout()

    save_path = None
    if output_dir:
        figures_dir = os.path.join(output_dir, "figures")
        os.makedirs(figures_dir, exist_ok=True)
        save_path = os.path.join(figures_dir, f"{model_name.lower()}_feature_importance.png")
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()

    return save_path


def train_all_models(X_train, X_test, y_train, y_test, output_dir=None):
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(probability=True, random_state=42),
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42),
    }

    os.makedirs(MODEL_DIR, exist_ok=True)

    best_model = None
    best_model_name = None
    best_score = 0.0
    results = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba) if y_proba is not None else None

        eval_info = evaluate_model(model, X_test, y_test, name, output_dir=output_dir)
        fi_path = plot_feature_importance(model, X_train.columns, name, output_dir=output_dir)

        with mlflow.start_run(nested=True, run_name=name):
            mlflow.log_param("model_name", name)
            mlflow.log_metric("accuracy", acc)
            mlflow.log_metric("f1_score", f1)
            mlflow.log_metric("precision", prec)
            mlflow.log_metric("recall", rec)

            if roc_auc is not None:
                mlflow.log_metric("roc_auc", roc_auc)

            mlflow.sklearn.log_model(model, artifact_path=f"{name}_model")

            if output_dir:
                cm_path = os.path.join(output_dir, "figures", f"{name.lower()}_confusion_matrix.png")
                if os.path.exists(cm_path):
                    mlflow.log_artifact(cm_path, artifact_path=f"{name}_figures")

                if fi_path and os.path.exists(fi_path):
                    mlflow.log_artifact(fi_path, artifact_path=f"{name}_figures")

        results[name] = {
            "model": model,
            "accuracy": acc,
            "f1_score": f1,
            "precision": prec,
            "recall": rec,
            "roc_auc": roc_auc,
            "eval_info": eval_info,
        }

        # Choose best model by F1-score
        if f1 > best_score:
            best_score = f1
            best_model = model
            best_model_name = name

    # Save best model
    best_model_path = os.path.join(MODEL_DIR, "best_model.pkl")
    joblib.dump(best_model, best_model_path)

    print(f"\nBest model: {best_model_name} with F1-score: {best_score:.4f}")

    mlflow.log_param("best_model_name", best_model_name)
    mlflow.log_metric("best_model_f1_score", best_score)
    mlflow.sklearn.log_model(best_model, artifact_path="best_model")
    mlflow.log_artifact(best_model_path, artifact_path="saved_models")

    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    columns_path = os.path.join(MODEL_DIR, "columns.pkl")

    if os.path.exists(scaler_path):
        mlflow.log_artifact(scaler_path, artifact_path="saved_models")
    if os.path.exists(columns_path):
        mlflow.log_artifact(columns_path, artifact_path="saved_models")

    return results


def plot_roc_curves(results, X_test, y_test, save_path=None):
    plt.figure(figsize=(10, 8))

    for name, info in results.items():
        model = info["model"]

        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_proba = model.decision_function(X_test)
        else:
            continue

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.2f})")

    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.title("ROC Curve Comparison of Models")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()