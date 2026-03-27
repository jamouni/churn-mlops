import os
import matplotlib.pyplot as plt
import seaborn as sns


def _finalize_plot(save_path=None):
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_churn_distribution(df, save_path=None):
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="Churn")
    plt.title("Churn Distribution")
    _finalize_plot(save_path)


def plot_tenure_vs_churn(df, save_path=None):
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x="tenure", hue="Churn", multiple="stack", bins=30)
    plt.title("Customer Tenure vs Churn")
    _finalize_plot(save_path)


def plot_monthly_charges(df, save_path=None):
    plt.figure(figsize=(8, 5))
    sns.boxplot(x="Churn", y="MonthlyCharges", data=df)
    plt.title("Monthly Charges by Churn Status")
    _finalize_plot(save_path)


def plot_correlation_heatmap(df, save_path=None):
    numerical_cols = df.select_dtypes(include=["int64", "float64", "uint8", "bool"]).columns

    plt.figure(figsize=(12, 8))
    sns.heatmap(df[numerical_cols].corr(), annot=False, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    _finalize_plot(save_path)


def plot_model_comparison(results, save_path=None):
    model_names = list(results.keys())
    accuracies = [results[name]["accuracy"] for name in model_names]
    f1_scores = [results[name]["f1_score"] for name in model_names]

    x = range(len(model_names))
    width = 0.35

    plt.figure(figsize=(10, 6))
    plt.bar([i - width / 2 for i in x], accuracies, width=width, label="Accuracy")
    plt.bar([i + width / 2 for i in x], f1_scores, width=width, label="F1-score")

    plt.xticks(list(x), model_names, rotation=20)
    plt.ylabel("Score")
    plt.title("Model Comparison")
    plt.legend()
    _finalize_plot(save_path)