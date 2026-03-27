import os
import mlflow

from src.config import DATA_PATH, PROCESSED_DATA_PATH, MODEL_DIR, OUTPUT_DIR
from src.data_preprocessing import load_data, preprocess_data, save_processed_data
from src.visualization import (
    plot_churn_distribution,
    plot_tenure_vs_churn,
    plot_monthly_charges,
    plot_correlation_heatmap,
    plot_model_comparison,
)
from src.model import split_data, train_all_models, plot_roc_curves


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "figures"), exist_ok=True)

    mlflow.set_experiment("Telco-Churn-Experiments")

    with mlflow.start_run(run_name="main_pipeline"):
        # 1. Load data
        df = load_data(DATA_PATH)

        mlflow.log_param("raw_rows", df.shape[0])
        mlflow.log_param("raw_columns", df.shape[1])

        # 2. Visualizations before preprocessing
        plot_churn_distribution(df, save_path=os.path.join(OUTPUT_DIR, "figures", "churn_distribution.png"))
        plot_tenure_vs_churn(df, save_path=os.path.join(OUTPUT_DIR, "figures", "tenure_vs_churn.png"))
        plot_monthly_charges(df, save_path=os.path.join(OUTPUT_DIR, "figures", "monthly_charges_vs_churn.png"))
        plot_correlation_heatmap(df, save_path=os.path.join(OUTPUT_DIR, "figures", "correlation_heatmap.png"))

        # Log figures to MLflow
        mlflow.log_artifact(os.path.join(OUTPUT_DIR, "figures", "churn_distribution.png"), artifact_path="figures")
        mlflow.log_artifact(os.path.join(OUTPUT_DIR, "figures", "tenure_vs_churn.png"), artifact_path="figures")
        mlflow.log_artifact(os.path.join(OUTPUT_DIR, "figures", "monthly_charges_vs_churn.png"), artifact_path="figures")
        mlflow.log_artifact(os.path.join(OUTPUT_DIR, "figures", "correlation_heatmap.png"), artifact_path="figures")

        # 3. Preprocess
        X, y, processed_df = preprocess_data(df)

        mlflow.log_param("features_after_preprocessing", X.shape[1])

        # Save processed dataset
        save_processed_data(processed_df, PROCESSED_DATA_PATH)
        mlflow.log_artifact(PROCESSED_DATA_PATH, artifact_path="processed_data")

        # 4. Split
        X_train, X_test, y_train, y_test = split_data(X, y)

        # 5. Train + evaluate
        results = train_all_models(X_train, X_test, y_train, y_test, output_dir=OUTPUT_DIR)

        # 6. ROC Curve
        plot_roc_curves(results, X_test, y_test, save_path=os.path.join(OUTPUT_DIR, "figures", "roc_curves.png"))
        mlflow.log_artifact(os.path.join(OUTPUT_DIR, "figures", "roc_curves.png"), artifact_path="figures")

        # 7. Model comparison plot
        plot_model_comparison(results, save_path=os.path.join(OUTPUT_DIR, "figures", "model_comparison.png"))
        mlflow.log_artifact(os.path.join(OUTPUT_DIR, "figures", "model_comparison.png"), artifact_path="figures")

        print("\nPipeline completed successfully.")
        print(f"Processed data saved to: {PROCESSED_DATA_PATH}")
        print(f"Best model saved to: {os.path.join(MODEL_DIR, 'best_model.pkl')}")
        print(f"Figures saved to: {os.path.join(OUTPUT_DIR, 'figures')}")


if __name__ == "__main__":
    main()