"""
Main training script.

Coordinates data preparation, cross-validation, hyperparameter selection,
final model training, evaluation and model persistence.
"""

from src.validation import process_train_val_test_split
from src.cross_validation import cross_validate_model
from src.model_training import train_model
from src.model_evaluation import evaluate_model
from src.model_persistence import save_model, save_model_metrics


def main():

    # Load and prepare the datasets
    df_full_train, X_full_train, _, _, X_test, _, _, y_test = process_train_val_test_split()

    # Extract target labels for the complete 80% development dataset
    y_full_train = df_full_train["churn"].to_numpy()

    # Compare Logistic Regression configurations
    C_values = [0.01, 0.1, 1.0, 10.0]
    cv_results = {}

    for C in C_values:
        print(f"\nCross-validation with C={C}")

        scores = cross_validate_model(X_full_train, y_full_train, C=C)

        for fold, score in enumerate(scores, start=1):
            print(f"Fold {fold}: ROC-AUC = {score:.4f}")

        mean_auc = scores.mean()
        std_auc = scores.std()

        cv_results[C] = (mean_auc, std_auc)

        print(f"Mean ROC-AUC: {mean_auc:.4f}")
        print(f"Standard deviation: {std_auc:.4f}")

    # Select the best configuration based on mean ROC-AUC
    best_C = max(cv_results, key=lambda c: cv_results[c][0])

    print(f"\nBest C: {best_C}")
    print(f"Best mean ROC-AUC: {cv_results[best_C][0]:.4f}")

    # Train the final model using the complete 80% development dataset
    print("\nTraining final model...")

    final_model = train_model(X_full_train, y_full_train, C=best_C)

    # Evaluate the final model on the untouched 20% test dataset
    print("\nFinal test evaluation:")

    metrics = evaluate_model(final_model, X_test, y_test)

    for name, value in metrics.items():
        print(f"{name}:")
        print(value)

    # Save the complete fitted pipeline
    model_path = "artifacts/churn_prediction_pipeline.joblib"
    save_model(final_model, model_path)
    save_model_metrics(
        metrics,
        model_path=model_path,
        sample_count=len(y_test),
    )

    print("\nModel and held-out evaluation metrics saved successfully.")


if __name__ == "__main__":
    main()
