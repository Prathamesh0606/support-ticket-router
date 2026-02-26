import os

import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, classification_report

load_dotenv()

from agent import build_graph


def evaluate_accuracy():
    """
    Evaluates the accuracy, precision, and recall of the Gemini classifier node.
    Stores results in an 'output' directory, alongside a visual graph PNG.
    """
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)

    print("Loading data.csv...")
    if not os.path.exists("data.csv"):
        print("Error: data.csv not found.")
        return

    df = pd.read_csv("data.csv")
    app = build_graph()

    results = []
    actual_labels = []
    predicted_labels = []

    total = len(df)
    print(f"\nStarting evaluation of {total} tickets...\n")

    for index, row in df.iterrows():
        ticket_id = str(row['ticket_id'])
        message = row['message']
        actual_category = row['actual_category']

        initial_state = {
            "ticket_id": ticket_id,
            "message": message,
            "category": "",
            "response": ""
        }

        config = {"configurable": {"thread_id": f"eval_{ticket_id}"}}

        try:
            # We invoke the graph. It will pause at 'human_review' breakpoint.
            # The classifier has already run by this point.
            result = app.invoke(initial_state, config=config)

            predicted_category = result.get('category', 'UNKNOWN')

            # Collect data for metrics
            actual_labels.append(actual_category)
            predicted_labels.append(predicted_category)

            # Store full result for CSV
            results.append({
                "ticket_id": ticket_id,
                "message": message,
                "actual_category": actual_category,
                "predicted_category": predicted_category,
                "is_correct": actual_category == predicted_category
            })

            print(f"ID: {ticket_id} | Actual: {actual_category:<10} | Predicted: {predicted_category:<10} | {'✅ MATCH' if actual_category == predicted_category else '❌ FAIL'}")

        except Exception as e:
            print(f"ID: {ticket_id} | Error during evaluation: {e}")

    # 1. Save results to CSV
    csv_path = os.path.join(output_dir, "evaluation_results.csv")
    results_df = pd.DataFrame(results)
    results_df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")

    # 2. Calculate and Show Metrics
    print("\n" + "="*60)
    print("DETAILED PERFORMANCE METRICS")
    print("="*60)

    # Filter out 'UNKNOWN' if any failed significantly
    valid_indices = [i for i, label in enumerate(predicted_labels) if label != 'UNKNOWN']
    y_true = [actual_labels[i] for i in valid_indices]
    y_pred = [predicted_labels[i] for i in valid_indices]

    if not y_true:
        print("No valid predictions to evaluate.")
        return

    acc = accuracy_score(y_true, y_pred)
    print(f"Overall Accuracy: {acc*100:.2f}%")

    print("\nClassification Report (Precision & Recall per Category):")
    # This automatically calculates Precision, Recall, and F1-score for each class
    report = classification_report(y_true, y_pred)
    print(report)
    print("="*60)

if __name__ == "__main__":
    evaluate_accuracy()
