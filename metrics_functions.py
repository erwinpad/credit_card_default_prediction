from sklearn.metrics import make_scorer,roc_auc_score,roc_curve, accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_validate
import pandas as pd
import matplotlib.pyplot as plt

def metrics_on_training(y,y_pred):
        
        print(f"\nTraining Accuracy: {accuracy_score(y,y_pred):.3f}")
        print(f"Training Precision: {precision_score(y,y_pred):.3f}")
        print(f"Training Recall: {recall_score(y,y_pred,pos_label=1):.3f}")
        print(f"Training Specificity: {recall_score(y,y_pred,pos_label=0):.3f}")
        print(f"Training f1_score: {f1_score(y,y_pred):.3f}")

def metrics_on_testing(y,y_pred):
        
        print(f"\nTesting Accurracy: {accuracy_score(y,y_pred):.3f}")
        print(f"Testing Precision: {precision_score(y,y_pred):.3f}")
        print(f"Testing Recall: {recall_score(y,y_pred,pos_label=1):.3f}")
        print(f"Testing Specificity: {recall_score(y,y_pred,pos_label=0):.3f}")
        print(f"Testing f1_score: {f1_score(y,y_pred):.3f}")

def confusio_matrix(y,y_pred):

        cm = confusion_matrix(y,y_pred)
        cm = pd.DataFrame(
                cm,
                index=["Actual 0","Actual 1"],
                columns=["Predicted 0","Predicted 1"],
        )
        print()
        print(cm)

def plot_roc_curve(y, y_proba, model_name="Logistic Regression"):
    
    fpr, tpr, thresholds = roc_curve(y, y_proba)
    auc_score = roc_auc_score(y, y_proba)

    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, linewidth=2, label=f"{model_name} (AUC = {auc_score:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Classifier (AUC = 0.500)")

    plt.xlabel("SPECIFICITY")
    plt.ylabel("RECALL")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

def stratified_k_fold(model,X_train,y_train,model_name,n,r_e=42):
    
    cv=StratifiedKFold(n_splits=n,shuffle=True,random_state=r_e)
    scoring={
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "specificity": make_scorer(recall_score, pos_label=0),
        "f1": "f1",
    }
    scores = cross_validate(model,X_train,y_train,cv=cv,scoring=scoring)
    summary = {"Model": model_name,
               "Accuracy mean": round(scores["test_accuracy"].mean(),4),
               "Accuracy std": round(scores["test_accuracy"].std(),4),
               "Precision mean": round(scores["test_precision"].mean(),4),
               "Precision std": round(scores["test_precision"].std(),4),
               "Recall mean": round(scores["test_recall"].mean(),4),
               "Recall std": round(scores["test_recall"].std(),4),
               "Specificity mean": round(scores["test_specificity"].mean(),4),
               "Specificity std": round(scores["test_specificity"].std(),4),
               "F1 mean": round(scores["test_f1"].mean(),4),
               "F1 std": round(scores["test_f1"].std(),4),
               }
    metric_names = ["Accuracy", "Precision", "Recall", "Specificity", "F1"]
    cross_val_metrics = pd.DataFrame(
        {
            "Mean": [summary[f"{m} mean"] for m in metric_names],
            "Std": [summary[f"{m} std"] for m in metric_names],
        },
        index=metric_names,
    )
    print(f"\n[{model_name}]")
    print(cross_val_metrics)

    return summary