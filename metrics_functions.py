from sklearn.metrics import roc_auc_score,roc_curve, accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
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
                