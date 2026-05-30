"""
Metrics - Evaluation metrics toolkit
Various metrics for calculating attack and model performance
"""

import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, roc_curve, auc, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns


def compute_classification_metrics(y_true, y_pred, y_scores=None):
    """
    Compute classification metrics
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_scores: Prediction scores/probability (optional，For ROC curve）
    
    Returns:
        metrics: Metrics dictionary
    """
    
    # Basic metrics
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='binary', zero_division=0)
    recall = recall_score(y_true, y_pred, average='binary', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='binary', zero_division=0)
    
    metrics = {
        'accuracy': acc * 100,
        'precision': precision * 100,
        'recall': recall * 100,
        'f1_score': f1 * 100
    }
    
    # If scores provided, compute AUC
    if y_scores is not None:
        try:
            auc_score = roc_auc_score(y_true, y_scores)
            metrics['auc'] = auc_score
        except:
            metrics['auc'] = None
    
    return metrics


def compute_confusion_matrix(y_true, y_pred, labels=['Out', 'In']):
    """
    Compute confusion matrix
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: Class label names
    
    Returns:
        cm: Confusion matrix
    """
    cm = confusion_matrix(y_true, y_pred)
    return cm


def plot_confusion_matrix(cm, labels=['Out', 'In'], save_path=None):
    """
    Plot confusion matrix
    
    Args:
        cm: Confusion matrix
        labels: class labels
        save_path: save path（Optional）
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix - Membership Inference Attack')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Confusion matrix saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_roc_curve(y_true, y_scores, save_path=None):
    """
    Plot ROC curve
    
    Args:
        y_true: True labels
        y_scores: Prediction scores
        save_path: save path（Optional）
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
             label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - Membership Inference Attack')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ ROC curve saved to {save_path}")
    else:
        plt.show()
    
    plt.close()
    
    return roc_auc


def plot_training_history(history, save_path=None):
    """
    Plot training history
    
    Args:
        history: training history dictionary（containingtrain_loss, train_acc, test_accetc.)
        save_path: save path（Optional）
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # loss curve
    if 'train_loss' in history:
        axes[0].plot(history['train_loss'], label='Train Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training Loss')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
    
    # accuracy curve
    if 'train_acc' in history:
        axes[1].plot(history['train_acc'], label='Train Accuracy')
    if 'test_acc' in history:
        axes[1].plot(history['test_acc'], label='Test Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Training Accuracy')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Training history saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def evaluate_attack_performance(attack_model, target_model, 
                                 in_loader, out_loader, device='cpu'):
    """
    Evaluate attack performance
    
    Args:
        attack_model: Attack model
        target_model: target model
        in_loader: "in"sample data loader
        out_loader: "out"sample data loader
        device: device
    
    Returns:
        metrics: performance metrics dictionary
        predictions: predictionsResult
    """
    
    attack_model.eval()
    target_model.eval()
    
    all_true_labels = []
    all_pred_labels = []
    all_pred_scores = []
    
    with torch.no_grad():
        # Process"in"sample（True labels=1）
        for images, _ in in_loader:
            images = images.to(device)
            
            # Gettarget modelpredictions
            target_probs = target_model.predict_proba(images)
            
            # Attack modelinference
            attack_outputs = attack_model(target_probs)
            attack_probs = torch.softmax(attack_outputs, dim=1)
            
            # record
            all_true_labels.extend([1] * images.size(0))
            all_pred_labels.extend((attack_probs[:, 1] > 0.5).cpu().numpy())
            all_pred_scores.extend(attack_probs[:, 1].cpu().numpy())
        
        # Process"out"sample（True labels=0）
        for images, _ in out_loader:
            images = images.to(device)
            
            target_probs = target_model.predict_proba(images)
            attack_outputs = attack_model(target_probs)
            attack_probs = torch.softmax(attack_outputs, dim=1)
            
            all_true_labels.extend([0] * images.size(0))
            all_pred_labels.extend((attack_probs[:, 1] > 0.5).cpu().numpy())
            all_pred_scores.extend(attack_probs[:, 1].cpu().numpy())
    
    # Computemetrics
    y_true = np.array(all_true_labels)
    y_pred = np.array(all_pred_labels)
    y_scores = np.array(all_pred_scores)
    
    metrics = compute_classification_metrics(y_true, y_pred, y_scores)
    cm = compute_confusion_matrix(y_true, y_pred)
    
    # print results
    print("\n" + "="*50)
    print("MEMBERSHIP INFERENCE ATTACK RESULTS")
    print("="*50)
    print(f"Accuracy:  {metrics['accuracy']:.2f}%")
    print(f"Precision: {metrics['precision']:.2f}%")
    print(f"Recall:    {metrics['recall']:.2f}%")
    print(f"F1 Score:  {metrics['f1_score']:.2f}%")
    if metrics['auc'] is not None:
        print(f"AUC:       {metrics['auc']:.4f}")
    print("\nConfusion Matrix:")
    print(f"                Predicted")
    print(f"              Out    In")
    print(f"Actual Out  {cm[0][0]:5d} {cm[0][1]:5d}")
    print(f"       In   {cm[1][0]:5d} {cm[1][1]:5d}")
    print("="*50 + "\n")
    
    return metrics, {
        'y_true': y_true,
        'y_pred': y_pred,
        'y_scores': y_scores,
        'confusion_matrix': cm
    }


def print_metrics_summary(metrics):
    """Print metrics summary"""
    print("\n" + "="*50)
    print("PERFORMANCE METRICS SUMMARY")
    print("="*50)
    for key, value in metrics.items():
        if isinstance(value, float):
            if key == 'auc':
                print(f"{key.upper():15s}: {value:.4f}")
            else:
                print(f"{key.capitalize():15s}: {value:.2f}%")
    print("="*50 + "\n")


if __name__ == "__main__":
    # TestmetricsCompute
    print("Testing metrics calculation...")
    
    # GenerateExampleData
    np.random.seed(42)
    y_true = np.random.randint(0, 2, 100)
    y_pred = np.random.randint(0, 2, 100)
    y_scores = np.random.rand(100)
    
    # Computemetrics
    metrics = compute_classification_metrics(y_true, y_pred, y_scores)
    print_metrics_summary(metrics)
    
    # Confusion matrix
    cm = compute_confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:")
    print(cm)
