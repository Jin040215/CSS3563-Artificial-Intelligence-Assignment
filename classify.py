import torch
import torch.nn as nn
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score, precision_score, recall_score
from sklearn.preprocessing import label_binarize
from itertools import cycle
from model import SkinCancerModel  # Import our flexible model class

# --- CONFIGURATION ---
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
current_directory = os.getcwd()
test_data_path = os.path.join(current_directory, "dataset_split", "test")

# Models to evaluate
model_list = [
    "alexnet", "googlenet", "resnet18", "resnet50", "resnet101", 
    "densenet169", "mobilenet_v2", "mobilenet_v3_small", 
    "mobilenet_v3_large", "vgg16", "vgg19"
]

# 1. Load Classes from text file (Lecturer's Pattern)
file_path = "classes.txt"
with open(file_path, "r") as file:
    rows = file.readlines()
class_names = [row.strip() for row in rows]
num_classes = len(class_names)
print(f"Loaded {num_classes} classes: {class_names}")

# 2. Define Transform (Same as training)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 3. Prepare Test Loader
test_dataset = datasets.ImageFolder(root=test_data_path, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

def plot_confusion_matrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix: {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'{model_name}_confusion_matrix.png')
    plt.close()

def plot_roc_curve(y_true, y_score, model_name):
    y_true_bin = label_binarize(y_true, classes=range(num_classes))
    fpr = dict()
    tpr = dict()
    roc_auc = dict()

    for i in range(num_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Plot
    plt.figure(figsize=(10, 8))
    colors = cycle(['blue', 'red', 'green', 'orange', 'purple', 'brown', 'cyan', 'magenta', 'yellow'])
    for i, color in zip(range(num_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                 label=f'{class_names[i]} (area = {roc_auc[i]:0.2f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve: {model_name}')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f'{model_name}_roc_curve.png')
    plt.close()

# --- MAIN EVALUATION LOOP ---
print("\n--- Starting Evaluation for All Models ---")

results = []

for model_name in model_list:
    trained_weights = f"{model_name}_best.pth"
    
    if not os.path.exists(trained_weights):
        print(f"Skipping {model_name} (Weights file '{trained_weights}' not found)")
        continue

    print(f"\nEvaluating: {model_name}...")

    # Load Model (Lecturer's Pattern)
    try:
        model = SkinCancerModel(model_name, num_classes)
        model.load_state_dict(torch.load(trained_weights))
        model.to(DEVICE)
        model.eval()
    except Exception as e:
        print(f"Error loading {model_name}: {e}")
        continue

    y_true = []
    y_pred = []
    y_probs = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(DEVICE)
            
            # Feedforward
            outputs = model(inputs)
            
            # Calculate Probabilities for ROC
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            
            # Get Predictions
            _, predicted = torch.max(outputs, 1)

            y_true.extend(labels.numpy())
            y_pred.extend(predicted.cpu().numpy())
            y_probs.extend(probabilities.cpu().numpy())

    # --- METRICS CALCULATION ---
    acc = accuracy_score(y_true, y_pred)
    macro_prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
    macro_rec = recall_score(y_true, y_pred, average='macro', zero_division=0)

    print(f"--> Accuracy: {acc:.4f}")
    print(f"--> Macro Precision: {macro_prec:.4f}")
    print(f"--> Macro Recall: {macro_rec:.4f}")

    # --- VISUALIZATION ---
    print(f"--> Generating Confusion Matrix & ROC Curve...")
    plot_confusion_matrix(y_true, y_pred, model_name)
    plot_roc_curve(y_true, np.array(y_probs), model_name)

print("\nAll evaluations complete! Check the folder for PNG images.")