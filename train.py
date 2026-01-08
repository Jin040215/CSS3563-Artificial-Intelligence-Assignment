import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
import os
from sklearn.metrics import precision_score, recall_score
from model import SkinCancerModel

current_directory = os.getcwd()

# Hyperparameters
BATCH_SIZE = 32
LEARNING_RATE = 0.001
num_epochs = 1000
MOMENTUM = 0.9
patience = 5

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Paths
train_data_path = os.path.join(current_directory, "dataset_split", "train")
val_data_path = os.path.join(current_directory, "dataset_split", "val")

# Datasets
train_dataset = ImageFolder(root=train_data_path, transform=transform)
val_dataset = ImageFolder(root=val_data_path, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Save Class Names
class_names = train_dataset.classes
with open("classes.txt", "w") as file:
    for class_name in class_names:
        file.write(f"{class_name}\n")

num_classes = len(train_dataset.classes)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Model List
model_list = [
    "alexnet", "googlenet", "resnet18", "resnet50", "resnet101", 
    "densenet169", "mobilenet_v2", "mobilenet_v3_small", 
    "mobilenet_v3_large", "vgg16", "vgg19"
]

# --- MAIN LOOP ---
for model_name in model_list:
    # Check if this model is already done to save time
    if os.path.exists(f"{model_name}_best.pth"):
        print(f"Skipping {model_name} (Already trained).")
        continue

    print(f"\n========================================")
    print(f"STARTING TRAINING: {model_name}")
    print(f"========================================")

    try:
        model = SkinCancerModel(model_name, num_classes)
        model.to(device)
    except Exception as e:
        print(f"Error initializing {model_name}: {e}")
        continue

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM)

    best_val_loss = float("inf")
    counter = 0

    for epoch in range(num_epochs):
        # Training Phase
        model.train()
        total_train_loss = 0.0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            # --- GOOGLENET FIX START ---
            outputs = model(inputs) 
            
            # Check if outputs is a tuple (GoogleNet returns named tuple in train mode)
            # It has .logits, .aux_logits1, .aux_logits2
            if model_name == "googlenet" and hasattr(outputs, 'logits'):
                loss_main = criterion(outputs.logits, labels)
                loss_aux1 = criterion(outputs.aux_logits1, labels)
                loss_aux2 = criterion(outputs.aux_logits2, labels)
                # Weighted sum as per GoogleNet paper
                loss = loss_main + 0.3 * loss_aux1 + 0.3 * loss_aux2
            else:
                # Standard for all other models
                loss = criterion(outputs, labels) 
            # --- GOOGLENET FIX END ---

            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
        
        avg_train_loss = total_train_loss / len(train_loader)

        # Validation Phase
        model.eval()
        total_val_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        
        all_labels = []
        all_preds = []

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                
                outputs = model(inputs)
                
                # GoogleNet behaves normally (returns 1 tensor) in eval mode, 
                # but just in case, we check:
                if isinstance(outputs, tuple):
                    outputs = outputs[0]

                total_val_loss += criterion(outputs, labels).item()
                
                _, predicted = torch.max(outputs, 1)
                correct_predictions += (predicted == labels).sum().item()
                total_samples += labels.size(0)

                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(predicted.cpu().numpy())
        
        avg_val_loss = total_val_loss / len(val_loader)
        validation_accuracy = correct_predictions / total_samples
        
        macro_prec = precision_score(all_labels, all_preds, average='macro', zero_division=0)
        macro_rec = recall_score(all_labels, all_preds, average='macro', zero_division=0)

        print(f"[{model_name}] Epoch [{epoch+1}/{num_epochs}], "
              f"Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, "
              f"Val Acc: {validation_accuracy:.4f}, Recall: {macro_rec:.4f}")

        # Early Stopping & Saving
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            counter = 0
            torch.save(model.state_dict(), f"{model_name}_best.pth")
            print(f"  -> {model_name}_best.pth saved!")
        else:
            counter += 1

        if counter >= patience:
            print(f"Suspecting overfitting! Early stopping for {model_name} after {patience} epochs.")
            break

print("\nAll models have finished training.")