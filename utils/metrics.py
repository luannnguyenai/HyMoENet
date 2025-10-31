import torch
import torch.nn.functional as F
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from torchvision import transforms
import json
import os


def soft_cross_entropy(pred, target):
    log_probs = F.log_softmax(pred, dim=1)
    return -(target * log_probs).sum(dim=1).mean()


def evaluate_model(model, dataloader, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            if outputs is None:
                raise ValueError(
                    "Model returned None in evaluation. Check forward().")
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    if total == 0:
        print("Warning: No samples in dataloader.")
        return 0.0
    acc = correct / total
    return acc


def evaluate_from_csv(model, csv_file, image_dir, output_json=None, img_size=(224, 224), device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    df = pd.read_csv(csv_file)
    df["Label"] = df["Label"].astype(int)
    transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    predictions = []
    true_labels = []
    valid_paths = []
    for _, row in df.iterrows():
        filename = row["Path"]
        label = row["Label"]
        img_path = os.path.join(image_dir, filename)
        if not os.path.exists(img_path):
            print(f"File not found: {img_path}")
            continue
        try:
            image = Image.open(img_path).convert("RGB")
            image = transform(image).unsqueeze(0).to(device)
            with torch.no_grad():
                output = model(image)
                pred = torch.argmax(output, dim=1).item()
            predictions.append(pred)
            true_labels.append(label)
            valid_paths.append(filename)
        except Exception as e:
            print(f"Error reading {filename}: {e}")
    if output_json:
        pred_dict = {fn: pred for fn, pred in zip(valid_paths, predictions)}
        with open(output_json, 'w') as f:
            json.dump(pred_dict, f, indent=2)
        print(f"Output saved at: {output_json}")
    acc = accuracy_score(true_labels, predictions)
    precision = precision_score(
        true_labels, predictions, average='macro', zero_division=0)
    recall = recall_score(true_labels, predictions,
                          average='macro', zero_division=0)
    f1 = f1_score(true_labels, predictions, average='macro', zero_division=0)
    print("\n[Evaluation Metrics]")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    return {
        "Accuracy": acc,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Predictions": predictions
    }
