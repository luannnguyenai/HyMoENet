import torch
from data.dataset import load_ent_dataset
from models.hymoenet import HyMoENet
from models.simsiam import SimSiam
from models.swin import SwinV2Tiny
from torchvision import models
from utils.metrics import soft_cross_entropy, evaluate_model, evaluate_from_csv
import copy
import csv
from datetime import datetime
import os
import config


def train_model(model,
                train_loader,
                test_loader=None,
                num_epochs=None,
                lr=None,
                device=None,
                step_size=None,
                gamma=None,
                early_stop=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if num_epochs is None:
        num_epochs = config.NUM_EPOCHS
    if lr is None:
        lr = config.LEARNING_RATE
    if step_size is None:
        step_size = config.STEP_SIZE
    if gamma is None:
        gamma = config.GAMMA
    if early_stop is None:
        early_stop = config.EARLY_STOP
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999),
                                  eps=1e-8, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=step_size, gamma=gamma)
    best_acc = 0.0
    patience_counter = 0
    best_model_state = None
    for epoch in range(num_epochs):
        model.train()
        total_cls_loss = 0.0
        total_aux_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            if labels.dtype == torch.float:
                loss = soft_cross_entropy(outputs, labels)
                preds = outputs.argmax(dim=1)
                true_labels = labels.argmax(dim=1)
            else:
                loss = torch.nn.functional.cross_entropy(outputs, labels)
                preds = outputs.argmax(dim=1)
                true_labels = labels
            aux_loss = 0.0
            if hasattr(model, "get_auxiliary_loss"):
                aux_loss = model.get_auxiliary_loss()
                loss += aux_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_cls_loss += loss.item() * images.size(0)
            total_aux_loss += float(aux_loss) * images.size(0)
            correct += (preds == true_labels).sum().item()
            total += labels.size(0)
        avg_cls_loss = total_cls_loss / total
        avg_aux_loss = total_aux_loss / total
        train_acc = correct / total
        test_acc = evaluate_model(
            model, test_loader, device=device) if test_loader else 0
        scheduler.step()
        print(f"[Epoch {epoch+1:02d}] "
              f"ClsLoss: {avg_cls_loss:.4f} | "
              f"AuxLoss: {avg_aux_loss:.4f} | "
              f"TrainAcc: {train_acc*100:.2f}% | TestAcc: {test_acc*100:.2f}%")
        if test_acc > best_acc:
            best_acc = test_acc
            patience_counter = 0
            best_model_state = model.state_dict()
        else:
            patience_counter += 1
            if patience_counter >= early_stop:
                print(
                    f"Early stopping at epoch {epoch+1}, best test acc: {best_acc*100:.2f}%")
                if best_model_state is not None:
                    model.load_state_dict(best_model_state)
                break
    print("Training complete.")
    return model


def tune_expert_topk(
    expert_values=None,
    topk_values=None,
    train_loader=None,
    test_loader=None,
    output_csv=None,
    device=None,
    num_classes=None,
    num_epochs=None,
    encoder=None,
    backbone_skip=None,
    test_csv=None,
    test_img_dir=None
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if expert_values is None:
        expert_values = config.EXPERT_VALUES
    if topk_values is None:
        topk_values = config.TOPK_VALUES
    if output_csv is None:
        output_csv = config.TUNING_CSV
    if num_classes is None:
        num_classes = config.NUM_CLASSES
    if num_epochs is None:
        num_epochs = config.NUM_EPOCHS
    results = []
    with open(output_csv, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Timestamp', 'Experts', 'TopK',
                        'TrainAcc', 'TestAcc', 'Precision', 'Recall', 'F1'])
    for num_expert in expert_values:
        for top_k in topk_values:
            if top_k > num_expert:
                continue
            print(f"\n[Tuning] Experts = {num_expert} | TopK = {top_k}")
            encoder_copy = copy.deepcopy(encoder)
            backbone_skipcopy = copy.deepcopy(backbone_skip)
            model = HyMoENet(
                hidden_dim=config.HIDDEN_DIM,
                num_classes=num_classes,
                num_experts=num_expert,
                top_k=top_k,
                beta=0.1,
                encoder=encoder_copy,
                backbone_skip=backbone_skipcopy
            )
            model = train_model(
                model=model,
                train_loader=train_loader,
                test_loader=test_loader,
                num_epochs=num_epochs,
                device=device,
                early_stop=config.EARLY_STOP
            )
            preds_info = evaluate_from_csv(
                model, csv_file=test_csv, image_dir=test_img_dir, output_json=None, img_size=config.IMG_SIZE, device=device)
            test_acc = preds_info["Accuracy"]
            precision = preds_info["Precision"]
            recall = preds_info["Recall"]
            f1 = preds_info["F1 Score"]
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            result = [now, num_expert, top_k, "-",
                      f"{test_acc:.4f}", f"{precision:.4f}", f"{recall:.4f}", f"{f1:.4f}"]
            results.append(result)
            with open(output_csv, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(result)
    print(f"\nTuning finished. Results saved at: {output_csv}")
    return results


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = load_ent_dataset(
        csv_file=config.TRAIN_CSV,
        img_dir=config.TRAIN_IMG_DIR,
        batch_size=config.BATCH_SIZE,
        img_size=config.IMG_SIZE,
        shuffle=config.SHUFFLE,
        mix_ratio=config.MIX_RATIO,
        use_mixup=config.USE_MIXUP,
        dropout=config.DROPOUT,
        augment=config.AUGMENT,
        num_workers=config.NUM_WORKERS,
        seed=config.SEED
    )
    test_data = load_ent_dataset(
        csv_file=config.VAL_CSV,
        img_dir=config.TRAIN_IMG_DIR,
        batch_size=config.BATCH_SIZE,
        img_size=config.IMG_SIZE,
        shuffle=config.SHUFFLE,
        use_mixup=False,
        num_workers=config.NUM_WORKERS,
        seed=config.SEED
    )
    # Load checkpoints
    simsiam_model = SimSiam(models.resnet152(weights=None))
    simsiam_model.load_state_dict(torch.load(config.SSL_RESNET152))
    swinv2t_skip = SwinV2Tiny(num_classes=config.NUM_CLASSES, pretrained=False)
    swinv2t_skip.load_state_dict(torch.load(config.SWINV2T))
    encoder = simsiam_model.encoder
    backbone_skip = swinv2t_skip.backbone
    # Tuning
    results = tune_expert_topk(
        train_loader=train_data,
        test_loader=test_data,
        encoder=encoder,
        backbone_skip=backbone_skip,
        test_csv=config.TEST_CSV,
        test_img_dir=config.TEST_IMG_DIR
    )
