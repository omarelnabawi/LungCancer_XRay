from sklearn.metrics import classification_report
import torch
import torch
model = torch.load('F:\AI_learning\AI_New_Aura\Computer_vision_Projects\LungCancer_XRay\Model\Single_models\1\best_resnet18_epoch_27_testL0.71_testA0.74_trainL0.78_trainA0.75.pth')
model.eval()
all_preds, all_labels = [], []

with torch.inference_mode():
    for X, y in val_loader:
        X, y = X.to(device), y.to(device)
        preds = model(X).argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())

print(classification_report(
    all_labels, all_preds,
    target_names=[idx_class[i] for i in range(len(idx_class))]
))