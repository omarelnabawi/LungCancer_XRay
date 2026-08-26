# Try 6 different models and see which one performs best on the dataset
# Track the performance of each model using TensorBoard
from csv import writer
from pyexpat import model
from zipfile import Path
from src.Singel_Model.Single_train_step import train, test_step
from src.Singel_Model.Single_data_trans import train_loader, val_loader, test_loader
from torchvision import models
import torch
from torch import nn
from src.Singel_Model.Single_data_preprocessing import preprocess_data
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
from collections import Counter
from src.Singel_Model.Singel_divide_data import allocate_data
#-------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
_,y_train,_,y_val,_,y_test = allocate_data()
_, class_idx, idx_class = preprocess_data()
model_name = "EfficientNet_B0"
model_weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
model = models.efficientnet_b0(weights=model_weights)
for param in model.features.parameters():
    param.requires_grad = False
    # 3. تعديل الطبقة الأخيرة (الـ Classifier) وتزويد Dropout لمنع الـ Overfitting
num_ftrs = model.classifier[1].in_features

# هنبني سيكوانس جديد فيه دبل حماية: Dropout وطبقة خطية
model.classifier = nn.Sequential(
    nn.Dropout(p=0.3), # بيقفل 50% من الخلايا العصبية عشوائياً في كل لفة عشان يمنع الحفظ
    nn.Linear(num_ftrs,len(class_idx)) # رقم 2 هنا هو عدد الفئات عندك (مثلاً Normal و Pneumonia)
)

weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)
'''counts = Counter(y_train)
total = len(y_train)
num_classes = len(counts)

class_weights = torch.tensor([
    total / (num_classes * counts[i]) for i in range(num_classes)
], dtype=torch.float)
'''
class_weights = torch.tensor(weights, dtype=torch.float)
loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
#trainable_params = [param for param in model.parameters() if param.requires_grad]
#optimizer = torch.optim.Adam(trainable_params, lr=5e-5, weight_decay=1e-4)
optimizer = torch.optim.Adam(
    model.classifier.parameters(),  # بس الـ classifier
    lr=1e-3,
    weight_decay=1e-4
)

# ReduceLROnPlateau — بيقلل الـ LR لو الـ val_loss وقفت
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=3)


#loss_fn = torch.nn.CrossEntropyLoss()
#optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
'''trained_model = train(model=model,
                          model_name=model_name,
                          train_dataloader=train_loader,
                          test_dataloader=test_loader,
                          val_dataloader=val_loader,
                          optimizer=optimizer,
                          loss_fn=loss_fn,
                          epochs=20,
                          scheduler=scheduler,
                          Model_save_Folder="6",
                          device=device)
'''

def load_model(model_path, num_cls):
        import torch
        from torch import nn
        from torchvision.models import resnet18, ResNet18_Weights, efficientnet_b0, EfficientNet_B0_Weights

        model_name = Path(model_path).stem.lower()
        if "efficientnet" in model_name:
            try:
                model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
            except Exception:
                model = efficientnet_b0(weights=None)
            for param in model.parameters():
                param.requires_grad = False
            in_features = model.classifier[1].in_features if isinstance(model.classifier, nn.Sequential) else model.classifier.in_features
            model.classifier = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(in_features, num_cls),
            )
        else:
            try:
                model = resnet18(weights=ResNet18_Weights.DEFAULT)
            except Exception:
                model = resnet18(weights=None)
            for param in model.parameters():
                param.requires_grad = False
            model.fc = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(model.fc.in_features, num_cls),
            )

        state = torch.load(model_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state)
        model.eval()
        return model


from sklearn.metrics import classification_report
import torch
current_file_path = Path(__file__).resolve()
project_root = current_file_path.parent.parent
num_classes = len(idx_class)
all_preds = []
all_labels = []
folder_name = "1"
model_name = "best_resnet18_epoch_27_testL0.71_testA0.74_trainL0.78_trainA0.75.pth"
best_model_path = f"{project_root}/Model/Single_models/{folder_name}/{model_name}"
model = load_model(best_model_path, num_classes)
X, y = X.to(device), y.to(device)
preds = model(X).argmax(dim=1)
all_preds.extend(preds.cpu().numpy())
all_labels.extend(y.cpu().numpy())

print(classification_report(
    all_labels, all_preds,
    target_names=[idx_class[i] for i in range(len(idx_class))]
))

