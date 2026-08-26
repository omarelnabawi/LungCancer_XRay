from src.Singel_Model.Singel_divide_data import divide_data, get_class_distribution
import matplotlib.pyplot as plt
from src.Singel_Model.Single_data_preprocessing import preprocess_data
import numpy as np
from sklearn.metrics import f1_score, classification_report
import torch
#-----------------------------------------------
df_all, class_idx, idx_class = preprocess_data()
def plot_class_distribution(train_counts, val_counts, test_counts):
    classes = list(train_counts.keys())
    train_values = [train_counts[cls] for cls in classes]
    val_values = [val_counts[cls] for cls in classes]
    test_values = [test_counts[cls] for cls in classes]

    x = range(len(classes))
    width = 0.25
    # Create bar plots for each set
    plt.bar(x, train_values, width=width, label='Train', color='blue')
    plt.bar([i + width for i in x], val_values, width=width, label='Validation', color='orange')
    plt.bar([i + 2*width for i in x], test_values, width=width, label='Test', color='green')

    
    plt.xlabel('Classes')
    plt.ylabel('Number of Samples')
    plt.title('Class Distribution in Train, Validation and Test Sets')
    plt.xticks([i + width for i in x], classes, rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.show()
    # Create Pie Chart for Train Set
    plt.figure(figsize=(8, 8))
    plt.pie(train_values, labels=classes, autopct='%1.1f%%', startangle=240)
    plt.title('Class Distribution in Train Set',fontsize=16)
    plt.axis('equal')
    plt.show()

def plot_example_images_for_each_class(x_train, y_train, class_idx):
    plt.figure(figsize=(15, 10))
    for i, cls in enumerate(class_idx.keys()):
        idx = np.where(y_train == cls)[0][0]  # Get the index of the first image for the class
        img_path = x_train[idx]
        img = plt.imread(img_path)
        plt.subplot(4, 5, i + 1)
        plt.imshow(img, cmap='gray')
        plt.title(cls)
        plt.axis('off')
    plt.tight_layout()
    plt.show()
if __name__ == "__main__":
    x_train, y_train, x_val, y_val, x_test, y_test = divide_data()
    train_counts, val_counts, test_counts = get_class_distribution(y_train, y_val, y_test)
    plot_class_distribution(train_counts, val_counts, test_counts)
    plot_example_images_for_each_class(x_train, y_train, class_idx)



def evaluate_full(model, dataloader, device, idx_class):
    model.eval()
    all_preds, all_labels = [], []
    
    with torch.inference_mode():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            preds = model(X).argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    
    print(classification_report(
        all_labels, all_preds,
        target_names=[idx_class[i] for i in range(len(idx_class))]
    ))
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    print(f"Macro F1: {macro_f1:.4f}")
    return macro_f1