from torch.utils.data import WeightedRandomSampler
from torchvision import transforms, datasets
from PIL import Image
from src.Singel_Model.Singel_divide_data import allocate_data
from torch.utils.data import DataLoader
from torch.utils.data import WeightedRandomSampler
from collections import Counter
import torch
#--------------------
train_image_paths, y_train, val_image_paths, y_val, test_image_paths, y_test = allocate_data()
img_size=224
batch_size=32
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225]),
])
test_transform = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

class CustomImageDataset(datasets.ImageFolder):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        return image, label

def get_sampler(labels):
    counts = Counter(labels)
    # وزن كل كلاس = 1 / عدد عيناته
    class_weights = {cls: 1.0 / count for cls, count in counts.items()}
    # وزن كل sample بناءً على كلاسه
    sample_weights = [class_weights[label] for label in labels]
    sample_weights = torch.tensor(sample_weights, dtype=torch.float)
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    return sampler

sampler = get_sampler(y_train)

train_dataset = CustomImageDataset(image_paths=train_image_paths, labels=y_train, transform=train_transform)
val_dataset = CustomImageDataset(image_paths=val_image_paths, labels=y_val, transform=test_transform)
test_dataset = CustomImageDataset(image_paths=test_image_paths, labels=y_test, transform=test_transform)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, sampler=sampler)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
