import os
from src.Singel_Model.Single_data_preprocessing import preprocess_data
from sklearn.model_selection import train_test_split
from collections import Counter
from pathlib import Path

df_all,class_idx,idx_class = preprocess_data()
paths = df_all['image_path'].values
labels = df_all['Finding Label'].values

def divide_data():
    # Split the data into training & Valdation & testing sets
    x_train, x_test, y_train, y_test = train_test_split(paths, labels, test_size=0.2,shuffle=True, random_state=42)
    x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.25,shuffle=True, random_state=42)
    '''
    # Print the shapes of the resulting sets
    train_counts = Counter(y_train)
    val_counts = Counter(y_val)
    test_counts = Counter(y_test)
    print(f'Train : {len(x_train)} | Val : {len(x_val)} | Test : {len(x_test)}')
    print('-' * 45)
    for cls in class_idx.keys():
        print(f'{cls:20s} | {train_counts.get(cls,0):>6} | {val_counts.get(cls,0):>5} | {test_counts.get(cls,0):>5}')'''
    return x_train, y_train, x_val, y_val, x_test, y_test
def get_class_distribution(y_train, y_val, y_test):
    train_counts = Counter(y_train)
    val_counts = Counter(y_val)
    test_counts = Counter(y_test)
    '''print(f'Train : {len(y_train)} | Val : {len(y_val)} | Test : {len(y_test)}')
    print('-' * 45)
    for cls in class_idx.keys():
        print(f'{cls:20s} | {train_counts.get(cls,0):>6} | {val_counts.get(cls,0):>5} | {test_counts.get(cls,0):>5}')'''
    return train_counts, val_counts, test_counts
#allocate the data in one place
def allocate_data():
    # استلام البيانات بالترتيب الصحيح
    x_train, y_train, x_val, y_val, x_test, y_test = divide_data()
    
    # استخدم المسارات الكاملة الموجودة بالفعل في df_all، ولا تُنشئ مساراً خاطئاً عبر إعادة الربط
    train_image_paths = [str(p).strip() for p in x_train]
    val_image_paths = [str(p).strip() for p in x_val]
    test_image_paths = [str(p).strip() for p in x_test]
    '''
    print(f"Number of training samples: {len(train_image_paths)}")
    print(f"Number of validation samples: {len(val_image_paths)}")
    print(f"Number of test samples: {len(test_image_paths)}")
    
    # فحص أمان سريع للتأكد أن أول صورة في التدريب موجودة فعلاً على الهارد ديسك
    if train_image_paths and os.path.exists(train_image_paths[0]):
        print(f"[✓] ممتاز! تم العثور على أول صورة بنجاح في المسار الصحيح.")
    else:
        print(f"[🚨] تحذير: المسار الناتج غير موجود على الهارد! تأكد من مسار base_img_dir.")
        if train_image_paths: print(f"المسار الخاطئ المحسوب هو: {train_image_paths[0]}")
        '''
    return train_image_paths, y_train, val_image_paths, y_val, test_image_paths, y_test

# تشغيل الدالة
train_image_paths, train_labels, val_image_paths, val_labels, test_image_paths, test_labels = allocate_data()