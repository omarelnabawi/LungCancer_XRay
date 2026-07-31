from src.get_data import get_data
import pandas as pd

def preprocess_data():
    #Implememt Data
    NIH_images, NIH_BBOX, NIH_Entry, normal_paths = get_data()
    NIH_BBOX_df = pd.read_csv(NIH_BBOX)
    NIH_Entry_df = pd.read_csv(NIH_Entry)
    #print(NIH_BBOX_df.isnull().sum())

    #Remove columns that are completely empty (all values are NaN)
    bbox_empty_cols = [col for col in NIH_BBOX_df.columns if NIH_BBOX_df[col].isnull().sum() == len(NIH_BBOX_df)]
    #print(f'Empty columns in NIH_BBOX_df: {bbox_empty_cols}')
    NIH_BBOX_df = NIH_BBOX_df.drop(columns=bbox_empty_cols,axis=1)
    #print(f'NIH_BBOX_columns after dropping empty columns: {NIH_BBOX_df.columns}')
    #print('-----------------------------')
    #print(NIH_Entry_df.isnull().sum())
    entry_empty_cols = [col for col in NIH_Entry_df.columns if NIH_Entry_df[col].isnull().sum() == len(NIH_Entry_df)]
    #print(f'Empty columns in NIH_Entry_df: {entry_empty_cols}')
    NIH_Entry_df = NIH_Entry_df.drop(columns=entry_empty_cols,axis=1)
    #print(f'NIH_Entry_columns after dropping empty columns: {NIH_Entry_df.columns}')

    #Make sure there are no duplicated rows in the dataframes
    NIH_BBOX_df=NIH_BBOX_df.drop_duplicates(subset=['Image Index'])
    NIH_Entry_df=NIH_Entry_df.drop_duplicates(subset=['Image Index'])
    #print(NIH_BBOX_df.duplicated(subset=['Image Index']).sum())
    #print(NIH_Entry_df.duplicated(subset=['Image Index']).sum())

    '''#Get the number of unique classes and their counts in the NIH_BBOX_df
    class_list=NIH_BBOX_df['Finding Label'].value_counts()
    classes_list=NIH_BBOX_df['Finding Label'].unique()
    num_classes=len(classes_list)
    #print(class_list)
    #print(classes_list)

    # Create a mapping from class names to indices and vice versa
    class_idx = {class_name: idx for idx, class_name in enumerate(classes_list)}
    idx_class = {idx: class_name for idx, class_name in enumerate(classes_list)}
    #print(class_idx)
    #print(idx_class)
    '''
    #

    #convert Image Index to image path & create a new dataframe for both datasets
    df_penu=pd.DataFrame()
    df_penu['image_path'] = NIH_BBOX_df['Image Index'].apply(lambda x: NIH_images / x if pd.notnull(x) else None)
    df_penu['Finding Label']=NIH_BBOX_df['Finding Label']
    df_normal=pd.DataFrame({'image_path':normal_paths,'Finding Label':'Normal'})
    df_all=pd.concat([df_normal[['image_path', 'Finding Label']], df_penu[['image_path', 'Finding Label']]], ignore_index=True)
    #print(df_all['Finding Label'].value_counts())
    #Get the number of unique classes and their counts in the NIH_BBOX_df
    class_list=df_all['Finding Label'].value_counts()
    classes_list=df_all['Finding Label'].unique()
    num_classes=len(classes_list)
    #print(class_list)
    #print(classes_list)

    # Create a mapping from class names to indices and vice versa
    class_idx = {class_name: idx for idx, class_name in enumerate(classes_list)}
    idx_class = {idx: class_name for idx, class_name in enumerate(classes_list)}
    #convert labels to numerical
    df_all['Finding Label'] = df_all['Finding Label'].map(class_idx)
    return df_all,class_idx,idx_class

#df_all,class_idx,idx_class = preprocess_data()
#print(df_all['Finding Label'].value_counts())
#print(class_idx)
#print(idx_class)