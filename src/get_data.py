import os 
from pathlib import Path


def get_data():
    #get path of data
    current_file_path = Path(__file__).resolve()
    project_root = current_file_path.parent.parent

    data_NIH_path=project_root/'data/NIH_data'
    data_Pneu_path=project_root/'data/Pneu_data'
    # get NIH data  locally
    NIH_images=data_NIH_path/'bbox_img'
    NIH_BBOX_list=data_NIH_path/'BBox_List_2017.csv'
    NIH_Entry_list=data_NIH_path/'Data_Entry_2017.csv'
    PNEU_data=data_Pneu_path/'chest_xray'

    for name,path in [('NIH_images',NIH_images),('NIH_BBOX_list',NIH_BBOX_list),('NIH_Entry_list',NIH_Entry_list),('PNEU_data',PNEU_data)]:
        statues='Found' if os.path.exists(path) else 'not found'
        #print(f'{name} is {statues} ,path: {path}')
    images_num=len(list(NIH_images.glob('*.png'))) if os.path.exists(NIH_images) else 0
    #print(f'NIH data found: {images_num} images')
    # get Pneu data locally
    normall_paths=[]
    for t in ['train','test','val']:
        folder=data_Pneu_path/f'chest_xray/{t}/NORMAL'
        if os.path.exists(folder):
            normall_paths+=list(folder.glob('*.jpeg'))
    #print(f'Pneu normal data found: {len(normall_paths)} images')
    #print(normall_paths[:5])
    return NIH_images,NIH_BBOX_list,NIH_Entry_list,normall_paths

if __name__=='__main__':
    get_data()
    
