import os
import numpy as np
from torch.utils.data import Dataset,DataLoader
from torch import from_numpy
import torch

class cic_dataset(Dataset):
    def __init__(self,
                 **dataset_kwargs):
        """                
        offset: int, the offset value to be added to the index.
        maxlen: int, the maximum length of the dataset.
        bn_type: str, the type of batch normalization to be applied.

        addition param: in_path:list,out_path:list,bn_num_y,bn_num_x,bn_type_y,bn_type_x
        """
        key_default=['offset','maxlen']
        for key_default_one in key_default:
            assert key_default_one in dataset_kwargs.keys(),'dataset must contain %s,but dataset_kwargs are %s!'%(key_default,dataset_kwargs.keys())
        super(cic_dataset,self).__init__()
        self.__dict__.update(dataset_kwargs)
        if not dataset_kwargs['device']:
            self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device=dataset_kwargs['device']

        #print('len(self.bn_num_y),len(self.bn_type_y),len(self.bn_num_y),len(self.bn_num_y)')
        if type(self.bn_num_y)!=list:
            self.bn_num_y=[self.bn_num_y for _ in range(len(self.out_path))]
        if type(self.bn_type_y)!=list:
            self.bn_type_y=[self.bn_type_y for _ in range(len(self.out_path))]
        if type(self.bn_num_x)!=list:
            self.bn_num_x=[self.bn_num_x for _ in range(len(self.in_path))]
        if type(self.bn_type_x)!=list:
            self.bn_type_x=[self.bn_type_x for _ in range(len(self.in_path))]


    def bn_data(self,data,bn_num,bn_type):
        """
        Apply batch normalization to the y_data.

        Args:
            y_data: torch.Tensor, the input tensor to be normalized.

        Returns:
            torch.Tensor: the normalized tensor.
        """
        assert bn_type in ['divide','log'],"self.bn_type in ['divide','log']!"
        if bn_type=='divide':
            return data/bn_num
        elif bn_type=='log':
            return  torch.log(torch.abs(data)) * torch.sign(data) /bn_num
    
    def restore_data(self,data,bn_num,bn_type):
        """
        Restore the y_data from batch normalization.

        Args:
            y_data: torch.Tensor, the normalized tensor to be restored.

        Returns:
            torch.Tensor: the restored tensor.
        """
        assert bn_type in ['divide', 'log'], "self.bn_type in ['divide','log']!"
        if bn_type == 'divide':
            return data * bn_num
        elif bn_type == 'log':
            return torch.exp(torch.abs(data)*bn_num) * torch.sign(data)

    def get_savepath(self,index,path,validate=False):
        masstype_str='' if type(self.masstype)==type(None) else '_'+masstype
        savepath=path.replace('<index>',str(index)).replace('<crop_max_index>',str(self.crop_max_index)).replace('<masstype>',masstype_str)
        if validate:
            savepath=savepath.replace('nbodykit','machine_learning').replace('pylians','machine_learning')
        return savepath
    def __getitem__(self,index):
        """
        Get the item at the given index.

        Args:
            index: int, the index of the item.

        Returns:
            Data: the data object containing x, pos, and y tensors.
        """
        index=index+self.offset
        all_x=[]
        all_y=[]
        for ix in range(len(self.in_path)):
            now_in_path=self.get_savepath(index,self.in_path[ix])
            temp_x=np.load(now_in_path)
            temp_x=self.bn_data(temp_x,self.bn_num_x[ix],self.bn_type_x[ix])
            all_x.append(temp_x)
        for iy in range(len(self.out_path)):
            now_in_path=self.get_savepath(index,self.out_path[iy])
            temp_y=np.load(now_in_path)
            temp_y=self.bn_data(temp_y,self.bn_num_y[iy],self.bn_type_y[iy])
            all_y.append(temp_y)
        x=torch.from_numpy(np.array(all_x)).float().to(self.device)
        y=torch.from_numpy(np.array(all_y)).float().to(self.device)   
        return x,y
        

    def __len__(self):
        return self.maxlen



def get_dataloader(batch_size_train=1,
                    batch_size_test=1,
                    train_max_len=100,
                    test_max_len=7,
                    **kwargs):
    """
    Function to create data loaders for training and testing datasets.

    Args:
        batch_size_train (int): Batch size for the training data loader. Default is 1.
        batch_size_test (int): Batch size for the testing data loader. Default is 1.
        train_max_len (int): Maximum length of training data. Default is 100.
        test_max_len (int): Maximum length of testing data. Default is 7.
        **kwargs: Additional keyword arguments to be passed to the graph_dataset function.

    Returns:
        train_loader (DataLoader): Data loader for the training dataset.
        test_loader (DataLoader): Data loader for the testing dataset.
    """
    train_set=cic_dataset(offset=0,maxlen=train_max_len,**kwargs)
    test_set=cic_dataset(offset=train_max_len,maxlen=test_max_len,**kwargs)
    train_loader=DataLoader(train_set,batch_size_train,shuffle=True)
    test_loader=DataLoader(test_set,batch_size_test,shuffle=True)
    return train_loader,test_loader