import os
import numpy as np
from matplotlib import pyplot as plt

from torch.utils.data import Dataset,DataLoader
import torch

import csv
import os
import numpy as np
from torch import from_numpy
import torch
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

class cic_dataset_test(Dataset):
    def __init__(self,
                 **dataset_kwargs):
        """                
        offset: int, the offset value to be added to the index.
        maxlen: int, the maximum length of the dataset.
        bn_type: str, the type of batch normalization to be applied.
        """
        key_default=['offset','maxlen','bn_type']
        for key_default_one in key_default:
            assert key_default_one in dataset_kwargs.keys(),'dataset must contain %s,but dataset_kwargs are %s!'%(key_default,dataset_kwargs.keys())
        super(cic_dataset_test,self).__init__()
        self.__dict__.update(dataset_kwargs)
        if not dataset_kwargs['device']:
            self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device=dataset_kwargs['device']
        self.bn_type_x=self.bn_type
        self.bn_type_y=self.bn_type


    def bn_y(self,y_data):
        """
        Apply batch normalization to the y_data.

        Args:
            y_data: torch.Tensor, the input tensor to be normalized.

        Returns:
            torch.Tensor: the normalized tensor.
        """
        assert self.bn_type in ['divide','log'],"self.bn_type in ['divide','log']!"
        if self.bn_type=='divide':
            return y_data/self.bn_y_num
        elif self.bn_type=='log':
            return  torch.log(torch.abs(y_data)) * torch.sign(y_data)
    
    def restore_y(self,y_data):
        """
        Restore the y_data from batch normalization.

        Args:
            y_data: torch.Tensor, the normalized tensor to be restored.

        Returns:
            torch.Tensor: the restored tensor.
        """
        assert self.bn_type in ['divide', 'log'], "self.bn_type in ['divide','log']!"
        if self.bn_type == 'divide':
            return y_data * self.bn_y_num
        elif self.bn_type == 'log':
            return torch.exp(torch.abs(y_data)) * torch.sign(y_data)

    def __getitem__(self,index):
        """
        Get the item at the given index.

        Args:
            index: int, the index of the item.

        Returns:
            Data: the data object containing x, pos, and y tensors.
        """
        index=index+self.offset

        x=torch.from_numpy(np.random.rand(3,50,50,50))
        y=torch.from_numpy(np.random.rand(3,50,50,50))   
        y=self.bn_y(y.float())
        x=x.float()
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
    train_set=cic_dataset_test(offset=0,maxlen=train_max_len,**kwargs)
    test_set=cic_dataset_test(offset=train_max_len,maxlen=test_max_len,**kwargs)
    train_loader=DataLoader(train_set,batch_size_train,shuffle=True)
    test_loader=DataLoader(test_set,batch_size_test,shuffle=True)
    return train_loader,test_loader