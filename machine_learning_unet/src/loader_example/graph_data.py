import os
import numpy as np
from matplotlib import pyplot as plt

from torch_geometric.data import InMemoryDataset,DataLoader
import torch
from torch_geometric.data import Data,Dataset
from torch_cluster import radius_graph
from collections import Counter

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
from torch_geometric.nn import MessagePassing
from torch_cluster import knn_graph,radius_graph

class GaussianConv(MessagePassing):
    def __init__(self,  sigma, device,aggr='add'):
        super(GaussianConv, self).__init__(aggr=aggr)

        self.sigma = sigma
        self.device=device

    def forward(self, x, edge_index):
        #edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))

        row, col = edge_index
        edge_weight = self.compute_edge_weight(x[row], x[col],edge_index)

        return self.propagate(edge_index, x=x[:,3:], edge_weight=edge_weight)

    def message(self, x_j, edge_weight):
        #print('edge_weight.view(-1, 1).shape: ',edge_weight.view(-1, 1).shape)
        #print('x_j.shape: ',x_j.shape)
        return edge_weight.view(-1, 1) * x_j

    def update(self, aggr_out):
        return aggr_out

    def compute_edge_weight(self, x_i, x_j,edge_index):
        #print('x_i - x_j[0]: ',(x_i - x_j)[1])
        dist = torch.pow(torch.sum(torch.pow(x_i[:,:3] - x_j[:,:3],2),dim=1),0.5)
        #print('dist.mean(): ',dist.mean())
        #print('dist.std(): ',dist.std())
        #print('dist[0]: ',dist[1])
        #print('dist.shape: ',dist.shape)
        weight = torch.exp(-(dist / self.sigma)**2).to(self.device)
        out_degree = torch.zeros(edge_index.max().item() + 1, dtype=torch.float).to(self.device)
        out_degree.index_add_(0, edge_index[0], weight)
        
        # 计算每个边的权重归一化系数
        weight = weight / out_degree[edge_index[0]]

        #print('weight.shape: ',weight.shape)
        #print('weight.mean(): ',weight.mean())
        #print('weight.sum(): ',weight.sum())
        return weight

class GaussianBlur:
    def __init__(self, pos_list, value_list, device,k=None,radius=1,sigma=1):
        self.pos_list = pos_list
        self.value_list = value_list
        self.radius=radius
        self.k = k
        self.sigma=sigma
        self.device=device

    def blur(self):
        x = torch.cat((self.pos_list,self.value_list),dim=1)
        edge_index = self.compute_edge_index()

        conv = GaussianConv(sigma=self.sigma,device=self.device)
        output = conv(x, edge_index)

        return from_numpy(np.array(output.tolist()))

    def compute_edge_index(self):
        pos = self.pos_list
        edge_index = knn_graph(self.pos_list, k=self.k, loop=True) if self.k else radius_graph(pos, r=self.radius,loop=True,max_num_neighbors=4096)
        #print('len(edge_index): ',len(edge_index[0]))
        #print('(len(edge_index)/len(pos_list)): ',(len(edge_index[0])/len(pos))) 
        return edge_index


def create_graph_scale_value(data_pos,scale=0.5,max_num_neighbors=400,):
    #print('start radius_graph...')
    graph=radius_graph(data_pos,r=scale,loop=True,max_num_neighbors=max_num_neighbors)
    #print('radius_graph ok. comcume time: ',time.time()-start)
    #print('graph.shape: ',graph.shape)
    graph_data=graph[0,:].tolist()
    graph_dict_data=Counter(graph_data)
    #print('graph_data[0]: ',graph_data[0])
    #print('graph_dict_data[1]: ',graph_dict_data[1])
    #print('graph_dict_data: ',graph_dict_data)
    return_data=[graph_dict_data[i] for i in range(len(data_pos))]
    
    return np.array(return_data)

class graph_dataset(InMemoryDataset):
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
        super(graph_dataset,self).__init__()
        self.__dict__.update(dataset_kwargs)
        if not dataset_kwargs['device']:
            self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device=dataset_kwargs['device']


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

        pos=torch.from_numpy(np.random.rand(1000,3))
        x=torch.from_numpy(np.random.rand(1000,3))
        y=torch.from_numpy(np.random.rand(1000,3))
        #y=GaussianBlur(pos_list=pos, value_list=y,device=self.device,k=None,radius=self.gauss_sigma,sigma=self.gauss_sigma).blur().float()     
        y=self.bn_y(y.float())
        x=x.float()
        pos=pos.float()
        return Data(x=x,pos=pos,y=y).to(self.device)
        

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
    train_set=graph_dataset(offset=0,maxlen=train_max_len,**kwargs)
    test_set=graph_dataset(offset=train_max_len,maxlen=test_max_len,**kwargs)
    train_loader=DataLoader(train_set,batch_size_train,shuffle=True)
    test_loader=DataLoader(test_set,batch_size_test,shuffle=True)
    return train_loader,test_loader