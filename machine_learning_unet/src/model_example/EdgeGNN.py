import torch
import torch_geometric.nn
from torch.nn import Sequential, Linear, ReLU, ModuleList, Dropout,LeakyReLU
from torch_geometric.nn import MessagePassing, GCNConv, PPFConv, MetaLayer, EdgeConv, LayerNorm,GraphNorm,InstanceNorm,BatchNorm
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool, global_max_pool, global_add_pool
from torch_geometric.data import Data
from torch_cluster import knn_graph, radius_graph
import numpy as np

def get_pooling_layer(layer_type,latent_channels,pooling_k,pooling_min_score):
    if pooling_k:
        if layer_type == 'TopKPooling':
            pooling=torch_geometric.nn.TopKPooling(latent_channels,pooling_k)
        if layer_type == 'SAGPooling':
            pooling=torch_geometric.nn.SAGPooling(latent_channels,pooling_k)
        if layer_type == 'ASAPooling':
            pooling=torch_geometric.nn.ASAPooling(latent_channels,pooling_k,dropout=0.5)
        if layer_type == 'PANPooling':
            pooling=torch_geometric.nn.PANPooling(latent_channels,pooling_k)
    if pooling_min_score:
        if layer_type == 'TopKPooling':
            pooling=torch_geometric.nn.TopKPooling(latent_channels,min_score=pooling_min_score)
        if layer_type == 'SAGPooling':
            pooling=torch_geometric.nn.SAGPooling(latent_channels,min_score=pooling_min_score)
        if layer_type == 'PANPooling':
            pooling=torch_geometric.nn.PANPooling(latent_channels,min_score=pooling_min_score)       
    if layer_type == 'EdgePooling':
        pooling=torch_geometric.nn.EdgePooling(latent_channels+3,dropout=0.5)
    return pooling

def get_bn_layer(batch_norm_gnn,mid_channels):
    if batch_norm_gnn=='LayerNorm':
        bn_layer=LayerNorm(int(mid_channels))
    elif batch_norm_gnn=='BatchNorm':
        bn_layer=BatchNorm(mid_channels)
    elif batch_norm_gnn=='GraphNorm':
        bn_layer=GraphNorm(mid_channels)
    elif batch_norm_gnn=='InstanceNorm':
        bn_layer=InstanceNorm(mid_channels)
    else:
        bn_layer=''
    return bn_layer

def get_relu_layer(ReLU_type):
    if ReLU_type=='ReLU':
        ReLU_layer=ReLU()
    elif ReLU_type=='LeakyReLU':
        ReLU_layer=LeakyReLU(0.1)
    else:
        ReLU_layer=''
    return ReLU_layer

# PointNet layer
class PointNetLayer(MessagePassing):
    def __init__(self, in_channels, mid_channels, out_channels,
                 pos_dim,
                 pos_type='distance_squared',
                 pooling_type='mean',
                 using_pos_as_node_info=False,
                 device=None,
                 residuals=True):

        """

        Args:
            in_channels:
            mid_channels:
            out_channels:
            pos_type:
            pooling_type:
            using_pos_as_node_info:
            drop_out_mid_linear_p:
            normalization:
        """

        # Message passing with pooling_type aggregation.
        super(PointNetLayer, self).__init__(pooling_type)
        # Initialization of the MLP:
        # Here, the number of input features correspond to the hidden node
        # dimensionality plus point dimensionality (=3, or 1 if only modulus is used).
        assert (pos_type in ["distance_squared", "distance", "origin"]), \
            'pos_type must be in !["distance_squared", "distance", "origin"]'
        assert (pooling_type in ["add", "sum", "mean", "min", "max", "mul"]), \
            'pooling_type must be in ["add", "sum" "mean", "min", "max", "mul"])!'
        add_channel_for_pos = 0
        if pos_type == 'distance_squared' or pos_type == 'distance':
            add_channel_for_pos = 1
        if pos_type == 'origin':
            add_channel_for_pos = pos_dim
        if using_pos_as_node_info:
            add_channel_for_pos += pos_dim
        all_layer=[]
        #print('in_channels, add_channel_for_pos, in_channels + add_channel_for_pos:',in_channels, add_channel_for_pos, in_channels + add_channel_for_pos)
        all_layer.append(Linear(in_channels + add_channel_for_pos, mid_channels))
        all_layer.append(Linear(mid_channels, mid_channels))
        all_layer.append(Linear(mid_channels, out_channels))
        self.mlp=ModuleList(all_layer).to(device)   
        
        self.device=device
        self.input = 0.
        self.out_channels = out_channels
        self.pos_type = pos_type
        self.using_pos_as_node_info = using_pos_as_node_info
        self.residuals=residuals

    def forward(self, x, pos, edge_index,batch):
        # Start propagating messages.

        propagate_data=self.propagate(edge_index, x=x, pos=pos)
        if self.residuals and (propagate_data.shape==x.shape):
            return propagate_data+x
        return propagate_data

    def message(self, x_j, pos_j, pos_i):
        # x_j defines the features of neighboring nodes as shape [num_edges, in_channels]
        # pos_j defines the position of neighboring nodes as shape [num_edges, 3]
        # pos_i defines the position of central nodes as shape [num_edges, 3]

        input_rel_pos = pos_j - pos_i  # Compute spatial relation.
        input_rel_pos=input_rel_pos.to(self.device)
        if self.pos_type == 'distance_squared':
            input_rel_pos = input_rel_pos[:, 0] ** 2. + input_rel_pos[:, 1] ** 2.
            input_rel_pos = input_rel_pos.view(input_rel_pos.shape[0], 1)
        if self.pos_type == 'distance':
            input_rel_pos = pow(input_rel_pos[:, 0] ** 2. + input_rel_pos[:, 1] ** 2., 0.5)
            input_rel_pos = input_rel_pos.view(input_rel_pos.shape[0], 1)

        #rel_pos_impor=1+3*(input_rel_pos[:,0]-input_rel_pos.min())/(input_rel_pos.max()-input_rel_pos.min())

        if x_j is not None:
            # In the first layer, we may not have any hidden node features,
            # so we only combine them in case they are present.
            if self.using_pos_as_node_info:
                #for i in range(len(x_j[0])):
                #    x_j[:,i]=x_j[:,i]/rel_pos_impor
                input_data = torch.cat([x_j, pos_i, input_rel_pos], dim=-1)
            else:
                input_data = torch.cat([x_j, input_rel_pos], dim=-1)
        else:
            input_data = input_rel_pos

        self.input = input_data
        
        self.input=self.input.to(self.device)
        for lay in self.mlp:
            #print('now self.input: ',self.input.shape)
            #print('the next layer: ',lay)
            self.input = lay.to(self.device).to(torch.float32)(self.input.to(torch.float32)).to(self.device)
        return self.input


# Edge convolution layer
class EdgeLayer(MessagePassing):
    def __init__(self, in_channels, mid_channels, out_channels,
                 pos_dim,
                 pos_type='distance_squared',
                 pooling_type="mean",
                 using_pos_as_node_info=True,
                 ReLU_type='ReLU',
                 device=None,
                 residuals=True):

        """
        EdgeNet会使用x_j-x_i的数据形式,除此之外与PointNet没有任何区别。

        Args:
            in_channels:
            mid_channels:
            out_channels:
            pos_type:
            pooling_type:
            using_pos_as_node_info:
            drop_out_mid_linear_p:
            normalization:
        """

        super(EdgeLayer, self).__init__(aggr=pooling_type)  # "Max" aggregation.
        self.device=device
        assert (pos_type in ["distance_squared", "distance", "origin"]), \
            'pos_type must be in !["distance_squared", "distance", "origin"]'
        assert (pooling_type in ["add", "sum", "mean", "min", "max", "mul"]), \
            'pooling_type must be in ["add", "sum" "mean", "min", "max", "mul"])!'
        add_channel_for_distance = 0
        if pos_type == 'distance_squared' or pos_type == 'distance':
            add_channel_for_distance = 1
        if pos_type == 'origin':
            add_channel_for_distance = pos_dim
        if using_pos_as_node_info:
            add_channel_for_distance += pos_dim

        #print('in_channels, add_channel_for_pos, in_channels + add_channel_for_pos:',in_channels, add_channel_for_distance, 2*in_channels + add_channel_for_distance)

        all_layer=[]
        all_layer.append(Linear(2 * in_channels + add_channel_for_distance, mid_channels))
        all_layer.append(Linear(mid_channels, mid_channels))
        all_layer.append(Linear(mid_channels, out_channels))
        self.mlp=ModuleList(all_layer).to(device)   
        self.device=device
        self.input = 0.
        self.out_channels = out_channels
        self.pos_type = pos_type
        self.using_pos_as_node_info = using_pos_as_node_info
        self.residuals=residuals

    def forward(self, x, pos, edge_index,batch):
        # x has shape [N, in_channels]
        # edge_index has shape [2, E]
        propagate_data=self.propagate(edge_index, x=x, pos=pos)
        if self.residuals and (propagate_data.shape==x.shape):
            return propagate_data+x
        return propagate_data

    def message(self, x_i, x_j, pos_i, pos_j):
        # x_i has shape [E, in_channels]
        # x_j has shape [E, in_channels]
        input_rel_pos = pos_j - pos_i
        input_rel_pos=input_rel_pos.to(self.device)
        if self.pos_type == 'distance_squared':
            input_rel_pos = input_rel_pos[:, 0] ** 2. + input_rel_pos[:, 1] ** 2.
            input_rel_pos = input_rel_pos.view(input_rel_pos.shape[0], 1)
        if self.pos_type == 'distance':
            input_rel_pos = pow(input_rel_pos[:, 0] ** 2. + input_rel_pos[:, 1] ** 2. ,0.5)
            input_rel_pos = input_rel_pos.view(input_rel_pos.shape[0], 1)

        #rel_pos_impor=1+3*(input_rel_pos[:,0]-input_rel_pos.min())/(input_rel_pos.max()-input_rel_pos.min())
        #print('x_j.shape,rel_pos_impor.shape,pos_i.shape: ',x_j.shape,rel_pos_impor.shape,pos_i.shape,)

        if x_j is not None:
            # In the first layer, we may not have any hidden node features,
            # so we only combine them in case they are present.
            if self.using_pos_as_node_info:
                #for i in range(len(x_j[0])):
                #    x_j[:,i]=x_j[:,i]/rel_pos_impor
                input_data = torch.cat([x_j,x_j-x_i, pos_j - pos_i, input_rel_pos], dim=-1)
            else:
                input_data = torch.cat([x_j,x_j-x_i, input_rel_pos], dim=-1)
        else:
            input_data = input_rel_pos

        #print('self.mlp: ',self.mlp)
        self.input = input_data
        
        self.input=self.input.to(self.device)
        for lay in self.mlp:
            #print('lay: ',lay)
            #print('self.input.shape: ',self.input.shape)
            self.input = lay.to(self.device)(self.input).to(self.device)

        return self.input


class EdgeGNN_global(torch.nn.Module):
    def __init__(self,
                 pos_dim,
                 use_model='EdgeNet',
                 node_features_num=5,
                 n_layers=2,
                 edge_index_select_radius_or_k=8,
                 edge_index_func='knn',
                 hidden_channels=100,
                 latent_channels=50,
                 output_channels_num=7,
                 drop_out_mid_linear_p=0.,
                 drop_out_final_linear_p=0.,
                 ReLU_type='ReLU',
                 loop=False,
                 pos_type='distance_squared',
                 pooling_k_mul=1.5,
                 pooling_type="max",
                 using_pos_as_node_info=False,
                 global_var_channel_num=0,
                 using_pooling='',
                 pooling_k=0.5,
                 pooling_min_score=0,
                 batch_norm_gnn='',
                 device=None,
                 using_jump_network=False,
                 residuals=True,**kwargs):

        """

        Args:
            use_model:
            node_features_num:
            n_layers:
            edge_index_select_radius_or_k:
            edge_index_func:
            hidden_channels:
            latent_channels:
            output_channels_num:
            drop_out_mid_linear_p:
            drop_out_final_linear_p:
            loop:
            pos_type:
            pooling_type:
            using_pos_as_node_info:
            global_var_channel_num:
            normalization:
        """

        super(EdgeGNN_global, self).__init__()

        if 'loss_path' in kwargs.keys():
            self.loss_path=kwargs['loss_path']
        else:
            self.loss_path=None

        # Graph layers
        layers = []
        pool_layers = []

        self.batch_norm_gnn=batch_norm_gnn
        self.using_jump_network=using_jump_network
        in_channels = node_features_num
        if not device:
            self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
            
        else:
            self.device = device

        model_type_list = ['GCN', 'PointNet', 'EdgeNet']
        edge_index_func_list = ['knn', 'radius']
        assert edge_index_func in edge_index_func_list, "edge_index_func must in ['knn','radius']!"
        assert use_model in model_type_list, "use model use in ['GCN','PointNet','EdgeNet']!"
        self.using_pooling = using_pooling
        self.pooling_k=pooling_k
        if self.batch_norm_gnn:
            layers.append(get_bn_layer(batch_norm_gnn,in_channels))
        if using_jump_network:
            final_input_linear_channel_num=0
        for layer_number in range(n_layers):
            lay = None
            if  not layer_number!=n_layers-1:
                batch_norm_gnn=''
            if use_model == "GCN":
                lay = GCNConv(in_channels, latent_channels)

            if use_model == "PointNet":

                lay = PointNetLayer(in_channels, hidden_channels, latent_channels,
                                    pos_dim=pos_dim,
                                    pos_type=pos_type,
                                    pooling_type=pooling_type,
                                    using_pos_as_node_info=using_pos_as_node_info,
                                    drop_out_mid_linear_p=drop_out_mid_linear_p,
                                    ReLU_type=ReLU_type,
                                    batch_norm_gnn=batch_norm_gnn,
                                    device=device,
                                    residuals=residuals
                                    )

            if use_model == "EdgeNet":

                lay = EdgeLayer(in_channels, hidden_channels, latent_channels,
                                pos_dim=pos_dim,
                                pos_type=pos_type,
                                pooling_type=pooling_type,
                                using_pos_as_node_info=using_pos_as_node_info,
                                drop_out_mid_linear_p=drop_out_mid_linear_p,
                                ReLU_type=ReLU_type,
                                batch_norm_gnn=batch_norm_gnn,
                                device=device,
                                residuals=residuals
                                )

            lay = lay.to(self.device)
            layers.append(lay)
            if self.using_pooling:
                assert using_pooling in ['TopKPooling', 'SAGPooling', 'ASAPooling','EdgePooling',
                                        'PANPooling'], "using_pooling in ['TopKPooling','SAGPooling','ASAPooling','EdgePooling','PANPooling']!"

                pooling=get_pooling_layer(using_pooling,latent_channels=latent_channels,pooling_k=self.pooling_k,pooling_min_score=pooling_min_score)
                pool_layers.append(pooling.to(self.device))
            
            in_channels = latent_channels
            if using_jump_network:
                final_input_linear_channel_num+=latent_channels
            hidden_channels=int(hidden_channels*pooling_k_mul)
            latent_final_channels=latent_channels
            latent_channels=int(latent_channels*pooling_k_mul)

        self.layers = ModuleList(layers)
        self.pool_layers=ModuleList(pool_layers)
        latent_channels=latent_final_channels
        if using_jump_network:
            latent_channels=final_input_linear_channel_num
        lin_input = latent_channels * 2 + global_var_channel_num


        if ReLU_type=='ReLU':
            ReLU_layer=ReLU()
        elif ReLU_type=='LeakyReLU':
            ReLU_layer=LeakyReLU(0.1)


        self.lin =[]
        self.lin.append(Linear(lin_input, int(lin_input/4)))
        if self.batch_norm_gnn:
            self.lin.append(get_bn_layer(self.batch_norm_gnn,(int(lin_input/4))))
        if ReLU_type:
            self.lin.append(ReLU_layer)
        self.lin.append(Dropout(drop_out_final_linear_p))
        self.lin.append(Linear(int(lin_input/4), int(lin_input/4)))
        if self.batch_norm_gnn:
            self.lin.append(get_bn_layer(self.batch_norm_gnn,(int(lin_input/4))))
        if ReLU_type:
            self.lin.append(ReLU_layer)
        self.lin.append(Dropout(drop_out_final_linear_p))
        self.lin.append(Linear(int(lin_input/4), int(output_channels_num)))
        self.lin=ModuleList(self.lin)

        self.pooled = 0.
        self.h = 0.
        self.loop = loop
        if use_model == "PointNet" or use_model == "GCN":    self.loop = True
        self.use_model = use_model
        self.global_var_channel_num = global_var_channel_num
        self.latent_channels=latent_channels
        self.edge_index_func = edge_index_func
        self.edge_index_select_radius_or_k = edge_index_select_radius_or_k
        self.node_features_num=node_features_num

   


    def forward(self, data):
        data = data.to(self.device)
        if self.global_var_channel_num:
            x,pos, batch, u = data.x, data.pos, data.batch, data.u
        else:
            x,pos, batch =  data.x,data.pos, data.batch
            u = None
        
        pos,batch=pos.to(self.device),batch.to(self.device)
        x=x.float().to(self.device)
        # Get edges using positions by computing the kNNs or the neighbors within a radius
        if self.edge_index_func == 'knn':
            edge_index = knn_graph(pos, k=self.edge_index_select_radius_or_k, batch=batch, loop=self.loop)
        if self.edge_index_func == 'radius':
            edge_index = radius_graph(pos, r=self.edge_index_select_radius_or_k, batch=batch, loop=self.loop,max_num_neighbors=14)
        edge_index = edge_index.to(self.device)

        # Start message passing
        if self.using_jump_network:
            new_pool_global=[]
        for i in range(len(self.layers)):
            layer=self.layers[i]
            layer=layer.float().to(self.device)

            #print('now x.shape: ',x.shape)
            #print('the next layer: ',layer)
            
            if i==0 and self.batch_norm_gnn:
                x=layer(x)
                continue
            if self.use_model in ["PointNet", "EdgeNet"]:
                x = layer(x=x, pos=pos, edge_index=edge_index,batch=batch)
            if self.use_model == "GCN":
                x,edge_index=x.to(self.device),edge_index.to(self.device)
                x = layer(x=x, edge_index=edge_index)
            #print('before pooling shape: ',x.shape)
            if self.using_pooling:
                pool_layer=self.pool_layers[i-1]
                if self.using_pooling in ['TopKPooling','SAGPooling']:
                    x, edge_index, _, batch, perm, _ = pool_layer(x=x,edge_index=edge_index,batch=batch)
                    pos=pos[perm]
                if self.using_pooling=='ASAPooling':
                    x, edge_index, _, batch, perm = pool_layer(x=x,edge_index=edge_index,batch=batch)
                    pos=pos[perm]
                if self.using_pooling=='EdgePooling':
                    x_chan_num=x.shape[1]
                    x=torch.cat((x,pos),dim=1)
                    #print(x.shape)
                    x, edge_index, batch,_=pool_layer(x=x,edge_index=edge_index,batch=batch)
                    x,pos=x[:,:x_chan_num],x[:,x_chan_num:]
            #print('after pooling shape: ',x.shape)
            if self.using_jump_network:
                new_pool_global.append(global_mean_pool(x,batch))
                new_pool_global.append(global_max_pool(x,batch))
                #print('x_shape:',x.shape)
            # print('self.layers'+str(i)+' shape: ',x.shape)

        # Mix different global pooling layers
        #add_pool = global_add_pool(x, batch)  # [num_examples, hidden_channels]

        if not self.using_jump_network:
            mean_pool = global_mean_pool(x, batch)
            max_pool = global_max_pool(x, batch)
        
            if self.global_var_channel_num:
                self.pooled = torch.cat([ mean_pool, max_pool, u], dim=1)
            else:
                self.pooled = torch.cat([ mean_pool, max_pool], dim=1)
        else:
            self.pooled=torch.cat(new_pool_global,dim=1)
        self.pooled = self.pooled.to(self.device)
        # Final linear layer
        # print('final layer shape : ',self.pooled.shape)
        for lay_fi in self.lin:
            #print('now self.pooled.shape: ',self.pooled.shape)
            #print('the next lay_fi: ',lay_fi)
            self.pooled=lay_fi.to(self.device)(self.pooled)
        return self.pooled


class EdgeGNN_graph(torch.nn.Module):
    def __init__(self,pos_dim,
                 node_features_num=5,
                 output_channels_num=7,
                 use_model='EdgeNet',
                 n_layers=2,
                 edge_index_select_radius_or_k=8,
                 edge_index_func='knn',
                 hidden_channels=100,
                 latent_channels=50,
                 drop_out_mid_linear_p=0.,
                 ReLU_type='ReLU',
                 loop=False,
                 pos_type='distance_squared',
                 pooling_type="max",
                 using_pos_as_node_info=False,
                 global_var_channel_num=0,
                 batch_norm_gnn='',
                 device=None,
                 drop_out_final_linear_p=0.5,
                 residuals=True,
                 using_jump_network=True):

        """

        Args:
            use_model:
            node_features_num:
            n_layers:
            edge_index_select_radius_or_k:
            edge_index_func:
            hidden_channels:
            latent_channels:
            output_channels_num:
            drop_out_mid_linear_p:
            drop_out_final_linear_p:
            loop:
            pos_type:
            pooling_type:
            using_pos_as_node_info:
            global_var_channel_num:
            normalization:
        """

        super(EdgeGNN_graph, self).__init__()

        # Graph layers
        layers = []

        self.using_jump_network=using_jump_network
        self.batch_norm_gnn=batch_norm_gnn
        in_channels = node_features_num
        if not device:
            self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
            
        else:
            self.device = device

        model_type_list = ['GCN', 'PointNet', 'EdgeNet']
        edge_index_func_list = ['knn', 'radius']
        assert edge_index_func in edge_index_func_list, "edge_index_func must in ['knn','radius']!"
        assert use_model in model_type_list, "use model use in ['GCN','PointNet','EdgeNet']!"
        if self.batch_norm_gnn:
            layers.append(get_bn_layer(batch_norm_gnn,in_channels))
        final_input_linear_channel_num=0
        for layer_number in range(n_layers):
            lay = None
            if  layer_number==n_layers-1 and not using_jump_network:
                batch_norm_gnn=''
                latent_channels=output_channels_num
                drop_out_mid_linear_p=drop_out_final_linear_p
                ReLU_type=''
            this_residuals=False if layer_number==0 else residuals
            if use_model == "GCN":
                lay = GCNConv(in_channels, latent_channels)

            if use_model == "PointNet":

                lay = PointNetLayer(in_channels, hidden_channels, latent_channels,
                                    pos_dim=pos_dim,
                                    pos_type=pos_type,
                                    pooling_type=pooling_type,
                                    using_pos_as_node_info=using_pos_as_node_info,
                                    device=device,
                                    residuals=this_residuals
                                    )

            if use_model == "EdgeNet":

                lay = EdgeLayer(in_channels, hidden_channels, latent_channels,
                                pos_dim=pos_dim,
                                pos_type=pos_type,
                                pooling_type=pooling_type,
                                using_pos_as_node_info=using_pos_as_node_info,
                                device=device,
                                residuals=this_residuals
                                )

            lay = lay.to(self.device)
            layers.append(lay)
            if batch_norm_gnn:
                layers.append(get_bn_layer(batch_norm_gnn,latent_channels))

            if ReLU_type:
                layers.append(get_relu_layer(ReLU_type=ReLU_type))

            layers.append(Dropout(drop_out_mid_linear_p))

            in_channels = latent_channels
            if using_jump_network:
                final_input_linear_channel_num+=latent_channels
        
        if using_jump_network:

            batch_norm_gnn=''
            latent_channels=output_channels_num
            drop_out_mid_linear_p=drop_out_final_linear_p
            
            latent_channels=final_input_linear_channel_num
            lay = None
                        
            if use_model == "GCN":
                lay = GCNConv(in_channels, latent_channels)

            if use_model == "PointNet":

                lay = PointNetLayer(latent_channels, latent_channels, output_channels_num,
                                    pos_type=pos_type,
                                    pooling_type=pooling_type,
                                    using_pos_as_node_info=using_pos_as_node_info,
                                    device=device,
                                    residuals=residuals,
                                    pos_dim=pos_dim,
                                    )

            if use_model == "EdgeNet":

                lay = EdgeLayer(latent_channels, latent_channels, output_channels_num,
                                pos_type=pos_type,
                                pooling_type=pooling_type,
                                using_pos_as_node_info=using_pos_as_node_info,
                                device=device,
                                residuals=residuals,
                                pos_dim=pos_dim,
                                )

            lay = lay.to(self.device)
            layers.append(lay)
        
        self.layers = ModuleList(layers)

        self.pooled = 0.
        self.h = 0.
        self.loop = loop
        if use_model == "PointNet" or use_model == "GCN":    self.loop = True
        self.use_model = use_model
        self.global_var_channel_num = global_var_channel_num
        self.latent_channels=latent_channels
        self.edge_index_func = edge_index_func
        self.edge_index_select_radius_or_k = edge_index_select_radius_or_k
        self.node_features_num=node_features_num

   


    def forward(self, data):
        data = data.to(self.device)
        if self.global_var_channel_num:
            x,pos, batch, u = data.x, data.pos, data.batch, data.u
        else:
            x,pos, batch =  data.x,data.pos, data.batch
            u = None
        

        pos,batch=pos.to(self.device),batch.to(self.device)
        x=x.to(self.device)
        # Get edges using positions by computing the kNNs or the neighbors within a radius
        if self.edge_index_func == 'knn':
            edge_index = knn_graph(pos, k=self.edge_index_select_radius_or_k, batch=batch, loop=self.loop)
        if self.edge_index_func == 'radius':
            edge_index = radius_graph(pos, r=self.edge_index_select_radius_or_k, batch=batch, loop=self.loop,max_num_neighbors=14)
        edge_index = edge_index.to(self.device)
        # Start message passing

        new_x=[]
        #x=BatchNorm(len(x[0])).to(self.device)(x.to(self.device))
        for i in range(len(self.layers)):
            if i==len(self.layers)-1 and self.using_jump_network:
                x=torch.cat(new_x,dim=1)
            layer=self.layers[i]
            #print('x.shape: ',x.shape)
            #print('now layer: ',layer)
            layer=layer.to(self.device)
            if layer._get_name() in ['GraphNorm','InstanceNorm','LayerNorm','BatchNorm']:
                x=layer(x,batch=batch)
                continue
            if layer._get_name()=='ReLU':
                x=layer(x)
                continue
            if layer._get_name()=='Dropout':
                x=layer(x)
                continue
            if self.use_model in ["PointNet", "EdgeNet"]:
                x = layer(x=x, pos=pos, edge_index=edge_index,batch=batch)
            if self.use_model == "GCN":
                x,edge_index=x.to(self.device),edge_index.to(self.device)
                x = layer(x=x, edge_index=edge_index)
            
            if self.using_jump_network and i !=len(self.layers)-1:
                new_x.append(x)

        return x
