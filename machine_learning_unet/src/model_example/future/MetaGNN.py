# ----------------------------------------------------
# Graph Neural Network architecture
# Author: Pablo Villanueva Domingo
# Last update: 4/22
# ----------------------------------------------------

import torch
from torch.nn import BatchNorm1d
import torch.nn.functional as F
from torch_cluster import knn_graph, radius_graph
from torch.nn import Sequential, Linear, ReLU, ModuleList, Dropout
from torch_geometric.nn import MessagePassing, MetaLayer, LayerNorm,GraphNorm
from torch_scatter import scatter_mean, scatter_sum, scatter_max, scatter_min, scatter_add
from torch_geometric.nn import global_mean_pool, global_max_pool, global_add_pool


# Model for updating edge attritbutes
class EdgeModel(torch.nn.Module):
    def __init__(self, node_in, node_out, edge_in, edge_out, hid_channels,
                 residuals=True,
                 drop_out_p=0.):

        """

        Args:
            node_in:
            node_out:
            edge_in:
            edge_out:
            hid_channels:
            residuals:
            norm:
        """

        super().__init__()

        self.residuals = residuals

        layers = [Linear(2*node_in + edge_in, hid_channels),
                  ReLU(),
                  Dropout(drop_out_p),
                  Linear(hid_channels, hid_channels),
                  ReLU(),
                  Linear(hid_channels, edge_out)]

        self.edge_mlp = Sequential(*layers)

    def forward(self, src, dest, edge_attr, u, batch):
        # src, dest: [E, F_x], where E is the number of edges.
        # edge_attr: [E, F_e]
        # u: [B, F_u], where B is the number of graphs.
        # batch: [E] with max entry B - 1.

        out = torch.cat([dest , src, edge_attr], dim=1)
        # out = torch.cat([src, dest, edge_attr, u[batch]], 1)
        out = self.edge_mlp(out)
        if self.residuals:
            out = out + edge_attr
        return out


# Model for updating node attritbutes
class NodeModel(torch.nn.Module):

    def __init__(self, node_in, node_out, edge_in, edge_out, hid_channels,
                 residuals=True,
                 using_global_var=False,
                 global_var_channel=0,
                 drop_out_p=0.):

        """

        Args:
            node_in:
            node_out:
            edge_in:
            edge_out:
            hid_channels:
            residuals:
            norm:
            using_global_var:
            global_var_channel:
        """

        super().__init__()

        self.residuals = residuals
        self.using_global_var = using_global_var
        layers = [Linear(node_in + 2 * edge_out + global_var_channel, hid_channels),
                  ReLU(),
                  Dropout(drop_out_p),
                  Linear(hid_channels, hid_channels),
                  ReLU(),
                  Linear(hid_channels, node_out),
                  LayerNorm(node_out)]

        self.node_mlp = Sequential(*layers)

    def forward(self, x, edge_index, edge_attr, u, batch):
        # x: [N, F_x], where N is the number of nodes.
        # edge_index: [2, E] with max entry N - 1.
        # edge_attr: [E, F_e]
        # u: [B, F_u]
        # batch: [N] with max entry B - 1.

        row, col = edge_index
        out = edge_attr

        # Multipooling layer
        out2 = scatter_max(out, col, dim=0, dim_size=x.size(0))[0]
        out3 = scatter_mean(out, col, dim=0, dim_size=x.size(0))
        if self.using_global_var:
            out = torch.cat([x, out2, out3, u[batch]], dim=1)
        else:
            out = torch.cat([x, out2, out3], dim=1)

        out = self.node_mlp(out)
        if self.residuals:
            out = out + x
        return out


# First edge model for updating edge attritbutes when no initial node features are provided
class EdgeModelIn(torch.nn.Module):
    def __init__(self, node_in, node_out, edge_in, edge_out, hid_channels,
                 drop_out_p=0.):
        """

        Args:
            node_in:
            node_out:
            edge_in:
            edge_out:
            hid_channels:
            norm:
        """

        super().__init__()

        layers = [Linear(node_in * 2, hid_channels),
                  ReLU(),
                  Dropout(drop_out_p),
                  Linear(hid_channels, hid_channels),
                  ReLU(),
                  Linear(hid_channels, edge_out)]

        self.edge_mlp = Sequential(*layers)

    def forward(self, src, dest, edge_attr, u, batch):
        input_data = torch.cat((dest , src),dim=1)
        out = self.edge_mlp(input_data)

        return out


# First node model for updating node attritbutes when no initial node features are provided
class NodeModelIn(torch.nn.Module):
    def __init__(self, node_in, node_out, edge_in, edge_out,
                 hid_channels,
                 using_global_var=False,
                 global_var_channel=0,
                 drop_out_p=0.
                 ):

        """

        Args:
            node_in:
            node_out:
            edge_in:
            edge_out:
            hid_channels:
            norm:
            using_global_var:
            global_var_channel:
        """

        super().__init__()

        self.using_global_var = using_global_var
        layers = [Linear(2 * edge_out + global_var_channel, hid_channels),
                  ReLU(),
                  Dropout(drop_out_p),
                  Linear(hid_channels, hid_channels),
                  ReLU(),
                  Linear(hid_channels, node_out)]

        self.node_mlp = Sequential(*layers)

    def forward(self, x, edge_index, edge_attr, u, batch):
        row, col = edge_index
        out = edge_attr

        # Multipooling layer
        out2 = scatter_max(out, col, dim=0, dim_size=x.size(0))[0]
        out3 = scatter_mean(out, col, dim=0, dim_size=x.size(0))
        if self.using_global_var:
            out = torch.cat([ out2, out3, u[batch]], dim=1)
        else:
            out = torch.cat([ out2, out3], dim=1)

        out = self.node_mlp(out)

        return out


# Graph Neural Network architecture, based on the Graph Network (arXiv:1806.01261)
# Employing the MetaLayer implementation in Pytorch-Geometric
class MetaGNN(torch.nn.Module):
    def __init__(self, node_features, n_layers,
                 hidden_channels,
                 hid_channels_final,
                 normalization=True,
                 loop=False,
                 dim_out=1,
                 drop_out_p=0.,
                 drop_out_p_final=0.,
                 device=None,
                 empty_edge_input=False,
                 empty_node_input=False,
                 residuals=True,
                 using_global_var=False,
                 using_jump_network=True,
                 global_var_channel_num=0,**kwargs):

        """

        Args:
            node_features:
            n_layers:
            hidden_channels:
            hid_channels_final:
            linkradius:
            normalization:
            dim_out:
            drop_out_p_final:
            empty_edge_input:
            empty_node_input:
            residuals:
            using_global_var:
            global_var_channel:
        """

        super().__init__()

        self.n_layers = n_layers
        self.dim_out = dim_out
        self.using_global_var = using_global_var
        self.global_var_channel_num = global_var_channel_num
        self.loop=loop

        if not device:
            self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device=device

        # Number of input node features (0 if only_positions is used)
        node_in = node_features
        # Input edge features: |p_i-p_j|, p_i*p_j, p_i*(p_i-p_j)
        edge_in = 3
        node_out = hidden_channels
        edge_out = hidden_channels
        hid_channels = hidden_channels
        self.using_jump_network=using_jump_network
        layers = []
        self.normalization=normalization
        self.jump_final_input_channel=0
        # Encoder graph block
        # If use only positions, node features are created from the aggregation of edge attritbutes of neighbors
        if empty_node_input:
            node_model = NodeModelIn(node_in, node_out, edge_in, edge_out, hid_channels,
                                     using_global_var=using_global_var,
                                     global_var_channel=global_var_channel_num,
                                     drop_out_p=drop_out_p)
        else:
            node_model = NodeModel(node_in, node_out, edge_in, edge_out, hid_channels,
                                   residuals=False,
                                   using_global_var=using_global_var,
                                   global_var_channel=global_var_channel_num,
                                   drop_out_p=drop_out_p)
        if empty_edge_input:
            edge_model = EdgeModelIn(node_in, node_out, edge_in, edge_out, hid_channels,
                                     drop_out_p=drop_out_p)
        else:
            edge_model = EdgeModel(node_in, node_out, edge_in, edge_out, hid_channels,
                                   residuals=False,
                                   drop_out_p=drop_out_p)
        inlayer = MetaLayer(node_model=node_model,
                            edge_model=edge_model)
        self.jump_final_input_channel+=node_out

        layers.append(inlayer.to(self.device))

        # Change input node and edge feature sizes
        node_in = node_out
        edge_in = edge_out

        # Hidden graph blocks
        for i in range(n_layers - 1):
            lay = MetaLayer(
                node_model=NodeModel(node_in, node_out, edge_in, edge_out,
                                     hid_channels,
                                     residuals=residuals,
                                     using_global_var=using_global_var,
                                     global_var_channel=global_var_channel_num,
                                     drop_out_p=drop_out_p
                                     ),
                edge_model=EdgeModel(node_in, node_out, edge_in, edge_out,
                                     hid_channels,
                                     residuals=residuals,
                                     drop_out_p=drop_out_p))
            self.jump_final_input_channel+=node_out
            layers.append(lay.to(self.device))

        self.layers = ModuleList(layers)

        final_input=2 * node_out + global_var_channel_num
        if self.using_jump_network:
            final_input=self.jump_final_input_channel*2+global_var_channel_num
        # Final aggregation layer
        self.outlayer = Sequential(Linear(final_input, hid_channels_final),
                                   ReLU(),
                                   Dropout(drop_out_p_final),
                                   Linear(hid_channels_final, hid_channels_final),
                                   ReLU(),
                                   Dropout(drop_out_p_final),
                                   Linear(hid_channels_final, self.dim_out)).to(self.device)

    def forward(self, data):

        x, pos, batch = data.x, data.pos, data.batch
        edge_attr,edge_index=data.edge_attr,data.edge_index
        if self.global_var_channel_num:
            u = data.u

        else:
            u = None


        x=x.to(self.device).to(torch.float)
        edge_attr=edge_attr.to(self.device).to(torch.float)
        edge_index=edge_index.to(self.device)

        # Message passing layers
        jump_input=[]
        for layer in self.layers:
            x, edge_attr, _ = layer(x, edge_index, edge_attr, batch= data.batch)
            if self.normalization:
                x=GraphNorm(len(x[0])).to(self.device)(x,batch=batch).to(self.device)
                mean_pool_temp = global_mean_pool(x, data.batch).to(self.device)
                max_pool_temp = global_max_pool(x, data.batch).to(self.device)
                if self.using_jump_network:
                    jump_input.append(mean_pool_temp)
                    jump_input.append(max_pool_temp)
        
        # Multipooling layer
        mean_pool = global_mean_pool(x, data.batch).to(self.device)
        max_pool = global_max_pool(x, data.batch).to(self.device)
        if not self.using_jump_network:
            if self.global_var_channel_num:
                out = torch.cat([mean_pool, max_pool, u], dim=1)
            else:
                out = torch.cat([ mean_pool, max_pool], dim=1)
        else:
            if self.global_var_channel_num:
                jump_input.append(u)
                out = torch.cat(jump_input, dim=1)
            else:
                out = torch.cat(jump_input, dim=1)

        # Final linear layer
        out = self.outlayer(out.to(self.device))

        return out
