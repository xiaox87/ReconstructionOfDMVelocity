import os
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch import from_numpy
import torch

import sys
sys.path.append('/Raid6/1b/xiaoxu/recon_vel/data_create/')

from cic_dataloader import load_cic

class cic_dataset(Dataset):
    def __init__(self, **dataset_kwargs):
        """
        Initialize the CIC dataset for cosmic growth data.
        
        Args:
            **dataset_kwargs: Dictionary containing dataset configuration parameters.
                Required keys:
                - offset (int): Offset value to be added to indices
                - maxlen (int): Maximum length of the dataset
                - device (torch.device): Device for tensor operations
                
                Additional parameters:
                - in_path (list): Input data paths
                - out_path (list): Output data paths  
                - bn_num_y, bn_num_x: Batch normalization numbers
                - bn_type_y, bn_type_x: Batch normalization types
        """
        # Validate required parameters
        required_keys = ['offset', 'maxlen']
        for key in required_keys:
            assert key in dataset_kwargs.keys(), f'Dataset must contain {key}, but found {list(dataset_kwargs.keys())}!'
        
        super(cic_dataset, self).__init__()
        self.__dict__.update(dataset_kwargs)
        
        # Set device (GPU if available, otherwise CPU)
        if not dataset_kwargs.get('device'):
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = dataset_kwargs['device']

        # Initialize batch normalization parameters as lists if they are not already
        if not isinstance(self.bn_num_y, list):
            self.bn_num_y = [self.bn_num_y for _ in range(11)]
        if not isinstance(self.bn_type_y, list):
            self.bn_type_y = [self.bn_type_y for _ in range(11)]
        if not isinstance(self.bn_num_x, list):
            self.bn_num_x = [self.bn_num_x for _ in range(11)]
        if not isinstance(self.bn_type_x, list):
            self.bn_type_x = [self.bn_type_x for _ in range(11)]
            
        self.debug = False

    def bn_data(self, data, bn_num, bn_type):
        """
        Apply batch normalization to input data.
        
        Args:
            data (torch.Tensor): Input tensor to normalize
            bn_num (float): Normalization factor
            bn_type (str): Type of normalization ('divide' or 'log')
            
        Returns:
            torch.Tensor: Normalized tensor
            
        Raises:
            AssertionError: If bn_type is not 'divide' or 'log'
        """
        assert bn_type in ['divide', 'log'], f"bn_type must be 'divide' or 'log', but got '{bn_type}'!"
        
        if bn_type == 'divide':
            return data / bn_num
        elif bn_type == 'log':
            return torch.log(torch.abs(data)) * torch.sign(data) / bn_num

    def restore_data(self, data, bn_num, bn_type):
        """
        Restore data from batch normalization.
        
        Args:
            data (torch.Tensor): Normalized tensor to restore
            bn_num (float): Normalization factor used originally
            bn_type (str): Type of normalization ('divide' or 'log')
            
        Returns:
            torch.Tensor: Restored tensor
            
        Raises:
            AssertionError: If bn_type is not 'divide' or 'log'
        """
        assert bn_type in ['divide', 'log'], f"bn_type must be 'divide' or 'log', but got '{bn_type}'!"
        
        if bn_type == 'divide':
            return data * bn_num
        elif bn_type == 'log':
            return torch.exp(torch.abs(data) * bn_num) * torch.sign(data)

    def get_data(self, index, path_dict, get_validate_save_path=False):
        """
        Load data from file based on path configuration.
        
        Args:
            index (int): Data index to load
            path_dict (dict): Path configuration dictionary
            get_validate_save_path (bool): If True, return path instead of loading data
            
        Returns:
            numpy.ndarray: Loaded data array, or str if get_validate_save_path is True
        """
        print_load_path_info = True
        path_dict['load_index_max'] = self.load_index_max
        path_dict['load_index'] = index

        # Handle machine learning root path
        if path_dict['root_path'] in ['<ml_root_path>', '<ml_root_path_noise>'] or get_validate_save_path:
            weight_type_str = '' if self.masstype is None else '_' + self.masstype
            
            if path_dict['root_path'] == '<ml_root_path>':
                path_dict['root_path'] = self.root_path.replace('nbodykit', 'machine_learning' + weight_type_str).replace('pylians', 'machine_learning').replace('validate', 'validate_ml' + weight_type_str)
            else:  # '<ml_root_path_noise>'
                path_dict['root_path'] = self.root_path.replace('nbodykit', 'machine_learning_sparse_noise' + weight_type_str).replace('pylians', 'machine_learning').replace('validate', 'validate_ml' + weight_type_str)

            # Handle velocity/momentum data path
            if path_dict['delta_or_vel_mo'] == 'vel_mo':
                save_path_vel_mo = path_dict['root_path'] + os.sep + path_dict['load_dmh_dmp_type']
                
                if path_dict['vel_or_mo'] == '<vel_or_mo>':
                    path_dict['vel_or_mo'] = self.vel_or_mo
                    
                save_path_vel_mo = save_path_vel_mo + '_' + path_dict['vel_or_mo'] + '.npy'
                
                # Handle indexed file structure
                load_index, load_index_max = path_dict['load_index'], path_dict['load_index_max']
                if load_index is not None and load_index_max is not None:
                    save_path_vel_mo = save_path_vel_mo.replace('.npy', str(load_index_max) + os.sep + str(load_index) + '.npy')
                
                if print_load_path_info and self.debug:
                    print('Loading velocity/momentum data from:', save_path_vel_mo)
                    
                if not get_validate_save_path:
                    return np.load(save_path_vel_mo)
                else:
                    return save_path_vel_mo

            # Handle delta data path for validation
            if get_validate_save_path and path_dict['delta_or_vel_mo'] == 'delta':
                path_dict.pop('delta_or_vel_mo')
                
                if path_dict['masstype'] == '<masstype>':
                    path_dict['weight_type'] = self.masstype
                else:
                    path_dict['weight_type'] = path_dict['masstype']
                    
                path_dict.pop('masstype')
                return load_cic.get_cic_delta_path(**path_dict)
                
        elif path_dict['root_path'] == '<root_path>':
            path_dict['root_path'] = self.root_path
        else:
            print(f"Unexpected root_path: {path_dict['root_path']}")
            assert False, "Invalid root_path configuration"

        # Set weight type for mass data
        if path_dict['masstype'] == '<masstype>':
            path_dict['weight_type'] = self.masstype
        else:
            path_dict['weight_type'] = path_dict['masstype']
            
        path_dict.pop('masstype')

        if self.debug and False:
            print('Current path_dict:', path_dict)

        # Load data based on type
        if path_dict['delta_or_vel_mo'] == 'delta':
            path_dict.pop('delta_or_vel_mo')
            return np.array([load_cic.load_cic_delta(**path_dict)])
        elif path_dict['delta_or_vel_mo'] == 'vel_mo':
            path_dict.pop('delta_or_vel_mo')
            
            if path_dict['vel_or_mo'] == '<vel_or_mo>':
                path_dict['vel_or_mo'] = self.vel_or_mo
                
            return load_cic.load_cic_vel_mo(**path_dict)

    def get_abs_len_and_angle_tensor(self, tensor_y_local):
        """
        Convert velocity tensor to magnitude and angle representation.
        
        Args:
            tensor_y_local (numpy.ndarray): Input velocity tensor of shape (3, H, W, D)
            
        Returns:
            numpy.ndarray: Concatenated tensor of magnitude and angles, shape (4, H, W, D)
        """
        assert len(tensor_y_local.shape) == 4, f"Expected 4D tensor, but got shape {tensor_y_local.shape}"
        
        tensor_y_local = np.array(tensor_y_local)
        shape_angle = np.array(tensor_y_local.shape)
        tensor_angle = np.zeros(shape_angle)
        
        # Calculate magnitude
        tensor_abs_len = np.power(np.power(tensor_y_local, 2).sum(axis=0)[None], 0.5)

        if self.debug:
            print('____________Original Data Information__________________________')
            print(f"tensor_y_local - mean: {tensor_y_local.mean():.6f}, std: {tensor_y_local.std():.6f}")
            print(f"tensor_y_local - min: {tensor_y_local.min():.6f}, max: {tensor_y_local.max():.6f}")
            
            for i in range(3):
                print(f"tensor_y_local[{i}] - mean: {tensor_y_local[i].mean():.6f}, std: {tensor_y_local[i].std():.6f}")
                print(f"tensor_y_local[{i}] - min: {tensor_y_local[i].min():.6f}, max: {tensor_y_local[i].max():.6f}")

            print('____________Magnitude and Angle Conversion______________')
            print(f"tensor_abs_len - mean: {tensor_abs_len.mean():.6f}, std: {tensor_abs_len.std():.6f}")
            print(f"tensor_abs_len - min: {tensor_abs_len.min():.6f}, max: {tensor_abs_len.max():.6f}")

        # Calculate angles (direction cosines)
        for i in range(3):
            tensor_angle[i] = tensor_y_local[i] / (tensor_abs_len[0] + 1e-5)  # Add epsilon to avoid division by zero
            
            if self.debug:
                print(f"tensor_angle[{i}] - mean: {tensor_angle[i].mean():.6f}, std: {tensor_angle[i].std():.6f}")
                print(f"tensor_angle[{i}] - min: {tensor_angle[i].min():.6f}, max: {tensor_angle[i].max():.6f}")

        return np.concatenate([tensor_abs_len, tensor_angle], axis=0)

    def restore_abs_len_and_angle_tensor(self, tensor_y_len_angle):
        """
        Restore velocity tensor from magnitude and angle representation.
        
        Args:
            tensor_y_len_angle (torch.Tensor or numpy.ndarray): Tensor containing magnitude and angles
            
        Returns:
            numpy.ndarray: Restored velocity tensor
        """
        assert len(tensor_y_len_angle.shape) == 4, f"Expected 4D tensor, but got shape {tensor_y_len_angle.shape}"
        
        # Convert to numpy if it's a torch tensor
        if isinstance(tensor_y_len_angle, torch.Tensor):
            tensor_y_len_angle = tensor_y_len_angle.detach().cpu().numpy()
            
        # Extract angles from the tensor
        data_y_angle = self.get_abs_len_and_angle_tensor(tensor_y_len_angle[1:])[1:]
        
        if self.debug:
            print('_________________Restore from Magnitude and Angle_______________')
            for i in range(3):
                print(f"data_y_angle[{i}] - mean: {data_y_angle[i].mean():.6f}, std: {data_y_angle[i].std():.6f}")
                print(f"data_y_angle[{i}] - min: {data_y_angle[i].min():.6f}, max: {data_y_angle[i].max():.6f}")

        # Restore original velocity components
        return_data = np.empty(data_y_angle.shape)
        data_y_len_restore = tensor_y_len_angle[0]

        if self.debug and False:
            print(f"data_y_len_restore - mean: {data_y_len_restore.mean():.6f}, std: {data_y_len_restore.std():.6f}")
            print(f"data_y_len_restore - min: {data_y_len_restore.min():.6f}, max: {data_y_len_restore.max():.6f}")
            print(f"return_data.shape: {return_data.shape}")
            print(f"data_y_len_restore.shape: {data_y_len_restore.shape}")

        # Reconstruct velocity components
        for j in range(3):
            return_data[j] = data_y_len_restore * data_y_angle[j]
            
        if self.debug and False:
            print('_________________Restored Tensor Information____________________________')
            print(f"return_data - mean: {return_data.mean():.6f}, std: {return_data.std():.6f}")
            print(f"return_data - min: {return_data.min():.6f}, max: {return_data.max():.6f}")
            for i in range(3):
                print(f"return_data[{i}] - mean: {return_data[i].mean():.6f}, std: {return_data[i].std():.6f}")
                print(f"return_data[{i}] - min: {return_data[i].min():.6f}, max: {return_data[i].max():.6f}")
                
        return return_data

    def __getitem__(self, index, load_lv=False):
        """
        Get data item at specified index.
        
        Args:
            index (int): Index of the data item
            load_lv (bool): Whether to load additional validation data
            
        Returns:
            tuple: (x_tensor, y_tensor) or (x_tensor, y_tensor, lv_tensor, ml_tensor) if load_lv is True
        """
        index = index + self.offset
        all_x = []
        all_y = []
        
        if self.debug:
            print('_____________________________Loading input data (x)..._____________________________')
            
        # Load input data
        for ix in range(len(self.in_path)):
            temp_x = self.get_data(index, self.in_path[ix].copy())
            if self.debug and 1:
                print(f'temp_x - mean: {temp_x.mean():.6f}, std: {temp_x.std():.6f}')
                print(f"temp_x.shape: {temp_x.shape}")
            all_x.append(temp_x)
            
        if self.debug:
            print('_____________________________Loading output data (y)..._____________________________')
            
        # Load output data
        for iy in range(len(self.out_path)):
            temp_y = self.get_data(index, self.out_path[iy].copy())
            
            # Convert to magnitude-angle representation if configured
            if hasattr(self, 'seperate_y_abs_angle'):
                if (not load_lv) and self.seperate_y_abs_angle and self.out_path[iy].copy()["delta_or_vel_mo"] == "vel_mo":
                    temp_y = self.get_abs_len_and_angle_tensor(temp_y)
                    
            if self.debug and 1:
                print(f'temp_y - mean: {temp_y.mean():.6f}, std: {temp_y.std():.6f}')
                print(f"temp_y.shape: {temp_y.shape}")
            all_y.append(temp_y)
            
        # Load additional validation data if requested
        if load_lv:
            all_lv = []
            all_ml = []
            
            if self.debug:
                print('_____________________________Loading validation data (lv)..._____________________________')
                
            for ilv in range(len(self.lv_path)):
                temp_lv = self.get_data(index, self.lv_path[ilv].copy())
                if self.debug and 0:
                    print(f'temp_lv - mean: {temp_lv.mean():.6f}, std: {temp_lv.std():.6f}')
                all_lv.append(temp_lv)
                
            # Load machine learning validation data
            for iml in range(len(self.out_path)):
                temp_ml_path = self.out_path[iml].copy()
                temp_ml_path['root_path'] = "<ml_root_path>"
                temp_ml = self.get_data(index, temp_ml_path)
                all_ml.append(temp_ml)
                
            return [
                np.concatenate(all_x, axis=0).astype(np.float64),
                np.concatenate(all_y, axis=0).astype(np.float64),
                np.concatenate(all_lv, axis=0).astype(np.float64),
                np.concatenate(all_ml, axis=0).astype(np.float64),
            ]
            
        # Convert to PyTorch tensors
        x = torch.from_numpy(np.concatenate(all_x, axis=0)).float().to(self.device)
        y = torch.from_numpy(np.concatenate(all_y, axis=0)).float().to(self.device)

        # Apply batch normalization
        for ix in range(len(x)):
            x[ix] = self.bn_data(x[ix], self.bn_num_x[ix], self.bn_type_x[ix])
        for iy in range(len(y)):
            y[iy] = self.bn_data(y[iy], self.bn_num_y[iy], self.bn_type_y[iy])

        if True and self.debug:
            print('#################### Data Statistics After Loading ####################')
            for i in range(len(y)):
                print(f'y[{i}].std(): {y[i].std():.6f}')
            for i in range(len(x)):
                print(f'x[{i}].std(): {x[i].std():.6f}')
                
        if self.debug and False:
            print('Data loading completed.')
            
        return x, y

    def restore_data_y_forward(self, data_y):
        """
        Restore output data from normalized form to original scale.
        
        Args:
            data_y (torch.Tensor): Normalized output data
            
        Returns:
            numpy.ndarray: Restored output data in original scale
        """
        # Reverse batch normalization
        for iy in range(len(data_y)):
            data_y[iy] = self.restore_data(data_y[iy], self.bn_num_y[iy], self.bn_type_y[iy])
            
        data_y = data_y.detach().cpu().numpy()
        
        # Restore from magnitude-angle representation if configured
        if hasattr(self, 'seperate_y_abs_angle'):
            if self.seperate_y_abs_angle:
                return self.restore_abs_len_and_angle_tensor(data_y)
                
        if self.debug and True:
            print(f'restored data_y - mean: {data_y.mean():.6f}, std: {data_y.std():.6f}')
            
        return data_y

    def __len__(self):
        """Return the length of the dataset."""
        return self.maxlen


def get_dataloader(batch_size_train=1, batch_size_test=1, train_max_len=100, test_max_len=7, **kwargs):
    """
    Create data loaders for training and testing.
    
    Args:
        batch_size_train (int): Batch size for training data loader. Default is 1.
        batch_size_test (int): Batch size for testing data loader. Default is 1.
        train_max_len (int): Maximum number of training samples. Default is 100.
        test_max_len (int): Maximum number of testing samples. Default is 7.
        **kwargs: Additional keyword arguments passed to cic_dataset.
        
    Returns:
        tuple: (train_loader, test_loader) PyTorch DataLoader instances
    """
    train_set = cic_dataset(offset=0, maxlen=train_max_len, **kwargs)
    test_set = cic_dataset(offset=train_max_len, maxlen=test_max_len, **kwargs)
    
    train_loader = DataLoader(train_set, batch_size_train, shuffle=True)
    test_loader = DataLoader(test_set, batch_size_test, shuffle=True)
    
    return train_loader, test_loader