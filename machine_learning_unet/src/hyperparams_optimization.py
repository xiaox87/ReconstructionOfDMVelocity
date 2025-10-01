import sys
sys.path.append('src')
from training import Training
import torch
import optuna
import time
import os
import numpy as np
import datetime
import pickle as pkl
import json

from config import global_config


class hyperparam_optim:
    """
    Hyperparameter optimization class using Optuna framework.
    
    This class automates the process of finding optimal hyperparameters for machine learning models.
    Users only need to modify the parameter search space in the optim_object method.
    Refer to optim_graphGNN and optim_Unet3d for examples of defining hyperparameter spaces.
    """

    def __init__(self, global_config_json_path, **hyperparam_config):
        """
        Initialize the hyperparameter optimization class.

        Args:
            global_config_json_path (str): Path to the global configuration JSON file
            **hyperparam_config: Dictionary containing hyperparameter optimization settings:
                - n_trials (int): Number of optimization trials to run (default: 999)
                - calculate_loss_type (str): Loss calculation method - 'final_average', 'sum_average', or 'decay_rate'
                - using_test_as_criterion (bool): Whether to use test loss as optimization criterion
                - using_train_as_criterion (bool): Whether to use train loss as optimization criterion  
                - using_time_as_criterion (bool): Whether to consider training time in optimization
                - calculate_loss_final_epochs_num (int): Number of final epochs for loss calculation
                - study_name (str): Name identifier for the Optuna study
                - model_name (str): Model name determining which hyperparameter space to use
                - sampler (str): Optuna sampler type (default: 'TPEsampler')
                - loss_path (str): Directory path for saving loss logs and results
                - storage_path (str): Database URL for Optuna storage
        """
        # Validate loss calculation type
        valid_loss_types = ['sum_average', 'final_average', 'decay_rate']
        assert hyperparam_config['calculate_loss_type'] in valid_loss_types, \
            f"calculate_loss_type must be one of {valid_loss_types}!"
        
        # Ensure at least one criterion is enabled
        assert hyperparam_config['using_test_as_criterion'] or hyperparam_config['using_train_as_criterion'], \
            "At least one of using_test_as_criterion or using_train_as_criterion must be True!"
        
        self.device = global_config.device
        self.__dict__.update(hyperparam_config)
        self.debug_loss_path = self.loss_path
        self.this_trial_time = 0
        self.global_config = global_config(global_config_json_path)
        
        # Initialize Optuna sampler
        if hyperparam_config['sampler'] == 'TPEsampler':
            self.sampler = optuna.samplers.TPESampler()

    def __save_the_log(self, data: str, txt_name):
        """
        Save log data to a text file.

        Args:
            data (str): Log data to be saved (string or list of strings)
            txt_name (str): Target text file name or path
        """
        # Ensure file has .txt extension
        if '.txt' not in txt_name:
            txt = txt_name + '.txt'
        else:
            txt = txt_name
            
        # Create directory if it doesn't exist
        if not os.path.exists(os.path.split(txt)[0]):
            os.makedirs(os.path.split(txt)[0])
            
        # Create file if it doesn't exist
        if not os.path.exists(txt):
            with open(txt, 'w'):
                pass
                
        # Append data to file
        with open(txt, 'a', encoding='utf-8') as f:
            if isinstance(data, str):
                f.write(data + '\n')
            elif isinstance(data, list):
                for item in data:
                    f.write(item + '\n')
            else:
                print(f'Error saving log: type {type(data)} is not supported')

    def __calculate_optim_loss(self, loss_train, loss_test, consume_time):
        """
        Calculate the optimization objective loss from training results.

        Args:
            loss_train (list): Training loss values across epochs
            loss_test (list): Testing loss values across epochs  
            consume_time (float): Total training time consumed

        Returns:
            float: Combined optimization loss value
        """
        def calculate_loss_func(loss_list):
            """
            Calculate representative loss from loss history based on configured method.

            Args:
                loss_list (list): List of loss values

            Returns:
                float: Calculated representative loss
            """
            if self.calculate_loss_type == 'sum_average':
                return np.array(loss_list).mean()
            elif self.calculate_loss_type == 'final_average':
                final_epochs = loss_list[-self.calculate_loss_final_epochs_num:]
                return np.array(final_epochs).mean()
            elif self.calculate_loss_type == 'decay_rate':
                arr1 = np.array(loss_list[-self.calculate_loss_final_epochs_num:-1])
                arr2 = np.array(loss_list[-self.calculate_loss_final_epochs_num + 1:])
                return (arr1 / arr2).mean()

        return_loss = 0.0
        
        # Combine losses based on enabled criteria
        if self.using_train_as_criterion:
            return_loss += calculate_loss_func(loss_train) * 0.2
        if self.using_test_as_criterion:
            return_loss += calculate_loss_func(loss_test)
        if self.using_time_as_criterion:
            # Penalize longer training times
            return_loss += np.exp(float(consume_time) / 100000)
            
        return return_loss

    def optim_graphGNN(self, trial=None):
        """
        Define hyperparameter search space for Graph Neural Network models.

        Args:
            trial (optuna.Trial): Optuna trial object for parameter suggestion

        Returns:
            dict: Dictionary containing optimized parameters for:
                - model_param: GraphGNN model architecture parameters
                - train_param: Training procedure parameters  
                - dataloader_param: Data loading parameters
        """
        all_kwargs = {
            'model_param': {},
            'train_param': {}, 
            'dataloader_param': {},
        }

        # Training parameters
        all_kwargs['train_param']['learning_rate'] = trial.suggest_float(
            "learning_rate", 5e-5, 5e-3, log=True) 
        
        # Model architecture parameters
        all_kwargs['model_param']['ReLU_type'] = 'ReLU'
        all_kwargs['model_param']['drop_out_mid_linear_p'] = 0.
        all_kwargs['model_param']['batch_norm_gnn'] = 'GraphNorm'
        all_kwargs['model_param']['residuals'] = trial.suggest_categorical('residuals', [True, False])
        all_kwargs['model_param']['using_jump_network'] = trial.suggest_categorical('using_jump_network', [True, False])

        # Graph construction parameters
        all_kwargs['model_param']['edge_index_func'] = trial.suggest_categorical('edge_index_func', ['knn', 'radius'])               
        all_kwargs['model_param']['n_layers'] = trial.suggest_int("n_layers", 4, 6)
        all_kwargs['model_param']['hidden_channels'] = trial.suggest_int("hidden_channels", 50, 100)
        all_kwargs['model_param']['latent_channels'] = all_kwargs['model_param']['hidden_channels']
        
        # Edge-specific parameters
        if all_kwargs['model_param']['edge_index_func'] == 'knn':
            all_kwargs['model_param']['edge_index_select_radius_or_k'] = trial.suggest_int(
                "edge_index_select_k", 5, 32)
        elif all_kwargs['model_param']['edge_index_func'] == 'radius':
            all_kwargs['model_param']['edge_index_select_radius_or_k'] = trial.suggest_float(
                "edge_index_select_radius", 0.1, 0.8)
                
        all_kwargs['model_param']['drop_out_final_linear_p'] = 0
        all_kwargs['model_param']['using_pos_as_node_info'] = trial.suggest_categorical(
            'using_pos_as_node_info', [True, False])
        all_kwargs['model_param']['use_model'] = trial.suggest_categorical(
            'use_model', ['PointNet', 'EdgeNet'])
        all_kwargs['model_param']['pooling_type'] = trial.suggest_categorical(
            'pooling_type', ["mean", "min", "max"])

        # Data loading parameters
        all_kwargs['dataloader_param']['train_max_len'] = trial.suggest_int("train_max_len", 10, 30)        
        all_kwargs['dataloader_param']['batch_size_train'] = 1

        return all_kwargs

    def optim_Unet3d(self, trial=None):        
        """
        Define hyperparameter search space for 3D U-Net models.

        Args:
            trial (optuna.Trial): Optuna trial object for parameter suggestion

        Returns:
            dict: Dictionary containing optimized parameters for 3D U-Net configuration
        """
        all_kwargs = {
            'model_param': {},
            'train_param': {},
            'dataloader_param': {},
        }

        # Training parameters
        all_kwargs['train_param']['learning_rate'] = trial.suggest_float(
            "learning_rate", 5e-5, 3e-2, log=True)
        
        # Data loading parameters  
        all_kwargs['dataloader_param']['train_max_len'] = trial.suggest_int("train_max_len", 20, 32)        
        all_kwargs['dataloader_param']['batch_size_train'] = 3
        
        # Model architecture parameters
        all_kwargs['model_param']['layer_channels_number_init'] = trial.suggest_int(
            'layer_channels_number_init', 6, 16)
        all_kwargs['model_param']['drop_out_percent'] = 0.

        return all_kwargs

    def optim_object(self, trial=None):
        """
        Main optimization objective function for Optuna trials.

        This method coordinates the complete trial execution including:
        - Hyperparameter suggestion
        - Model and dataloader configuration  
        - Training execution
        - Loss calculation and logging

        Args:
            trial (optuna.Trial): Optuna trial object

        Returns:
            float: Final optimization loss for this trial

        Raises:
            ValueError: If model_name is not recognized
        """
        # Select appropriate hyperparameter space based on model
        if self.model_name == 'EdgeGNN_example':
            all_kwargs = self.optim_graphGNN(trial)
        elif self.model_name in ['UNet_basic', 'UNet', 'UNet_len_angle', 'Unet3d_example']:
            all_kwargs = self.optim_Unet3d(trial)
        else:
            raise ValueError(f"Model '{self.model_name}' is not supported for hyperparameter optimization!")

        # Merge configurations with global settings
        concat_model_config = {
            **all_kwargs['model_param'], 
            **self.global_config.model_config, 
            **{'device': self.device}
        }
        concat_dataloader_config = {
            **all_kwargs['dataloader_param'], 
            **self.global_config.dataloader_config, 
            **{'device': self.device}
        }
        
        # Initialize model and data loaders
        model = self.global_config.model(**concat_model_config)
        DataLoader_train, DataLoader_test = self.global_config.get_dataloader(**concat_dataloader_config)   
        
        # Set up logging directory for this trial
        save_loss_path = self.loss_path + os.sep + 'the_' + str(self.this_trial_time) + '_trial'

        # Configure training parameters
        train_basic_config = {
            'dataloader_train': DataLoader_train, 
            'dataloader_test': DataLoader_test,
            'model': model, 
            'loss_path': save_loss_path,
            'loss_func': self.global_config.loss_func
        }      
        concat_training_config = {
            **all_kwargs['train_param'], 
            **self.global_config.train_config, 
            **train_basic_config
        }  
        
        # Log trial parameters
        for key, value in all_kwargs.items():
            log_entry = f"    {key}: {value}"
            print(log_entry)
            self.__save_the_log(log_entry, save_loss_path + os.sep + 'the_trial_param.txt')

        # Save configuration files
        with open(save_loss_path + os.sep + 'the_hyperparam.json', 'w') as f:
            json.dump(all_kwargs, f, indent=2)
        with open(save_loss_path + os.sep + 'the_global_param.json', 'w') as f:
            json.dump(self.global_config.config, f, indent=2)
            
        # Execute training and calculate final loss
        loss_train, loss_test, consume_time = Training(device=self.device).forward(**concat_training_config)
        final_loss = self.__calculate_optim_loss(loss_train, loss_test, consume_time)
        
        # Log final results
        self.__save_the_log(f'the_final_loss: {final_loss:.6f}', 
                           save_loss_path + os.sep + 'the_trial_param.txt')
        
        # Clean up and prepare for next trial
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.this_trial_time += 1
        
        return final_loss   

    def forward(self):
        """
        Execute the complete hyperparameter optimization process.

        Creates or loads an Optuna study and runs optimization for the specified number of trials.
        Results are stored in the configured database for later analysis.
        """
        study = optuna.create_study(
            study_name=self.study_name, 
            sampler=self.sampler, 
            storage=self.storage_path,
            load_if_exists=True,
            direction='minimize'  # Assuming we want to minimize loss
        )
        study.optimize(self.optim_object, self.n_trials, gc_after_trial=True)