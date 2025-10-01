import json
import os
from torch import device, cuda
from datetime import datetime
import sys
sys.path.append('src')
sys.path.append('..')

# Get current working directory and timestamp for file organization
now_environ_path = os.getcwd()
timestamp = '{0:%Y-%m-%d}'.format(datetime.now())

class global_config:
    """
    Configuration reader class that loads and manages settings from a JSON configuration file.
    
    This class handles model selection, data loader configuration, training parameters,
    and hyperparameter optimization settings.
    
    Required keys in config.json:
    
    - main_config: Basic settings including model and dataloader names
    - hyperparam_config: Parameters for hyperparameter optimization (passed to hyperparams_optimization.py)
    - model_config: Model-specific parameters (passed as kwargs to model function)
    - train_config: Training parameters (passed as kwargs to training.py forward function)
    - dataloader_config: Data loader parameters (passed as kwargs to get_dataloader function)
    
    Note: You can customize global_config.model, global_config.loss_func, and 
    global_config.get_dataloader methods for your specific needs.
    """
    
    def __init__(self, config_json_path='src/config_example/example_config_gnn.json', config=None):
        """
        Initialize configuration from JSON file or direct config dictionary.
        
        Args:
            config_json_path (str): Path to JSON configuration file
            config (dict): Direct configuration dictionary (optional)
        """
        if type(config) == type(None):
            self.config_json_path = config_json_path
            with open(self.config_json_path) as f:
                self.config = json.load(f)
        else:
            self.config = config

        # Validate required configuration sections
        required_keys = ['main_config', 'hyperparam_config', 'model_config', 'train_config', 'dataloader_config']
        for key in required_keys:
            assert key in self.config.keys(), f"Configuration must contain {required_keys}, but found {list(self.config.keys())}"
        
        # Handle mass-specific configuration for loss path
        if "masstype" in self.config["dataloader_config"].keys():
            mass_str = '' if self.config["dataloader_config"]["masstype"] is None else '_mass'
            self.config['main_config']["loss_path_add_str"] = self.config['main_config']["loss_path_add_str"] + mass_str
    
    @property
    def log_path(self):
        """Return the directory path for log files."""
        return now_environ_path + os.sep + 'log' + os.sep

    @property
    def model(self):
        """
        Return the model class based on configuration.
        
        This method selects and imports the appropriate model class
        specified in the configuration file.
        
        Returns:
            class: Model class constructor
            
        Raises:
            ValueError: If model name is not recognized
        """
        model_name = self.config['main_config']['model']
        
        if model_name == 'UNet_basic':
            from Unet3d_643216 import UNet_basic
            return UNet_basic
        elif model_name == 'UNet':
            from Unet3d_643216 import UNet
            return UNet
        elif model_name == 'UNet_len_angle':
            from Unet3d_643216 import UNet_len_angle
            return UNet_len_angle
        elif model_name == 'EdgeGNN_example':
            from src.model_example.EdgeGNN import EdgeGNN_graph
            return EdgeGNN_graph
        elif model_name == 'Unet3d_example':
            from src.model_example.Unet3d import UNet
            return UNet
        else:
            raise ValueError(f"Invalid model name: {model_name}")

    @property
    def get_dataloader(self):
        """
        Return the dataloader function based on configuration.
        
        Returns:
            function: Data loader function
            
        Raises:
            ValueError: If dataloader name is not recognized
        """
        dataloader_name = self.config['main_config']['get_dataloader']
        
        if dataloader_name == 'cic_data':
            from CosmicGrowth import get_dataloader as cic_dataloader
            return cic_dataloader
        elif dataloader_name == 'graph_data_test':
            from src.loader_example.graph_data import get_dataloader as graph_dataloader
            return graph_dataloader
        elif dataloader_name == 'cic_data_test':
            from src.loader_example.cic_data import get_dataloader as cic_dataloader
            return cic_dataloader
        else:
            raise ValueError(f"Invalid dataloader name: {dataloader_name}")

    @property
    def get_dataset(self):
        """
        Return the dataset class based on configuration.
        
        Returns:
            class: Dataset class
            
        Raises:
            ValueError: If dataset name is not recognized
        """
        dataloader_name = self.config['main_config']['get_dataloader']
        
        if dataloader_name == 'cic_data':
            from CosmicGrowth import cic_dataset
            return cic_dataset
        elif dataloader_name == 'graph_data_test':
            from loader_example.graph_data import graph_dataset
            return graph_dataset
        elif dataloader_name == 'cic_data_test':
            from loader_example.cic_data import cic_dataset
            return cic_dataset
        else:
            raise ValueError(f"Invalid dataset name: {dataloader_name}")

    @property
    def loss_func(self):
        """
        Return the loss function based on configuration.
        
        Returns:
            function: Loss function, or None to use default MSELoss
            
        Raises:
            ValueError: If loss function name is not recognized
        """
        loss_func_name = self.config['train_config']['loss_func']
        
        if not loss_func_name:
            return None  # Use default MSELoss in training
        elif loss_func_name == 'Abs_Len_Loss':
            from loss import Abs_Len_loss_no_curl
            return Abs_Len_loss_no_curl(device=self.device)
        else:
            raise ValueError(f"Invalid loss function name: {loss_func_name}")

    @property
    def device(self):
        """Return the appropriate device (GPU if available, otherwise CPU)."""
        device_num = self.config['main_config']['device_num']
        return device('cuda:' + str(device_num)) if cuda.is_available() else device('cpu')

    @property
    def hyperparam_config(self):
        """
        Return hyperparameter configuration with additional computed properties.
        
        This configuration is used for hyperparameter optimization in main_optuna.
        
        Returns:
            dict: Hyperparameter configuration dictionary
        """
        hyperparam_config = self.config['hyperparam_config'].copy()
        hyperparam_config['model_name'] = self.config['main_config']['model']
        hyperparam_config['device'] = self.device
        hyperparam_config["study_name"] = self.config['main_config']["loss_path_add_str"]
        
        # Set default loss path if not specified
        if 'loss_path' not in hyperparam_config.keys():
            hyperparam_config['loss_path'] = self.log_path + timestamp + self.config['main_config']['loss_path_add_str']
        
        # Set default storage path for Optuna if not specified
        if 'storage_path' not in hyperparam_config.keys():
            storage_path = now_environ_path + os.sep + "optuna_data" + os.sep + 'optuna_storage_' + hyperparam_config['model_name'] + '_' + hyperparam_config['study_name']
            hyperparam_config['storage_path'] = "sqlite:///" + storage_path
            # Create directory if it doesn't exist
            if not os.path.exists(os.path.split(storage_path)[0]):
                os.makedirs(os.path.split(storage_path)[0])
                
        return hyperparam_config

    @property
    def model_config(self):
        """Return model configuration with device property added."""
        model_config = self.config['model_config'].copy()
        model_config['device'] = self.device
        return model_config

    @property
    def train_config(self):
        """Return training configuration."""
        return self.config['train_config']

    @property
    def dataloader_config(self):
        """Return dataloader configuration with device property added."""
        dataloader_config = self.config['dataloader_config'].copy()
        dataloader_config['device'] = self.device
        return dataloader_config