import torch
import os
from datetime import datetime
import numpy as np

class Training:
    """
    Training class for neural network models.
    
    Handles the complete training process including model training, validation, 
    checkpoint management, and early stopping functionality.
    """

    def __init__(self, device=None, save_output_log=True):
        """
        Initialize the training class.
        
        Args:
            device: Computing device (torch.device). If None, automatically detects CUDA availability.
            save_output_log: Whether to save training logs to files. Defaults to True.
        """
        if not device:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        self.save_output_log = save_output_log

    def __save_model_by_name(self, model, optimizer, name):
        """
        Save model and optimizer state to file.
        
        Args:
            model: Neural network model to save
            optimizer: Optimizer instance to save
            name: File path for saving the model checkpoint
        """
        # Create directory if it doesn't exist
        directory = os.path.split(name)[0]
        if not os.path.exists(directory):
            os.makedirs(directory)
        
        # Save model and optimizer states
        torch.save({
            'model_param': model.state_dict(),
            'optimizer': optimizer.state_dict()
        }, name)
        print(f'Saved model to {name}')

    def __save_the_log(self, data: str, txt_name):
        """
        Save log data to text file with proper encoding and formatting.
        
        Args:
            data: String or list of strings to be logged
            txt_name: Target text file name (automatically appends .txt if missing)
        """
        # Ensure file has .txt extension
        if '.txt' not in txt_name:
            txt = txt_name + '.txt'
        else:
            txt = txt_name
            
        # Create directory if it doesn't exist
        directory = os.path.split(txt)[0]
        if not os.path.exists(directory):
            os.makedirs(directory)
            
        # Create file if it doesn't exist
        if not os.path.exists(txt):
            with open(txt, 'w'):
                pass
                
        # Append data to file
        with open(txt, 'a', encoding='utf-8') as f:
            if data is not None:
                if isinstance(data, str):
                    f.write(data + '\n')
                elif isinstance(data, list):
                    for item in data:
                        f.write(item + '\n')
                else:
                    print(f'Warning: Unsupported data type {type(data)} for logging')

    def get_data_from_loader(self, data):
        """
        Extract input and target data from data loader and move to appropriate device.
        
        Args:
            data: Batch data from data loader, expected to be a tuple of (input, target)
            
        Returns:
            Tuple of (input_data, target_data) transferred to the specified device
        """
        return data[0].to(self.device), data[1].to(self.device)

    def forward(self, model, save_model_param_path=None,
                per_validate=10,
                optimizer=None,
                loss_func=None,
                epochs=150,
                learning_rate=0.001,
                dataloader_train=None,
                dataloader_test=None,
                per_save_model_epoch=50,
                save_different_epoch_model=False,
                loss_path=None,
                test=True,
                interrupt_early=True):
        """
        Execute the complete training process for the neural network model.
        
        Args:
            model: Neural network model to train
            save_model_param_path: Path to save model parameters. If None, uses default path.
            per_validate: Number of epochs between validation cycles
            optimizer: Optimizer instance. If None, uses Adam with specified learning rate.
            loss_func: Loss function. If None, uses MSELoss.
            epochs: Total number of training epochs
            learning_rate: Learning rate for optimizer (used if no optimizer provided)
            dataloader_train: Training data loader
            dataloader_test: Test data loader for validation
            per_save_model_epoch: Interval for saving model checkpoints
            save_different_epoch_model: Whether to save separate files for each epoch checkpoint
            loss_path: Directory path for saving loss logs
            test: Whether to perform validation during training
            interrupt_early: Whether to enable early stopping based on convergence criteria
            
        Returns:
            Tuple of (training_losses, test_losses, training_duration_seconds)
        """

        # Set default model save path if not provided
        if not save_model_param_path:
            save_model_param_path = os.path.join(loss_path, 'model_param.pkl')

        # Initialize loss function and optimizer
        if not loss_func:
            criterion = torch.nn.MSELoss()
        else:
            criterion = loss_func
            
        if not optimizer or optimizer == 'Adam':
            optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        else:
            optimizer = optimizer

        # Move model and criterion to device
        criterion = criterion.to(self.device)
        model = model.to(self.device)
        model = model.float()
        
        # Training state variables
        epoch = 0
        all_loss_train = []
        all_loss_test = []
        all_interrupt_train = []  # Loss normalized by target variance
        all_interrupt_test = []   # Loss normalized by target variance
        start_time = datetime.now()
        torch.enable_grad()
        
        # Main training loop
        while True:
            for data_train in dataloader_train:
                data_train_x, data_train_y = self.get_data_from_loader(data_train)

                epoch += 1
                
                # Training step
                model.train()
                model = model.float()
                optimizer.zero_grad()
                output_y = model(data_train_x).float()
                loss_train = criterion(output_y, data_train_y)
                
                # Record training metrics
                all_loss_train.append(loss_train.item())
                normalized_train_loss = (loss_train.item() / torch.pow(data_train_y.std(), 2)).detach().cpu().numpy()
                all_interrupt_train.append(normalized_train_loss)
                
                # Backward pass and optimization
                loss_train.backward()
                optimizer.step()
                optimizer.zero_grad()
                
                # Clear GPU cache if available
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                # Validation step
                if test and int((epoch + 1) % per_validate) == 0:
                    for data_test in dataloader_test:
                        data_test_x, data_test_y = self.get_data_from_loader(data_test)
                        
                        # Reinitialize criterion on device if needed
                        if not loss_func:
                            criterion = torch.nn.MSELoss().to(self.device)
                        else:
                            criterion = loss_func.to(self.device)
                            
                        # Evaluation mode
                        model.eval()
                        with torch.no_grad():
                            output_test_y = model(data_test_x).float()
                            loss_test = criterion(output_test_y, data_test_y).float()
                            
                            # Record validation metrics
                            all_loss_test.append(loss_test.item())
                            normalized_test_loss = (loss_test.item() / torch.pow(data_test_y.std(), 2)).detach().cpu().numpy()
                            all_interrupt_test.append(normalized_test_loss)

                            # Log validation results
                            save_log_test = (f'loss_test : {round(loss_test.item(), 6)} '
                                           f'epoch : {epoch} '
                                           f'now_time {datetime.now():%d-%H:%M:%S} '
                                           f'consume_time {datetime.now() - start_time} '
                                           f'rate_to_std: {all_interrupt_test[-1]}')
                            print(f'rate_to_std: {all_interrupt_test[-1]}')
                            
                            if loss_path:
                                test_loss_path = os.path.join(loss_path, 'loss_test.txt')
                                self.__save_the_log(save_log_test, test_loss_path)
                        break
                    
                    # Clear GPU cache after validation
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                # Log training progress
                save_log_train = (f'loss_train : {round(loss_train.item(), 6)} '
                                f'epoch : {epoch} '
                                f'now_time {datetime.now():%d-%H:%M:%S} '
                                f'consume_time {datetime.now() - start_time} '
                                f'rate_to_std: {all_interrupt_train[-1]}')
                if loss_path:
                    train_loss_path = os.path.join(loss_path, 'loss_train.txt')
                    self.__save_the_log(save_log_train, train_loss_path)

                # Save model checkpoint
                if int(epoch % (1 + int((1 + epochs) / per_save_model_epoch))) == 0 and save_model_param_path:
                    if save_different_epoch_model:
                        epoch_specific_path = save_model_param_path.replace('model_param.pkl', f'model_param{epoch}.pkl')
                        self.__save_model_by_name(model, optimizer, epoch_specific_path)
                    else:
                        self.__save_model_by_name(model, optimizer, save_model_param_path)

                # Check for training completion
                if epoch == epochs:
                    if save_model_param_path:
                        self.__save_model_by_name(model, optimizer, save_model_param_path)
                    return all_loss_train, all_loss_test, (datetime.now() - start_time).seconds

                # Early stopping logic
                if interrupt_early:
                    # Define convergence criteria for different epoch ranges
                    criterion_value = [0.95, 0.85, 0.8, 0.6]
                    epoch_range = [[300, 320], [1000, 1100], [2000, 2100], [3000, 3100]]
                    
                    for max_criterion, epoch_range_one in zip(criterion_value, epoch_range):
                        if (epoch > epoch_range_one[0]) and (epoch < epoch_range_one[1]):
                            train_mean = np.array(all_interrupt_train)[-50:].mean()
                            test_mean = np.array(all_interrupt_test)[-5:].mean()
                            
                            if train_mean > max_criterion or test_mean > max_criterion:
                                # Return repeated last values to maintain expected output length
                                last_train_loss = all_loss_train[-1]
                                last_test_loss = all_loss_test[-1] if all_loss_test else last_train_loss
                                return ([last_train_loss] * epochs, 
                                        [last_test_loss] * epochs, 
                                        (datetime.now() - start_time).seconds)
                                        
                    # Additional stopping criterion for later epochs
                    if epoch > 2500:
                        train_mean = np.array(all_interrupt_train)[-50:].mean()
                        test_mean = np.array(all_interrupt_test)[-int(50/per_validate):].mean()
                        if test_mean / train_mean > 1.5:  # Test loss significantly worse than training
                            return all_loss_train, all_loss_test, (datetime.now() - start_time).seconds