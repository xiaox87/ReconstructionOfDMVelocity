import time
import torch
from src.config import global_config

def test_unet_config():
    # Load configuration from JSON file
    config = global_config('./src/config_example/example_config_unet.json')
    
    # Print basic configuration info
    print(f"Model name: {config.config['main_config']['model']}")
    print(f"Dataloader name: {config.config['main_config']['get_dataloader']}")
    print(f"Device: {config.device}")
    
    # Test dataloader
    print("\nTesting dataloader...")
    start_time = time.time()
    train_loader, test_loader = config.get_dataloader(**config.dataloader_config)
    dataloader_time = time.time() - start_time
    print(f"Dataloader creation time: {dataloader_time:.2f} seconds")
    
    # Get one batch from train loader
    train_iter = iter(train_loader)
    x_train, y_train = next(train_iter)
    print(f"Train batch - x shape: {x_train.shape}, y shape: {y_train.shape}")
    print(f"Train batch - x mean: {x_train.mean().item():.4f}, x std: {x_train.std().item():.4f}")
    print(f"Train batch - y mean: {y_train.mean().item():.4f}, y std: {y_train.std().item():.4f}")
    
    # Get one batch from test loader  
    test_iter = iter(test_loader)
    x_test, y_test = next(test_iter)
    print(f"Test batch - x shape: {x_test.shape}, y shape: {y_test.shape}")
    print(f"Test batch - x mean: {x_test.mean().item():.4f}, x std: {x_test.std().item():.4f}")
    print(f"Test batch - y mean: {y_test.mean().item():.4f}, y std: {y_test.std().item():.4f}")
    
    # Test model creation
    print("\nTesting model creation...")
    start_time = time.time()
    model = config.model(**config.model_config)
    model_creation_time = time.time() - start_time
    print(f"Model creation time: {model_creation_time:.2f} seconds")
    print(f"Model device: {next(model.parameters()).device}")
    
    # Test model forward pass
    print("\nTesting model forward pass...")
    start_time = time.time()
    with torch.no_grad():
        output = model(x_train.to(config.device))
    forward_time = time.time() - start_time
    print(f"Forward pass time: {forward_time:.2f} seconds")
    print(f"Output shape: {output.shape}")
    print(f"Output mean: {output.mean().item():.4f}, Output std: {output.std().item():.4f}")
    
    # Test loss function
    print("\nTesting loss function...")
    loss_func = config.loss_func
    if loss_func is None:
        print("Using default MSELoss")
        loss_func = torch.nn.MSELoss()
    else:
        print(f"Using custom loss: {config.config['train_config']['loss_func']}")
    
    # Calculate loss
    start_time = time.time()
    loss = loss_func(output, y_train.to(config.device))
    loss_time = time.time() - start_time
    print(f"Loss calculation time: {loss_time:.2f} seconds")
    print(f"Loss value: {loss.item():.4f}")
    
    # Print hyperparameter config
    print("\nHyperparameter config:")
    hyperparam_config = config.hyperparam_config
    for key, value in hyperparam_config.items():
        print(f"  {key}: {value}")
    
    # Print train config
    print("\nTrain config:")
    train_config = config.train_config
    for key, value in train_config.items():
        print(f"  {key}: {value}")
    
    print("\nAll tests completed successfully!")

if __name__ == "__main__":
    test_unet_config()