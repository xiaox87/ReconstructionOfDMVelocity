def convert_dataloader_kwargs_to_dataset(kwargs):
    """
    Convert dataloader keyword arguments to dataset configuration.
    
    This function transforms training-specific parameters into dataset 
    configuration parameters by renaming and removing dataloader-specific keys.
    
    Args:
        kwargs (dict): Dictionary containing dataloader and dataset parameters
        
    Returns:
        dict: Modified dictionary with dataset configuration parameters
    """
    # Rename test_max_len to maxlen for dataset configuration
    kwargs['maxlen'] = kwargs['test_max_len']
    # Use train_max_len as offset parameter
    kwargs['offset'] = kwargs['train_max_len']
    
    # Remove dataloader-specific parameters that are not needed for dataset
    for pop_key in ['train_max_len', 'test_max_len', 'batch_size_train', 'batch_size_test']:
        kwargs.pop(pop_key)

    return kwargs


def average_dict_list(dict_list):
    """
    Calculate the average values for each key across a list of dictionaries.
    
    For each key present in any dictionary, compute the mean value across
    all dictionaries that contain that key.
    
    Args:
        dict_list (list): List of dictionaries with numerical values
        
    Returns:
        dict: Dictionary with the same keys and their average values
    """
    sum_dict = {}
    count_dict = {}
    
    # Aggregate sums and counts for each key across all dictionaries
    for d in dict_list:
        for key, value in d.items():
            if key in sum_dict:
                sum_dict[key] += value
                count_dict[key] += 1
            else:
                sum_dict[key] = value
                count_dict[key] = 1
    
    # Calculate average for each key
    avg_dict = {key: sum_dict[key] / count_dict[key] for key in sum_dict}
    return avg_dict


import numpy as np

def concat_dict_list(dict_list):
    """
    Concatenate values for each key across a list of dictionaries into numpy arrays.
    
    For each key, collect all values from all dictionaries and combine them
    into a single numpy array.
    
    Args:
        dict_list (list): List of dictionaries with values to concatenate
        
    Returns:
        dict: Dictionary with the same keys and numpy arrays of concatenated values
    """
    sum_dict = {}
    
    # Collect all values for each key across all dictionaries
    for d in dict_list:
        for key, value in d.items():
            if key in sum_dict:
                sum_dict[key].append(value)
            else:
                sum_dict[key] = [value]
    
    # Convert lists to numpy arrays for each key
    concat_dict = {key: np.array(sum_dict[key]) for key in sum_dict}
    return concat_dict