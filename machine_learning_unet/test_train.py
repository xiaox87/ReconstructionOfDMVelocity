import os
os.system('set PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:1024')
from src.hyperparams_optimization import hyperparam_optim
from src.config import global_config
from torch import cuda

def main(json_path):
    global_config_obj=global_config(json_path)
    return hyperparam_optim(json_path,**global_config_obj.hyperparam_config)
print("cuda.is_available(): ",cuda.is_available())
if __name__=='__main__':

    for json_path in ['./src/config_example/example_config_unet.json']:
        main(json_path).forward()