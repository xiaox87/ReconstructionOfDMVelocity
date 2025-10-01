import numpy as np
import json
import os
import time
import logging
from cic_dataloader import load_cic
import main_noise_sparse
# Setup basic logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_test_config():
    """Create test configuration for debugging"""
    logger.info("Creating test configuration")
    config = {
        "main_config": {
            "load_dmh_dmp_type": "dmh_rsd",
            "weight_type": None,
            "cic_software": "nbodykit", 
            "save_path": "./test_output/",
            "apply_crop_data": True,
            "cal_linear_vel": False,
            "skip_mesh_global_cic_data": False
        },
        "cic_config": {},
        "crop_config": {
            "one_dim_split_subbox_num": [2, 2, 2],
            "global_max_index": 8
        }
    }
    
    # Save config file
    with open('test_config.json', 'w') as f:
        json.dump(config, f, indent=4)
    
    logger.info("Test configuration saved to test_config.json")
    return config

def generate_mock_halo_data(num_particles=1000):
    """Generate mock halo data for testing"""
    logger.info(f"Generating mock halo data with {num_particles} particles")
    start_time = time.time()
    
    # Generate random positions in box of size 1200
    pos = np.random.uniform(0, 1200, size=(num_particles, 3))
    
    # Add RSD effect to z-coordinate (simulate redshift space distortion)
    pos_rsd = pos.copy()
    pos_rsd[:, 2] += np.random.normal(0, 5, size=num_particles)  # Small RSD effect
    
    # Generate random masses
    masses = np.random.lognormal(mean=10, sigma=1, size=num_particles)
    
    # Generate random velocities
    velocities = np.random.normal(0, 100, size=(num_particles, 3))
    
    elapsed_time = time.time() - start_time
    logger.info(f"Mock halo data generated in {elapsed_time:.2f} seconds")
    logger.info(f"Position array shape: {pos.shape}")
    logger.info(f"Position mean: {np.mean(pos):.2f}, std: {np.std(pos):.2f}")
    logger.info(f"Mass mean: {np.mean(masses):.2f}, std: {np.std(masses):.2f}")
    
    return pos, pos_rsd, masses, velocities

def create_mock_cosmic_growth_data():
    """Create mock data structure matching CosmicGrowth format"""
    logger.info("Creating mock CosmicGrowth data")
    pos, pos_rsd, masses, velocities = generate_mock_halo_data(5000)
    
    # Create pandas DataFrame matching expected structure
    import pandas as pd
    data = {
        'Pos_X': pos[:, 0],
        'Pos_Y': pos[:, 1], 
        'Pos_Z': pos[:, 2],
        'Pos_Z_RSD': pos_rsd[:, 2],
        'Vel_X': velocities[:, 0],
        'Vel_Y': velocities[:, 1],
        'Vel_Z': velocities[:, 2],
        'Mass': masses
    }
    
    df = pd.DataFrame(data)
    df.sort_values(by="Mass", inplace=True, ascending=False)
    df.reset_index(drop=True, inplace=True)
    
    logger.info("Mock CosmicGrowth data created successfully")
    logger.info(f"DataFrame shape: {df.shape}")
    logger.info(f"DataFrame columns: {df.columns.tolist()}")
    
    return df

def create_mock_particle_data():
    """Create mock particle data for testing"""
    logger.info("Creating mock particle data")
    pos, _, _, velocities = generate_mock_halo_data(10000)
    
    particle_data = {
        'pos_xyz': pos,
        'vel_xyz': velocities
    }
    
    logger.info(f"Particle data - positions shape: {particle_data['pos_xyz'].shape}")
    logger.info(f"Particle data - velocities shape: {particle_data['vel_xyz'].shape}")
    
    return particle_data

def test_cic_dataloader():
    """Test CIC data loader functionality"""
    logger.info("Testing CIC data loader...")
    start_time = time.time()
    
    # Create test data
    test_data = np.random.random((10, 10, 10))
    test_path = "./test_output/test_data.npy"
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(test_path), exist_ok=True)
    
    # Save test data
    np.save(test_path, test_data)
    logger.info(f"Test data saved to {test_path}")
    logger.info(f"Test data shape: {test_data.shape}")
    logger.info(f"Test data mean: {np.mean(test_data):.4f}, std: {np.std(test_data):.4f}")
    
    # Test loading - FIXED: Correct parameter names
    loaded_data = load_cic.load_cic_delta(
        root_path="./test_output/",
        weight_type=None,
        load_dmh_dmp_type="test_data"
    )
    
    elapsed_time = time.time() - start_time
    logger.info(f"CIC data loader test completed in {elapsed_time:.2f} seconds")
    logger.info(f"Original shape: {test_data.shape}, Loaded shape: {loaded_data.shape}")
    logger.info(f"Data matches: {np.allclose(test_data, loaded_data)}")

def test_main_pipeline():
    """Test the main data processing pipeline with mock data"""
    logger.info("Testing main pipeline with mock data...")
    start_time = time.time()
    
    # Create test config
    config = create_test_config()
    
    # Mock the data loading functions to use our test data
    
    # Import the modules properly
    
    
    main_noise_sparse.CosmicGrowth_row_data_halo = create_mock_cosmic_growth_data
    main_noise_sparse.CosmicGrowth_row_data_particle = create_mock_particle_data
    # Initialize and run pipeline
    pipeline = main_noise_sparse.data_main(config=config)  # FIXED: Pass config directly instead of file path
    result = pipeline.cic_crop_forward()
    
    elapsed_time = time.time() - start_time
    logger.info(f"Pipeline completed successfully in {elapsed_time:.2f} seconds")
    logger.info(f"Pipeline result: {result}")
    
def test_sparse_noise_effects():
    """Test sparse sampling and noise addition functionality"""
    logger.info("Testing sparse noise effects...")
    start_time = time.time()
    
    # Generate test data
    pos = np.random.uniform(0, 1200, size=(1000, 3))
    weights = np.random.normal(1, 0.1, size=1000)
    
    logger.info(f"Original positions shape: {pos.shape}")
    logger.info(f"Original weights shape: {weights.shape}")
    logger.info(f"Original weights mean: {np.mean(weights):.4f}, std: {np.std(weights):.4f}")
    
    # Test sparse sampling
    config = create_test_config()
    pipeline = main_noise_sparse.data_main(config=config)  # FIXED: Pass config directly
    
    pos_sparse, weights_sparse = pipeline.apply_sparse_noise_effects(
        pos.copy(), weights.copy(), sparse_ratio=0.5, add_noise=False
    )
    
    logger.info(f"After sparse sampling - positions shape: {pos_sparse.shape}")
    logger.info(f"After sparse sampling - weights shape: {weights_sparse.shape}")
    logger.info(f"Sparse sampling kept {len(pos_sparse)} out of {len(pos)} particles")
    
    # Test noise addition
    pos_noisy, weights_noisy = pipeline.apply_sparse_noise_effects(
        pos.copy(), weights.copy(), sparse_ratio=0, add_noise=True
    )
    
    z_diff = pos_noisy[:, 2] - pos[:, 2]
    logger.info(f"Noise std dev in z-direction: {np.std(z_diff):.4f}")
    
    elapsed_time = time.time() - start_time
    logger.info(f"Sparse noise test completed in {elapsed_time:.2f} seconds")

def cleanup_test_files():
    """Clean up test files and directories"""
    logger.info("Cleaning up test files...")
    
    import shutil
    
    if os.path.exists("./test_output"):
        shutil.rmtree("./test_output")
        logger.info("Removed test_output directory")
    
    if os.path.exists("test_config.json"):
        os.remove("test_config.json")
        logger.info("Removed test_config.json")
    
    if os.path.exists("log_main_with_noise_sparse.txt"):
        os.remove("log_main_with_noise_sparse.txt")
        logger.info("Removed log file")

def run_basic_tests():
    """Run basic functionality tests without complex mocking"""
    logger.info("Running basic functionality tests...")
    
    try:
        # Test 1: Config creation
        config = create_test_config()
        logger.info("Config creation test passed")
        
        # Test 2: Data generation
        pos, pos_rsd, masses, velocities = generate_mock_halo_data(100)
        logger.info("Data generation test passed")
        
        # Test 3: Sparse noise function
        pipeline = main_noise_sparse.data_main(config=config)
        pos_sparse, weights_sparse = pipeline.apply_sparse_noise_effects(
            pos.copy(), masses.copy(), sparse_ratio=0.3, add_noise=False
        )
        logger.info("Sparse noise function test passed")
        
        # Test 4: CIC dataloader with simple data
        test_cic_dataloader()
        logger.info("CIC dataloader test passed")
        
        logger.info("All basic tests passed successfully")
        
    except Exception as e:
        logger.error(f"Basic test failed: {e}")
        raise

if __name__ == "__main__":
    logger.info("Starting comprehensive tests...")
    overall_start = time.time()
    
    try:
        # Run basic tests first
        run_basic_tests()
        
        # Then run more complex tests
        test_sparse_noise_effects()
        
        # Comment out the full pipeline test 
        test_main_pipeline()
        
        overall_elapsed = time.time() - overall_start
        logger.info(f"All tests completed successfully in {overall_elapsed:.2f} seconds!")
        
    except Exception as e:
        logger.error(f"Test failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
    
    finally:
        # Cleanup
        cleanup_test_files()
        logger.info("Test cleanup completed.")