#!/usr/bin/env python3
"""
Test script to verify LinOSS2D integration with the experiment infrastructure.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    import jax
    import jax.random as jr
    
    # Test LinOSS2D creation through generate_model
    from models.generate_model import create_model
    
    def test_linoss2d_experiment_integration():
        """Test LinOSS2D with experiment-like parameters."""
        print("Testing LinOSS2D with experiment parameters...")
        
        key = jr.PRNGKey(2345)  # First seed from config
        
        # Parameters matching EigenWorms.json
        model_args = {
            "num_blocks": 2,
            "hidden_dim": 128,
            "vf_depth": None,
            "vf_width": None,
            "ssm_dim": 64,
            "ssm_blocks": 3,  # max_radius for LinOSS2D
            "dt0": None,
            "scale": 0,
            "lambd": None,
        }
        
        # Test model creation
        model, state = create_model(
            model_name="LinOSS2D",
            data_dim=8,  # Example dimension
            logsig_dim=None,
            logsig_depth=1,
            intervals=None,
            label_dim=5,  # Example number of classes
            classification=True,
            output_step=1,
            linoss_discretization="IM",
            **model_args,
            key=key
        )
        
        print(f"✓ LinOSS2D model created successfully")
        print(f"  Model type: {type(model).__name__}")
        print(f"  Max radius: {model.max_radius}")
        print(f"  Hidden dim: {model.linear_encoder.out_features}")
        print(f"  Num blocks: {len(model.blocks)}")
        
        # Test forward pass with example data
        H, W, D = 6, 6, 8  # Small 2D sequence
        x = jr.normal(key, (H, W, D))
        
        forward_key = jr.PRNGKey(42)
        output, new_state = model(x, state, forward_key)
        
        print(f"✓ Forward pass successful")
        print(f"  Input shape: {x.shape}")
        print(f"  Output shape: {output.shape}")
        
        return True
        
    def test_config_loading():
        """Test loading LinOSS2D configuration."""
        import json
        
        config_file = "experiment_configs/repeats/LinOSS2D/EigenWorms.json"
        
        try:
            with open(config_file, "r") as f:
                config = json.load(f)
            
            print(f"✓ Configuration loaded successfully")
            print(f"  Model name: {config['model_name']}")
            print(f"  Dataset: {config['dataset_name']}")
            print(f"  Discretization: {config['linoss_discretization']}")
            print(f"  SSM blocks (max_radius): {config['ssm_blocks']}")
            
            return True
            
        except Exception as e:
            print(f"✗ Failed to load configuration: {e}")
            return False
    
    def run_integration_tests():
        """Run all integration tests."""
        print("=" * 50)
        print("LinOSS2D Experiment Integration Tests")
        print("=" * 50)
        
        success = True
        
        try:
            success &= test_config_loading()
            print()
            
            success &= test_linoss2d_experiment_integration()
            print()
            
            if success:
                print("=" * 50)
                print("✓ All integration tests passed!")
                print("LinOSS2D is ready for experiments.")
                print("=" * 50)
            else:
                print("=" * 50)
                print("✗ Some tests failed!")
                print("=" * 50)
                
        except Exception as e:
            print(f"✗ Test failed with error: {e}")
            import traceback
            traceback.print_exc()
            success = False
            
        return success

    if __name__ == "__main__":
        success = run_integration_tests()
        sys.exit(0 if success else 1)
        
except ImportError as e:
    print(f"Import error: {e}")
    print("JAX/Equinox not available. Please activate LinOSS environment.")
    sys.exit(1)