#!/usr/bin/env python3
"""
Test script to verify dataset loading works correctly.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    import jax.random as jr
    from data_dir.datasets import create_dataset
    
    def test_dataset_loading():
        """Test that EigenWorms dataset loads correctly."""
        print("Testing EigenWorms dataset loading...")
        
        key = jr.PRNGKey(42)
        
        try:
            dataset = create_dataset(
                data_dir="data_dir",
                name="EigenWorms",
                use_idxs=False,
                use_presplit=False,
                stepsize=1,
                depth=1,
                include_time=True,
                T=1,
                key=key,
            )
            
            print(f"✓ Dataset loaded successfully!")
            print(f"  Data dimension: {dataset.data_dim}")
            print(f"  Label dimension: {dataset.label_dim}")
            print(f"  Number of samples: {len(dataset.raw_dataloaders['train'].dataset.data)}")
            
            # Test a batch
            for data in dataset.raw_dataloaders['train'].loop_epoch(batch_size=2):
                X, y = data
                print(f"  Batch X shape: {X.shape}")
                print(f"  Batch y shape: {y.shape}")
                break
                
            return True
            
        except Exception as e:
            print(f"✗ Dataset loading failed: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    if __name__ == "__main__":
        print("=" * 40)
        print("Dataset Loading Test")
        print("=" * 40)
        
        success = test_dataset_loading()
        
        if success:
            print("\n✓ Dataset loading test passed!")
            print("Ready to run experiments.")
        else:
            print("\n✗ Dataset loading test failed!")
            
        sys.exit(0 if success else 1)
        
except ImportError as e:
    print(f"Import error: {e}")
    print("JAX not available. Please activate LinOSS environment.")
    sys.exit(1)