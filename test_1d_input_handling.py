#!/usr/bin/env python3
"""
Quick test to verify LinOSS2D handles 1D input correctly.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    import jax
    import jax.numpy as jnp
    import jax.random as jr
    import equinox as eqx
    
    from models.LinOSS2D import LinOSS2D
    
    def test_1d_input_handling():
        """Test that LinOSS2D can handle 1D input like other models."""
        print("Testing LinOSS2D with 1D input...")
        
        key = jr.PRNGKey(42)
        
        # Create LinOSS2D model
        model = LinOSS2D(
            input_dim=10,
            hidden_dim=32,
            output_dim=5,
            num_blocks=1,
            ssm_size=16,
            max_radius=2,
            classification=True,
            output_step=1,
            discretization='IM',
            key=key
        )
        
        # Test with 1D input (like what the dataset provides)
        seq_len = 143  # Example sequence length from EigenWorms
        input_dim = 10
        x_1d = jr.normal(key, (seq_len, input_dim))
        
        print(f"  Input shape: {x_1d.shape}")
        
        # Initialize state
        state = eqx.nn.State(model)
        
        # Forward pass
        forward_key = jr.PRNGKey(123)
        try:
            output, new_state = model(x_1d, state, forward_key)
            print(f"  ✓ Forward pass successful!")
            print(f"  Output shape: {output.shape}")
            print(f"  Expected output shape: (5,)")
            
            if output.shape == (5,):
                print("  ✓ Output shape is correct for classification")
                return True
            else:
                print(f"  ✗ Unexpected output shape: {output.shape}")
                return False
                
        except Exception as e:
            print(f"  ✗ Forward pass failed: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def test_2d_input_handling():
        """Test that LinOSS2D still works with 2D input."""
        print("Testing LinOSS2D with 2D input...")
        
        key = jr.PRNGKey(42)
        
        # Create LinOSS2D model
        model = LinOSS2D(
            input_dim=8,
            hidden_dim=32,
            output_dim=3,
            num_blocks=1,
            ssm_size=16,
            max_radius=2,
            classification=True,
            output_step=1,
            discretization='IM',
            key=key
        )
        
        # Test with 2D input
        H, W, input_dim = 5, 5, 8
        x_2d = jr.normal(key, (H, W, input_dim))
        
        print(f"  Input shape: {x_2d.shape}")
        
        # Initialize state
        state = eqx.nn.State(model)
        
        # Forward pass
        forward_key = jr.PRNGKey(123)
        try:
            output, new_state = model(x_2d, state, forward_key)
            print(f"  ✓ Forward pass successful!")
            print(f"  Output shape: {output.shape}")
            print(f"  Expected output shape: (3,)")
            
            if output.shape == (3,):
                print("  ✓ Output shape is correct for classification")
                return True
            else:
                print(f"  ✗ Unexpected output shape: {output.shape}")
                return False
                
        except Exception as e:
            print(f"  ✗ Forward pass failed: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def run_input_tests():
        """Run all input handling tests."""
        print("=" * 50)
        print("LinOSS2D Input Handling Tests")
        print("=" * 50)
        
        success = True
        
        try:
            success &= test_1d_input_handling()
            print()
            
            success &= test_2d_input_handling()
            print()
            
            if success:
                print("=" * 50)
                print("✓ All input handling tests passed!")
                print("LinOSS2D is ready for 1D sequence experiments.")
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
        success = run_input_tests()
        sys.exit(0 if success else 1)
        
except ImportError as e:
    print(f"Import error: {e}")
    print("JAX/Equinox not available. Please activate LinOSS environment.")
    sys.exit(1)