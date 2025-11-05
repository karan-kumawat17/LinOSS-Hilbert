#!/usr/bin/env python3
"""
Simple test script for LinOSS2D implementation.
Tests basic functionality without requiring full training setup.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    import jax
    import jax.numpy as jnp
    import jax.random as jr
    import equinox as eqx
    
    # Test imports
    from models.LinOSS2D import (
        LinOSS2D, 
        extract_rings_2d, 
        LocalMixer,
        RingLinOSSLayer,
        GlobalCrossRingMixer,
        Ring2DLinOSSBlock
    )
    from models.generate_model import create_model
    
    def test_ring_extraction():
        """Test ring extraction functionality."""
        print("Testing ring extraction...")
        
        # Create a small 2D sequence (5x5 with 8 features each)
        H, W, D = 5, 5, 8
        key = jr.PRNGKey(42)
        sequence_2d = jr.normal(key, (H, W, D))
        
        # Extract rings around center (2, 2)
        center_idx = (2, 2)
        max_radius = 2
        rings = extract_rings_2d(sequence_2d, center_idx, max_radius)
        
        print(f"Number of rings extracted: {len(rings)}")
        for i, ring in enumerate(rings):
            print(f"Ring {i}: shape {ring.shape}")
            
        assert len(rings) == max_radius + 1, f"Expected {max_radius + 1} rings, got {len(rings)}"
        assert rings[0].shape == (1, D), f"Center ring should have shape (1, {D}), got {rings[0].shape}"
        
        print("✓ Ring extraction test passed")
        
    def test_linoss2d_creation():
        """Test LinOSS2D model creation."""
        print("Testing LinOSS2D model creation...")
        
        key = jr.PRNGKey(123)
        
        # Model parameters
        input_dim = 10
        hidden_dim = 64
        output_dim = 5
        num_blocks = 2
        ssm_size = 32
        max_radius = 3
        
        model = LinOSS2D(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_blocks=num_blocks,
            ssm_size=ssm_size,
            max_radius=max_radius,
            classification=True,
            output_step=1,
            discretization='IM',
            key=key
        )
        
        print(f"✓ LinOSS2D model created successfully")
        print(f"  Input dim: {input_dim}, Hidden dim: {hidden_dim}, Output dim: {output_dim}")
        print(f"  Num blocks: {num_blocks}, SSM size: {ssm_size}, Max radius: {max_radius}")
        
    def test_linoss2d_forward_pass():
        """Test LinOSS2D forward pass."""
        print("Testing LinOSS2D forward pass...")
        
        key = jr.PRNGKey(456)
        model_key, data_key, state_key, forward_key = jr.split(key, 4)
        
        # Small model for testing
        input_dim = 8
        hidden_dim = 32
        output_dim = 3
        
        model = LinOSS2D(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_blocks=1,  # Small for testing
            ssm_size=16,
            max_radius=2,
            classification=True,
            output_step=1,
            discretization='IM',
            key=model_key
        )
        
        # Create test input (4x4 grid with input_dim features)
        H, W = 4, 4
        x = jr.normal(data_key, (H, W, input_dim))
        
        # Initialize state
        state = eqx.nn.State(model)
        
        # Forward pass
        output, new_state = model(x, state, forward_key)
        
        print(f"✓ Forward pass successful")
        print(f"  Input shape: {x.shape}")
        print(f"  Output shape: {output.shape}")
        print(f"  Expected output shape: ({output_dim},)")
        
        assert output.shape == (output_dim,), f"Expected output shape ({output_dim},), got {output.shape}"
        
    def test_generate_model_integration():
        """Test integration with generate_model function."""
        print("Testing generate_model integration...")
        
        try:
            key = jr.PRNGKey(789)
            
            # Test LinOSS2D creation through generate_model
            model, state = create_model(
                model_name="LinOSS2D",
                data_dim=6,
                logsig_dim=None,  # Not used for LinOSS2D
                logsig_depth=None,  # Not used for LinOSS2D
                intervals=None,  # Not used for LinOSS2D
                label_dim=4,
                hidden_dim=48,
                num_blocks=2,
                ssm_dim=24,
                ssm_blocks=3,  # Will be used as max_radius
                classification=True,
                output_step=1,
                linoss_discretization='IMEX',
                key=key
            )
            
            print(f"✓ LinOSS2D created through generate_model")
            print(f"  Model type: {type(model).__name__}")
            print(f"  State type: {type(state).__name__}")
            
        except Exception as e:
            print(f"✗ generate_model integration failed: {e}")
            raise
            
    def run_all_tests():
        """Run all tests."""
        print("=" * 50)
        print("Running LinOSS2D Tests")
        print("=" * 50)
        
        try:
            test_ring_extraction()
            print()
            
            test_linoss2d_creation()
            print()
            
            test_linoss2d_forward_pass()
            print()
            
            test_generate_model_integration()
            print()
            
            print("=" * 50)
            print("✓ All tests passed!")
            print("=" * 50)
            
        except Exception as e:
            print("=" * 50)
            print(f"✗ Test failed: {e}")
            print("=" * 50)
            import traceback
            traceback.print_exc()
            return False
            
        return True

    if __name__ == "__main__":
        success = run_all_tests()
        sys.exit(0 if success else 1)
        
except ImportError as e:
    print(f"Import error: {e}")
    print("JAX/Equinox not available in current environment.")
    print("Tests require LinOSS conda environment to be activated.")
    sys.exit(1)