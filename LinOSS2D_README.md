# LinOSS2D: Ring-based 2D Linear Oscillatory State Space Models

This document provides usage examples and documentation for the novel 2D LinOSS implementation with ring-based hybrid architecture.

## Key Features

**Automatic Input Handling:**
- **1D Sequences**: Automatically reshapes `(seq_len, features)` to 2D grid format
- **2D Sequences**: Native processing of `(H, W, features)` spatial data
- **Flexible Architecture**: Same model works for both time series and spatial data

**Ring-based Processing:**
- Split 2D sequences into concentric rings around a center anchor token
- For each ring step: local expansion, LinOSS processing, optional global mixing
- Uses forced harmonic oscillator dynamics with fast parallel scans

**1D to 2D Conversion:**
When given 1D input `(seq_len, features)`, LinOSS2D automatically:
1. Calculates grid size: `grid_size = ceil(sqrt(seq_len))`
2. Pads sequence to `grid_size²` length if needed
3. Reshapes to `(grid_size, grid_size, features)` 2D grid
4. Applies ring-based processing with center at `(grid_size//2, grid_size//2)`

This allows LinOSS2D to work seamlessly with existing 1D time series datasets while providing the novel spatial processing capabilities.

1. **Ring Extraction**: Split 2D sequences into concentric rings around a center anchor token
2. **Hybrid Processing**: Combine local mixing, LinOSS dynamics, and global cross-ring communication
3. **Parallel Processing**: Leverage associative scans for efficient temporal processing

## Mathematical Foundation

The model implements forced harmonic oscillator dynamics with the state-space formulation:

```
s_{t+1} = A * s_t + B * u_t
y_t = C * s_t + D * u_t
```

Where the ring-based hybrid update is:
```
u_tilde^(k) = LocalMix(h_t^(k), h_t^(0))  # Mix with center
s_{t+1}^(k) = A^(k) * s_t^(k) + B^(k) * u_tilde^(k)  # LinOSS dynamics
```

Global mixing occurs every M rings:
```
{h^(k)} ← GlobalLinOSS({h^(k)})  # Cross-ring attention
```

## Usage Examples

### Basic Usage

```python
import jax
import jax.numpy as jnp
import jax.random as jr
from models.LinOSS2D import LinOSS2D

# Create model
key = jr.PRNGKey(42)
model = LinOSS2D(
    input_dim=64,           # Input feature dimension
    hidden_dim=128,         # Hidden state dimension
    output_dim=10,          # Output dimension (e.g., number of classes)
    num_blocks=4,           # Number of processing blocks
    ssm_size=64,           # State-space model dimension
    max_radius=3,          # Maximum ring radius
    classification=True,    # Classification task
    discretization='IM',   # 'IM' or 'IMEX'
    key=key
)

# Forward pass with 1D sequence (automatically reshaped to 2D)
seq_len, D = 143, 64  # Typical time series shape
x_1d = jr.normal(key, (seq_len, D))
state = eqx.nn.State(model)
output, new_state = model(x_1d, state, key)
print(f"1D Input {x_1d.shape} -> Output {output.shape}")  # (143, 64) -> (10,)

# Forward pass with 2D sequence (native format)
H, W, D = 8, 8, 64  # 8x8 grid with 64 features per position
x_2d = jr.normal(key, (H, W, D))
output, new_state = model(x_2d, state, key)
print(f"2D Input {x_2d.shape} -> Output {output.shape}")  # (8, 8, 64) -> (10,)
```

### Using with generate_model

```python
from models.generate_model import create_model

model, state = create_model(
    model_name="LinOSS2D",
    data_dim=32,
    label_dim=5,
    hidden_dim=64,
    num_blocks=3,
    ssm_dim=32,
    ssm_blocks=4,  # Used as max_radius
    classification=True,
    linoss_discretization='IMEX',
    key=jr.PRNGKey(123)
)
```

### Ring Extraction Example

```python
from models.LinOSS2D import extract_rings_2d

# Create a 5x5 sequence with 8 features
sequence_2d = jr.normal(jr.PRNGKey(0), (5, 5, 8))
center_idx = (2, 2)  # Center position
max_radius = 2

rings = extract_rings_2d(sequence_2d, center_idx, max_radius)
for i, ring in enumerate(rings):
    print(f"Ring {i}: {ring.shape[0]} positions, {ring.shape[1]} features")

# Output:
# Ring 0: 1 positions, 8 features  (center)
# Ring 1: 8 positions, 8 features  (neighbors)  
# Ring 2: 16 positions, 8 features (next neighbors)
```

## Architecture Components

### Core Classes

- **`LinOSS2D`**: Main 2D model class
- **`Ring2DLinOSSBlock`**: Individual processing block for rings
- **`RingLinOSSLayer`**: LinOSS dynamics adapted for ring processing
- **`LocalMixer`**: Mixes ring states with center information
- **`GlobalCrossRingMixer`**: Cross-attention between rings

### Key Parameters

- **`input_dim`**: Input feature dimension
- **`hidden_dim`**: Hidden state dimension  
- **`output_dim`**: Output dimension
- **`num_blocks`**: Number of processing blocks (depth)
- **`ssm_size`**: State-space model internal dimension
- **`max_radius`**: Maximum ring radius (controls spatial extent)
- **`discretization`**: 'IM' (Implicit) or 'IMEX' (Implicit-Explicit)
- **`num_heads`**: Number of attention heads in global mixer
- **`mix_every_m_rings`**: Frequency of global cross-ring mixing

### Ring-based Processing

The model extracts concentric rings using Chebyshev distance:
- **R0**: Center token
- **R1**: 8 immediate neighbors  
- **R2**: 16 next-level neighbors
- **R3+**: Additional rings up to `max_radius`

Each ring is processed through:
1. **Local Mixing**: Combine with center state
2. **LinOSS Dynamics**: Apply oscillatory state-space updates
3. **Global Mixing**: Cross-ring attention (every M rings)
4. **Residual Connections**: Skip connections and GLU activations

## Performance Considerations

### Computational Complexity

- **Ring Extraction**: O(R²) where R is max_radius
- **LinOSS Processing**: O(T log T) where T is sequence length per ring
- **Global Mixing**: O(N²) where N is total number of tokens across rings
- **Overall**: Scales well with spatial size due to ring-based decomposition

### Memory Usage

- Rings can have varying sizes (including empty rings)
- Memory scales approximately with max_radius² × hidden_dim
- Global mixing memory depends on total active tokens

### Optimization Tips

1. **Ring Radius**: Start with max_radius=3-4, increase if needed
2. **Global Mixing**: Set mix_every_m_rings=4-8 for good performance/accuracy tradeoff
3. **SSM Size**: Use ssm_size ≈ hidden_dim/2 to hidden_dim
4. **Discretization**: 'IM' is more stable, 'IMEX' can be faster

## Applications

LinOSS2D is particularly well-suited for:

- **2D Sequence Modeling**: Images, spatial-temporal data
- **Structured Data**: Grid-based representations
- **Long-range Dependencies**: Efficient modeling of spatial relationships
- **Classification/Regression**: Both task types supported

## Advanced Usage

### Custom Ring Processing

```python
from models.LinOSS2D import Ring2DLinOSSBlock

# Create custom ring processor
block = Ring2DLinOSSBlock(
    ssm_size=32,
    hidden_dim=64,
    discretization='IM',
    num_heads=8,          # More attention heads
    mix_every_m_rings=2,  # More frequent global mixing
    drop_rate=0.1,        # Higher dropout
    key=jr.PRNGKey(42)
)
```

### Integration with Training

```python
# Example training integration
def create_dataset_model_and_train_2d(
    # ... existing parameters ...
    max_radius=4,
    mix_every_m_rings=4,
):
    # Create 2D LinOSS model
    model, state = create_model(
        model_name="LinOSS2D",
        # ... other parameters ...
        ssm_blocks=max_radius,  # Use as max_radius
        key=modelkey,
    )
    
    # Train as usual with 2D data
    return train_model(...)
```

## Future Extensions

Potential enhancements to the ring-based architecture:

1. **Adaptive Ring Sizes**: Dynamic radius based on content
2. **Hierarchical Rings**: Multi-scale ring processing
3. **Learnable Ring Patterns**: Beyond Chebyshev distance
4. **Attention-based Ring Selection**: Focus on relevant rings
5. **3D Extension**: Volumetric data processing

---

For more details, see the implementation in `models/LinOSS2D.py` and test examples in `test_linoss2d.py`.