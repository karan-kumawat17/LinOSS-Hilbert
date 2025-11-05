# LinOSS2D Experiments

This directory contains the experiment setup for comparing LinOSS2D (ring-based 2D) with the original LinOSS (1D) model.

## Quick Start

### 1. Test LinOSS2D Integration

First, verify that LinOSS2D works with the experiment infrastructure:

```bash
conda activate LinOSS
python test_linoss2d_integration.py
```

### 2. Run Single LinOSS2D Experiment

To run just LinOSS2D on EigenWorms:

```bash
conda activate LinOSS
python run_experiment.py --dataset_name EigenWorms
```

### 3. Run Comparison Experiments

To compare LinOSS vs LinOSS2D:

```bash
conda activate LinOSS
python run_comparison.py --dataset_name EigenWorms
```

For a quick test (reduced steps, single seed):

```bash
conda activate LinOSS
python run_comparison.py --dataset_name EigenWorms --quick
```

## Configuration Files

### LinOSS2D Configuration

The LinOSS2D configuration is in `experiment_configs/repeats/LinOSS2D/EigenWorms.json`:

```json
{
    "model_name": "LinOSS2D",
    "ssm_blocks": "3",  // Used as max_radius for ring extraction
    "linoss_discretization": "IM",  // IM or IMEX discretization
    "num_blocks": "2",  // Number of processing blocks
    "hidden_dim": "128",  // Hidden dimension
    "ssm_dim": "64"  // SSM internal dimension
}
```

Key differences from LinOSS:
- `ssm_blocks` is interpreted as `max_radius` for ring extraction
- Processes 2D sequences using ring-based scanning
- Includes local mixing and global cross-ring attention

## Model Comparison

### LinOSS (Original 1D)
- Processes 1D sequences directly
- Uses LinOSS SSM for temporal dynamics
- Efficient parallel processing with associative scans

### LinOSS2D (Ring-based 2D)
- Splits 2D sequences into concentric rings
- Local mixing within rings + center state
- LinOSS dynamics per ring
- Periodic global cross-ring mixing
- Maintains spatial locality while enabling parallelism

## Expected Outputs

Results will be saved in:
- `outputs/LinOSS_IM/EigenWorms/` - Original LinOSS results
- `outputs/LinOSS2D_IM/EigenWorms/` - Ring-based LinOSS2D results

Each experiment saves:
- `test_metric.npy` - Final test accuracy
- `all_train_metric.npy` - Training accuracy over time
- `all_val_metric.npy` - Validation accuracy over time
- `all_time.npy` - Training time per epoch

## Performance Notes

### LinOSS2D Hyperparameters

- **max_radius (ssm_blocks)**: Controls spatial extent
  - 2-3: Local neighborhoods only
  - 4-5: Medium-range interactions
  - 6+: Long-range spatial dependencies

- **mix_every_m_rings**: Global mixing frequency
  - 2-4: Frequent global communication
  - 6-8: Less frequent but more efficient

- **discretization**: 
  - "IM": More stable, slightly slower
  - "IMEX": Faster but less stable

### Memory Usage

LinOSS2D memory scales with:
- `max_radius²` × `hidden_dim` (ring storage)
- `num_blocks` × `hidden_dim` (processing depth)
- Global mixing uses attention over all ring tokens

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure LinOSS conda environment is activated
2. **Memory Issues**: Reduce `max_radius` or `hidden_dim`
3. **Convergence Issues**: Try different `lr` or `linoss_discretization`

### Debug Mode

For detailed debugging, modify experiment configs:
- Reduce `num_steps` to 1000
- Set `print_steps` to 100
- Use single seed: `"seeds": [2345]`

## Architecture Details

LinOSS2D implements the ring-based hybrid architecture:

1. **Ring Extraction**: `extract_rings_2d(sequence, center, max_radius)`
2. **Local Mixing**: `LocalMixer(ring_state, center_state)`
3. **LinOSS Processing**: `RingLinOSSLayer(ring_sequence)`
4. **Global Mixing**: `GlobalCrossRingMixer(all_rings)` every M rings
5. **Output**: Aggregated representation for classification/regression

The mathematical formulation follows:
```
u_tilde^(k) = LocalMix(h_t^(k), h_t^(0))
s_{t+1}^(k) = A^(k) * s_t^(k) + B^(k) * u_tilde^(k)
{h^(k)} ← GlobalLinOSS({h^(k)}) every M rings
```

This provides a novel approach to 2D sequence modeling that maintains the efficiency of LinOSS while enabling spatial processing through ring-based decomposition.