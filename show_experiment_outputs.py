#!/usr/bin/env python3
"""
Script to show what output files will be generated from the LinOSS vs LinOSS2D experiments.
"""

def show_expected_outputs():
    """Show the expected output file structure."""
    
    print("=" * 60)
    print("LinOSS vs LinOSS2D Experiment Outputs")
    print("=" * 60)
    
    print("\n📁 OUTPUT DIRECTORY STRUCTURE:")
    print("Your experiment results will be saved in:")
    print()
    
    # For LinOSS
    print("🔹 LinOSS (1D) Results:")
    print("   outputs/LinOSS_IM/EigenWorms/")
    for seed in [2345, 3456, 4567, 5678, 6789]:
        print(f"   └── T_1.00_time_True_nsteps_100000_lr_0.001_num_blocks_2_hidden_dim_128_ssm_dim_64_ssm_blocks_2_seed_{seed}/")
        print("       ├── steps.npy              # Training step numbers")
        print("       ├── all_train_metric.npy   # Training accuracy over time")
        print("       ├── all_val_metric.npy     # Validation accuracy over time")
        print("       ├── all_time.npy           # Training time per epoch")
        print("       └── test_metric.npy        # Final test accuracy")
        if seed == 2345:  # Only show details for first seed
            print("       ...")
        else:
            print("       └── (same files)")
    
    print()
    print("🔹 LinOSS2D (Ring-based 2D) Results:")
    print("   outputs/LinOSS2D_IM/EigenWorms/")
    for seed in [2345, 3456, 4567, 5678, 6789]:
        print(f"   └── T_1.00_time_True_nsteps_100000_lr_0.001_num_blocks_2_hidden_dim_128_ssm_dim_64_ssm_blocks_3_seed_{seed}/")
        if seed == 2345:
            print("       ├── steps.npy              # Training step numbers")
            print("       ├── all_train_metric.npy   # Training accuracy over time")
            print("       ├── all_val_metric.npy     # Validation accuracy over time")
            print("       ├── all_time.npy           # Training time per epoch")
            print("       └── test_metric.npy        # Final test accuracy")
        else:
            print("       └── (same files)")
    
    print("\n" + "=" * 60)
    print("📊 OUTPUT FILE DETAILS:")
    print("=" * 60)
    
    print("""
🔸 steps.npy
   - Shape: (num_checkpoints,)
   - Content: Step numbers when metrics were recorded
   - Example: [0, 1000, 2000, 3000, ..., 100000]

🔸 all_train_metric.npy
   - Shape: (num_checkpoints,)
   - Content: Training accuracy at each checkpoint
   - Example: [0.0, 0.34, 0.67, 0.78, ..., 0.95]

🔸 all_val_metric.npy
   - Shape: (num_checkpoints,)
   - Content: Validation accuracy at each checkpoint
   - Example: [0.0, 0.32, 0.65, 0.76, ..., 0.93]

🔸 all_time.npy
   - Shape: (num_checkpoints,)
   - Content: Training time (seconds) for each epoch
   - Example: [2.1, 1.8, 1.9, 2.0, ..., 1.7]

🔸 test_metric.npy
   - Shape: (1,) - scalar value
   - Content: Final test accuracy (best model)
   - Example: 0.924 (92.4% accuracy)
""")

    print("=" * 60)
    print("📈 HOW TO ANALYZE RESULTS:")
    print("=" * 60)
    
    print("""
You can load and analyze the results using numpy:

```python
import numpy as np
import matplotlib.pyplot as plt

# Load LinOSS results (seed 2345)
linoss_dir = "outputs/LinOSS_IM/EigenWorms/T_1.00_time_True_nsteps_100000_lr_0.001_num_blocks_2_hidden_dim_128_ssm_dim_64_ssm_blocks_2_seed_2345/"

steps = np.load(linoss_dir + "steps.npy")
train_acc = np.load(linoss_dir + "all_train_metric.npy")
val_acc = np.load(linoss_dir + "all_val_metric.npy")
test_acc = np.load(linoss_dir + "test_metric.npy")

print(f"LinOSS Test Accuracy: {test_acc:.3f}")

# Load LinOSS2D results (seed 2345)
linoss2d_dir = "outputs/LinOSS2D_IM/EigenWorms/T_1.00_time_True_nsteps_100000_lr_0.001_num_blocks_2_hidden_dim_128_ssm_dim_64_ssm_blocks_3_seed_2345/"

steps_2d = np.load(linoss2d_dir + "steps.npy")
train_acc_2d = np.load(linoss2d_dir + "all_train_metric.npy")
val_acc_2d = np.load(linoss2d_dir + "all_val_metric.npy")
test_acc_2d = np.load(linoss2d_dir + "test_metric.npy")

print(f"LinOSS2D Test Accuracy: {test_acc_2d:.3f}")

# Plot comparison
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(steps, train_acc, label='LinOSS Train')
plt.plot(steps, val_acc, label='LinOSS Val')
plt.plot(steps_2d, train_acc_2d, label='LinOSS2D Train')
plt.plot(steps_2d, val_acc_2d, label='LinOSS2D Val')
plt.xlabel('Training Steps')
plt.ylabel('Accuracy')
plt.title('Training Progress')
plt.legend()

plt.subplot(1, 2, 2)
plt.bar(['LinOSS', 'LinOSS2D'], [test_acc, test_acc_2d])
plt.ylabel('Test Accuracy')
plt.title('Final Test Performance')

plt.tight_layout()
plt.savefig('linoss_comparison.png')
plt.show()
```
""")

    print("=" * 60)
    print("🎯 SUMMARY STATISTICS:")
    print("=" * 60)
    
    print("""
For statistical analysis across all 5 seeds:

```python
import numpy as np

# Collect results from all seeds
linoss_test_accs = []
linoss2d_test_accs = []

seeds = [2345, 3456, 4567, 5678, 6789]
for seed in seeds:
    # LinOSS
    linoss_dir = f"outputs/LinOSS_IM/EigenWorms/T_1.00_time_True_nsteps_100000_lr_0.001_num_blocks_2_hidden_dim_128_ssm_dim_64_ssm_blocks_2_seed_{seed}/"
    linoss_test_accs.append(np.load(linoss_dir + "test_metric.npy").item())
    
    # LinOSS2D  
    linoss2d_dir = f"outputs/LinOSS2D_IM/EigenWorms/T_1.00_time_True_nsteps_100000_lr_0.001_num_blocks_2_hidden_dim_128_ssm_dim_64_ssm_blocks_3_seed_{seed}/"
    linoss2d_test_accs.append(np.load(linoss2d_dir + "test_metric.npy").item())

# Statistical summary
print("LinOSS Results:")
print(f"  Mean: {np.mean(linoss_test_accs):.3f} ± {np.std(linoss_test_accs):.3f}")
print(f"  Best: {np.max(linoss_test_accs):.3f}")

print("LinOSS2D Results:")
print(f"  Mean: {np.mean(linoss2d_test_accs):.3f} ± {np.std(linoss2d_test_accs):.3f}")
print(f"  Best: {np.max(linoss2d_test_accs):.3f}")

# Statistical significance test
from scipy import stats
t_stat, p_value = stats.ttest_rel(linoss2d_test_accs, linoss_test_accs)
print(f"Paired t-test p-value: {p_value:.3f}")
```
""")

    print("=" * 60)
    print("✅ Ready to run experiments!")
    print("Use: python run_comparison.py --dataset_name EigenWorms")
    print("=" * 60)

if __name__ == "__main__":
    show_expected_outputs()