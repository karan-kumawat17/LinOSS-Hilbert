# Create a helper function that takes file which will be in .npy as an input argument and returns the numpy array

import numpy as np
import matplotlib.pyplot as plt 

HilbertLinOSS2D_linoss_dir = "/home/karan/linoss/outputs/HilbertLinOSS2D/cifar100/T_1.00_time_False_nsteps_100000_lr_0.0001_num_blocks_4_hidden_dim_256_vf_depth_None_vf_width_None_ssm_dim_64_ssm_blocks_128_dt0_None_solver_Heun_stepsize_controller_ConstantStepSize_scale_0_lambd_None_seed_5678/"
steps = np.load(HilbertLinOSS2D_linoss_dir + "steps.npy")
train_acc = np.load(HilbertLinOSS2D_linoss_dir + "all_train_metric.npy")
val_acc = np.load(HilbertLinOSS2D_linoss_dir + "all_val_metric.npy")
test_acc = np.load(HilbertLinOSS2D_linoss_dir + "test_metric.npy")

print(f"Steps shape: {steps.shape}")
print(f"Train accuracy shape: {train_acc.shape}")
print(f"Val accuracy shape: {val_acc.shape}")
print(f"Test accuracy: {test_acc}")
print(f"Train accuracy head: {train_acc[:10]}")
# Ensure arrays have matching lengths for plotting
min_length = min(len(steps), len(train_acc), len(val_acc))
steps_plot = steps[:min_length]
train_acc_plot = train_acc[:min_length]
val_acc_plot = val_acc[:min_length]

print(f"HilbertLinOSS2D Test Accuracy: {test_acc:.3f}")

# Plot results
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(steps_plot, train_acc_plot, label='HilbertLinOSS2D Train')
plt.plot(steps_plot, val_acc_plot, label='HilbertLinOSS2D Val')
plt.xlabel('Training Steps')
plt.ylabel('Accuracy')
plt.title('Training Progress')
plt.legend()
plt.subplot(1, 2, 2)
plt.bar(['HilbertLinOSS2D'], [test_acc])
plt.ylabel('Test Accuracy')
plt.title('Final Test Performance')
plt.tight_layout()
plt.show()
plt.savefig('hilbert_linoss2d_cifar100.png')

# Let's have a plot of training alone till when it ran for 100,000 steps
plt.figure(figsize=(6, 4))
plt.plot(steps_plot, train_acc_plot, label='HilbertLinOSS2D Train')
plt.xlabel('Training Steps')
plt.ylabel('Training Accuracy')
plt.title('Training Progress of HilbertLinOSS2D on CIFAR-100')
plt.legend()