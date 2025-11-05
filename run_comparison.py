#!/usr/bin/env python3
"""
Comparison script to run both LinOSS and LinOSS2D experiments on EigenWorms dataset.
This allows direct comparison between the original 1D LinOSS and the new 2D ring-based version.
"""

import argparse
import json
import diffrax
from train import create_dataset_model_and_train

def run_comparison_experiment(dataset_name="EigenWorms", models=["LinOSS", "LinOSS2D"]):
    """
    Run experiments comparing LinOSS and LinOSS2D on the specified dataset.
    
    Args:
        dataset_name: Name of the dataset to test on
        models: List of model names to compare
    """
    
    experiment_folder = "experiment_configs/repeats"
    
    for model_name in models:
        print(f"\n{'='*60}")
        print(f"Running {model_name} experiments on {dataset_name}")
        print(f"{'='*60}")
        
        config_file = f"{experiment_folder}/{model_name}/{dataset_name}.json"
        
        try:
            with open(config_file, "r") as file:
                data = json.load(file)
        except FileNotFoundError:
            print(f"Configuration file not found: {config_file}")
            continue

        # Extract configuration
        seeds = data["seeds"]
        data_dir = data["data_dir"]
        output_parent_dir = data["output_parent_dir"]
        lr_scheduler = eval(data["lr_scheduler"])
        num_steps = data["num_steps"]
        print_steps = data["print_steps"]
        batch_size = data["batch_size"]
        metric = data["metric"]
        
        if model_name in ['LinOSS', 'LinOSS2D']:
            linoss_discretization = data["linoss_discretization"]
        else:
            linoss_discretization = None
            
        use_presplit = data["use_presplit"]
        T = data["T"]
        dt0 = None  # Not used for LinOSS models
        scale = data["scale"]
        lr = float(data["lr"])
        include_time = data["time"].lower() == "true"
        hidden_dim = int(data["hidden_dim"])
        
        # LinOSS/LinOSS2D specific parameters
        vf_depth = None
        vf_width = None
        logsig_depth = 1
        stepsize = 1
        lambd = None
        ssm_dim = int(data["ssm_dim"])
        num_blocks = int(data["num_blocks"])
        ssm_blocks = int(data["ssm_blocks"])
        
        if dataset_name == "ppg":
            output_step = int(data["output_step"])
        else:
            output_step = 1

        model_args = {
            "num_blocks": num_blocks,
            "hidden_dim": hidden_dim,
            "vf_depth": vf_depth,
            "vf_width": vf_width,
            "ssm_dim": ssm_dim,
            "ssm_blocks": ssm_blocks,
            "dt0": dt0,
            "solver": diffrax.Heun(),
            "stepsize_controller": diffrax.ConstantStepSize(),
            "scale": scale,
            "lambd": lambd,
        }
        
        run_args = {
            "data_dir": data_dir,
            "use_presplit": use_presplit,
            "dataset_name": dataset_name,
            "output_step": output_step,
            "metric": metric,
            "include_time": include_time,
            "T": T,
            "model_name": model_name,
            "stepsize": stepsize,
            "logsig_depth": logsig_depth,
            "linoss_discretization": linoss_discretization,
            "model_args": model_args,
            "num_steps": num_steps,
            "print_steps": print_steps,
            "lr": lr,
            "lr_scheduler": lr_scheduler,
            "batch_size": batch_size,
            "output_parent_dir": output_parent_dir,
            "id": None,
        }

        # Run experiments with different seeds
        for i, seed in enumerate(seeds):
            print(f"\n{'-'*40}")
            print(f"Running {model_name} experiment {i+1}/{len(seeds)} with seed: {seed}")
            print(f"{'-'*40}")
            
            try:
                result_model = create_dataset_model_and_train(seed=seed, **run_args)
                print(f"✓ Completed {model_name} experiment with seed {seed}")
            except Exception as e:
                print(f"✗ Failed {model_name} experiment with seed {seed}: {e}")
                import traceback
                traceback.print_exc()
                continue

    print(f"\n{'='*60}")
    print("All experiments completed!")
    print("Check the outputs/ directory for results.")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run LinOSS vs LinOSS2D comparison experiments")
    parser.add_argument("--dataset_name", type=str, default="EigenWorms", 
                        help="Dataset name to run experiments on")
    parser.add_argument("--models", nargs="+", default=["LinOSS", "LinOSS2D"],
                        help="Models to compare (default: LinOSS LinOSS2D)")
    parser.add_argument("--quick", action="store_true", 
                        help="Run quick test with only first seed")
    
    args = parser.parse_args()
    
    print("LinOSS vs LinOSS2D Comparison Experiment")
    print(f"Dataset: {args.dataset_name}")
    print(f"Models: {args.models}")
    
    if args.quick:
        print("Quick mode: Using only first seed for testing")
        # Temporarily modify configs to use only first seed
        for model in args.models:
            config_file = f"experiment_configs/repeats/{model}/{args.dataset_name}.json"
            try:
                with open(config_file, "r") as f:
                    config = json.load(f)
                original_seeds = config["seeds"]
                config["seeds"] = [original_seeds[0]]  # Use only first seed
                config["num_steps"] = 1000  # Reduce steps for quick test
                with open(config_file, "w") as f:
                    json.dump(config, f, indent=4)
                print(f"Modified {model} config for quick test")
            except Exception as e:
                print(f"Could not modify {model} config: {e}")
    
    run_comparison_experiment(args.dataset_name, args.models)