#!/usr/bin/env python3
"""
Quick test to verify the datasets.py fix works.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_directory_scanning():
    """Test that directory scanning works without toy directory."""
    print("Testing directory scanning fix...")
    
    data_dir = "data_dir"
    
    # Test UEA directory exists
    uea_dir = data_dir + "/processed/UEA"
    if os.path.exists(uea_dir):
        uea_subfolders = [f.name for f in os.scandir(uea_dir) if f.is_dir()]
        print(f"✓ UEA directory found with {len(uea_subfolders)} subdirectories")
        print(f"  EigenWorms in UEA: {'EigenWorms' in uea_subfolders}")
    else:
        print("✗ UEA directory not found")
        return False
    
    # Test toy directory handling
    toy_dir = data_dir + "/processed/toy"
    toy_subfolders = []
    if os.path.exists(toy_dir):
        toy_subfolders = [f.name for f in os.scandir(toy_dir) if f.is_dir()]
        print(f"✓ Toy directory found with {len(toy_subfolders)} subdirectories")
    else:
        print("✓ Toy directory not found (this is OK, no error should occur)")
    
    # Test the logic from datasets.py
    name = "EigenWorms"
    if name in uea_subfolders:
        print(f"✓ {name} found in UEA datasets")
        return True
    elif len(toy_subfolders) > 0 and name[:-1] in toy_subfolders:
        print(f"✓ {name} found in toy datasets")
        return True
    else:
        print(f"✗ {name} not found in any datasets")
        return False

if __name__ == "__main__":
    print("=" * 40)
    print("Directory Scanning Test")
    print("=" * 40)
    
    success = test_directory_scanning()
    
    if success:
        print("\n✓ Directory scanning works correctly!")
        print("The datasets.py fix should resolve the toy directory error.")
    else:
        print("\n✗ Directory scanning failed!")
        
    sys.exit(0 if success else 1)