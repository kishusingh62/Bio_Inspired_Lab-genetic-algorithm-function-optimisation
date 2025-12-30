"""
Quick Genetic Algorithm Optimizer
Fast version for testing - uses 10% dataset and fewer generations
Completes in 15-30 minutes instead of hours
"""
import subprocess
import sys

print("="*70)
print("QUICK GENETIC ALGORITHM OPTIMIZER")
print("="*70)
print("\nThis is a fast version that uses:")
print("  • 10% of the dataset (5,000 reviews)")
print("  • 3 generations")
print("  • 6 individuals per generation")
print("  • 2 epochs per model")
print("\nEstimated time: 15-30 minutes")
print("="*70)

# Run the main optimizer with quick flag
subprocess.run([sys.executable, "genetic_optimizer.py", "--quick"])
