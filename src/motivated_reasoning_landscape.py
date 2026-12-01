"""
Motivated Reasoning Landscape Experiment

This experiment studies how motivated reasoners react to good vs bad news by creating
landscape plots showing the effect of Likelihood Weight Parameter (alpha) and conservatism (lambda)
parameters on both the objective function and final beliefs.

The agent starts with an initial belief and observes evidence parameterized as [x, 1-x].

We create two main plots:
1. Objective landscape: Heatmap of objective values across (α, λ) parameter space
2. Belief landscape: Heatmap of final beliefs across (α, λ) parameter space
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import os
import sys
from typing import List, Callable, Tuple, Dict

from belief_update import evidence_weighted_update, compute_evidence_weighted_objective


def create_evidence_likelihood(evidence_strength: float, 
                             min_likelihood: float = 0.01,
                             max_likelihood: float = 0.99) -> np.ndarray:
    """Create evidence likelihood using single scalar parameterization.
    
    Args:
        evidence_strength: x value in [0,1] representing probability that evidence supports state 0
        min_likelihood: Minimum likelihood value to avoid log(0) (default 0.01)
        max_likelihood: Maximum likelihood value (default 0.99)
        
    Returns:
        Likelihood probabilities [p(e|s0), p(e|s1)]
    """
    # Clip evidence_strength to avoid numerical issues
    x_clipped = np.clip(evidence_strength, min_likelihood, max_likelihood)
    
    # Direct parameterization:
    # p(e|s0) = x (evidence supports state 0 with probability x)
    # p(e|s1) = 1-x (evidence supports state 1 with probability 1-x)
    p_e_given_s0 = x_clipped
    p_e_given_s1 = 1.0 - x_clipped
    
    return np.array([p_e_given_s0, p_e_given_s1])


def compute_landscape_data(initial_belief: np.ndarray,
                          evidence_likelihood: np.ndarray,
                          utility_func: Callable,
                          utility_vector: np.ndarray,
                          gamma_range: np.ndarray,
                          lambda_range: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute objective values and final beliefs across parameter landscape.
    
    Args:
        initial_belief: Initial belief distribution
        evidence_likelihood: Fixed evidence likelihood [p(e|s0), p(e|s1)]
        utility_func: Utility function callable
        utility_vector: Linear utility coefficients (for analytical solution)
        gamma_range: Array of alpha (Likelihood Weight Parameter) values
        lambda_range: Array of lambda (conservatism) values
        
    Returns:
        Tuple of (objective_matrix, belief_matrix) where matrices have shape (len(lambda_range), len(gamma_range))
    """
    # Initialize result matrices
    objective_matrix = np.zeros((len(lambda_range), len(gamma_range)))
    belief_matrix = np.zeros((len(lambda_range), len(gamma_range)))
    
    # Compute for each (lambda, gamma) pair
    for i, lambda_val in enumerate(lambda_range):
        for j, gamma_val in enumerate(gamma_range):
            # Get optimal belief using analytical solution
            final_belief = evidence_weighted_update(
                initial_belief, evidence_likelihood, utility_vector, lambda_val, gamma_val)
            
            # Compute objective value at this belief
            objective_value = compute_evidence_weighted_objective(
                final_belief, initial_belief, utility_func, evidence_likelihood, 
                lambda_val, gamma_val)
            
            # Store results
            objective_matrix[i, j] = objective_value
            belief_matrix[i, j] = final_belief[0]  # Belief in state 0
    
    return objective_matrix, belief_matrix


def plot_combined_landscape(gamma_range: np.ndarray,
                           lambda_range: np.ndarray,
                           objective_matrix: np.ndarray,
                           belief_matrix: np.ndarray,
                           utility_name: str,
                           evidence_strength: float,
                           initial_belief: np.ndarray,
                           save_path: str = "combined_landscape.png"):
    """Plot combined landscape with both objective and belief information.
    
    Args:
        gamma_range: Array of alpha values
        lambda_range: Array of lambda values
        objective_matrix: Matrix of objective values
        belief_matrix: Matrix of final beliefs
        utility_name: Name of utility function
        evidence_strength: Fixed evidence strength value
        initial_belief: Initial belief distribution
        save_path: Path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    
    # Plot 1: Free-energy landscape with log scale coloring
    obj_min = objective_matrix.min()
    if obj_min <= 0:
        shifted_matrix = objective_matrix - obj_min + 1e-10
    else:
        shifted_matrix = objective_matrix
    
    # The parameter grids are log-spaced, so draw each cell at its actual
    # (alpha, lambda) value on log axes. imshow with a linear extent would
    # spread the cells evenly and mislabel the axes.
    im1 = ax1.pcolormesh(gamma_range, lambda_range, shifted_matrix, shading='auto',
                         cmap='viridis', vmin=shifted_matrix.min(), vmax=shifted_matrix.max())
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    cbar1 = plt.colorbar(im1, ax=ax1, shrink=0.8)
    cbar1.set_label('Objective Value', fontsize=16)
    
    ax1.set_xlabel('Likelihood Weight Parameter (α)', fontsize=20)
    ax1.set_ylabel('Conservatism (λ)', fontsize=20)
    ax1.set_title(f'Objective Landscape: {utility_name}', fontsize=20)
    
    # Plot 2: Belief landscape
    im2 = ax2.pcolormesh(gamma_range, lambda_range, belief_matrix, shading='auto',
                         cmap='RdYlBu_r', vmin=0, vmax=1)
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    cbar2 = plt.colorbar(im2, ax=ax2, shrink=0.8)
    cbar2.set_label('Final Belief in State 0', fontsize=16)
    
    ax2.set_xlabel('Likelihood Weight Parameter (α)', fontsize=20)
    ax2.set_ylabel('Conservatism (λ)', fontsize=20)
    ax2.set_title(f'Belief Landscape: {utility_name}', fontsize=20)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved combined landscape to {save_path}")

def run_evidence_strength_comparison():
    """Compare landscapes for different evidence strengths."""
    
    print("Running Evidence Strength Comparison...")
    
    # Output directory is now directly in figures
    output_dir = "figures"
    
    # Setup
    initial_belief = np.array([0.3, 0.7])
    utility_vector = np.array([0.0, 1.0])  # Prefers state 1
    utility_func = lambda b: np.dot(b, utility_vector)
    utility_name = "Linear (Prefers State 1)"
    
    # Different evidence strengths to compare
    evidence_strengths = [0.3, 0.7]
    
    # Parameter ranges (smaller for faster computation in comparison)
    gamma_range = np.logspace(-1, 2, 500)  # 0.1 to 100
    lambda_range = np.logspace(-1, 2, 500)  # 0.1 to 100
    
    for evidence_strength in evidence_strengths:
        print(f"Processing evidence strength: {evidence_strength}")
        
        evidence_likelihood = create_evidence_likelihood(evidence_strength)
        
        # Compute landscape
        objective_matrix, belief_matrix = compute_landscape_data(
            initial_belief, evidence_likelihood, utility_func, utility_vector,
            gamma_range, lambda_range)
        
        # Create plots
        base_name = f"evidence_strength_{evidence_strength:.2f}"
        
        plot_combined_landscape(
            gamma_range, lambda_range, objective_matrix, belief_matrix, 
            f"{utility_name}",
            evidence_strength, initial_belief, 
            os.path.join(output_dir, f"{base_name}_combined.png"))
    
    print(f"Evidence strength comparison completed.")
    print(f"Plots saved to: {output_dir}")


if __name__ == "__main__":
    # Ensure figures directory exists
    os.makedirs('figures', exist_ok=True)
    
    # Run evidence strength comparison
    run_evidence_strength_comparison()
    
    print("\nGenerated plot types:")
    print("1. Objective landscape: Shows objective values F(b) across (α, λ) space")
    print("2. Belief landscape: Shows final beliefs across (α, λ) space")
    print("3. Combined landscape: Both plots side by side")
    print("4. Evidence strength comparison: How different evidence affects landscapes") 