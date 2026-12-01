"""
Motivated Reasoning: Evidence Selection and Attitude Polarization Study

This experiment studies two key questions about motivated reasoners:

1. Evidence Selection: How do motivated reasoners choose between evidence that confirms 
   their desired belief (but has higher KL divergence) vs evidence that contradicts 
   their desired belief (but has lower KL divergence)?

2. Attitude Polarization: What happens when two agents with the same prior but different 
   desired beliefs are exposed to the same evidence?
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from typing import List, Tuple, Dict
from scipy.stats import entropy

from belief_update import evidence_weighted_update


def create_evidence_sources(prior_belief: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Create two evidence sources for the evidence selection experiment.
    
    Args:
        prior_belief: Prior belief distribution [p0, p1]
        
    Returns:
        Tuple of (confirming_evidence, contradicting_evidence) as likelihood vectors
    """
    # SCENARIO 1: Confirming = High utility + High KL, Contradicting = Low utility + Moderate KL
    
    # Confirming evidence: very strongly supports state 1 (high utility) but very far from prior (high KL)
    confirming_evidence = np.array([0.02, 0.98])
    
    # Contradicting evidence: supports state 0 (low utility) with moderate KL for curvature
    contradicting_evidence = np.array([0.75, 0.25])
    
    return confirming_evidence, contradicting_evidence


def create_evidence_sources_reversed(prior_belief: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Create evidence sources with REVERSED KL relationship.
    
    In this version:
    - Confirming evidence has LOWER KL divergence from prior
    - Contradicting evidence has HIGHER KL divergence from prior
    
    Returns:
        Tuple of (confirming_evidence, contradicting_evidence) as likelihood vectors
    """
    # SCENARIO 2: Confirming = High utility + Low KL, Contradicting = Low utility + High KL
    
    # Confirming evidence: supports state 1 (high utility) AND close to prior (low KL)
    confirming_evidence = np.array([0.3, 0.7])
    
    # Contradicting evidence: strongly supports state 0 (low utility) AND far from prior (high KL) 
    contradicting_evidence = np.array([0.9, 0.1])
    
    return confirming_evidence, contradicting_evidence


def compute_objective_value(prior_belief: np.ndarray,
                          evidence: np.ndarray,
                          utility_vector: np.ndarray,
                          lambda_param: float,
                          alpha_param: float) -> float:
    """Compute the objective value for a given evidence choice.
    
    Args:
        prior_belief: Prior belief distribution
        evidence: Evidence likelihood vector
        utility_vector: Linear utility coefficients
        lambda_param: Conservatism parameter
        alpha_param: Evidence weight parameter
        
    Returns:
        Objective value after belief update
    """
    # Get optimal belief given this evidence
    optimal_belief = evidence_weighted_update(
        prior_belief, evidence, utility_vector, lambda_param, alpha_param)
    
    # Compute objective components
    utility = np.dot(optimal_belief, utility_vector)  # Linear utility
    
    # Expected log likelihood
    eps = 1e-12
    safe_evidence = np.clip(evidence, eps, 1.0)
    expected_log_likelihood = np.sum(optimal_belief * np.log(safe_evidence))
    
    # KL divergence from prior
    kl_divergence = entropy(optimal_belief, prior_belief)
    
    # Total objective
    objective = utility + alpha_param * expected_log_likelihood - lambda_param * kl_divergence
    
    return objective


def evidence_selection_comparison_experiment(prior_belief: np.ndarray,
                                           utility_vector: np.ndarray,
                                           lambda_values: np.ndarray) -> Dict:
    """Run evidence selection experiment comparing two KL scenarios.
    
    Args:
        prior_belief: Prior belief distribution
        utility_vector: Linear utility coefficients (should favor state 1)
        lambda_values: Array of conservatism parameter values
        
    Returns:
        Dictionary containing results for both scenarios
    """
    # Scenario 1: Original (confirming = high KL, contradicting = low KL)
    confirming_orig, contradicting_orig = create_evidence_sources(prior_belief)
    
    # Scenario 2: Reversed (confirming = low KL, contradicting = high KL)
    confirming_rev, contradicting_rev = create_evidence_sources_reversed(prior_belief)
    
    results = {
        'lambda_values': lambda_values,
        'original': {
            'confirming_evidence': confirming_orig,
            'contradicting_evidence': contradicting_orig,
            'confirming_objectives': [],
            'contradicting_objectives': []
        },
        'reversed': {
            'confirming_evidence': confirming_rev,
            'contradicting_evidence': contradicting_rev,
            'confirming_objectives': [],
            'contradicting_objectives': []
        }
    }
    
    # Fixed alpha for evidence selection
    fixed_alpha = 2.0
    
    # Scenario 1: Original
    for lambda_val in lambda_values:
        conf_obj = compute_objective_value(
            prior_belief, confirming_orig, utility_vector, lambda_val, fixed_alpha)
        cont_obj = compute_objective_value(
            prior_belief, contradicting_orig, utility_vector, lambda_val, fixed_alpha)
        
        results['original']['confirming_objectives'].append(conf_obj)
        results['original']['contradicting_objectives'].append(cont_obj)
    
    # Scenario 2: Reversed
    for lambda_val in lambda_values:
        conf_obj = compute_objective_value(
            prior_belief, confirming_rev, utility_vector, lambda_val, fixed_alpha)
        cont_obj = compute_objective_value(
            prior_belief, contradicting_rev, utility_vector, lambda_val, fixed_alpha)
        
        results['reversed']['confirming_objectives'].append(conf_obj)
        results['reversed']['contradicting_objectives'].append(cont_obj)
    
    return results


def plot_evidence_selection_comparison(results: Dict, prior_belief: np.ndarray,
                                     save_path: str = "figures/evidence_selection_experiment.png"):
    """Plot the evidence selection comparison experiment.
    
    Args:
        results: Results dictionary from evidence_selection_comparison_experiment
        prior_belief: Prior belief distribution for KL calculations
        save_path: Path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))
    
    lambda_vals = results['lambda_values']
    
    # Left plot: Original scenario (confirming = high KL, contradicting = low KL)
    conf_obj_orig = results['original']['confirming_objectives']
    cont_obj_orig = results['original']['contradicting_objectives']
    
    ax1.plot(lambda_vals, conf_obj_orig, 'b-o', linewidth=2.5, markersize=6, 
             label='Confirming Evidence (high utility, high KL)')
    ax1.plot(lambda_vals, cont_obj_orig, 'r-s', linewidth=2.5, markersize=6, 
             label='Contradicting Evidence (low utility, low KL)')
    
    ax1.set_xlabel('Conservatism Parameter (λ)', fontsize=20)
    ax1.set_ylabel('Objective Value', fontsize=20)
    # ax1.set_title('Scenario 1: Confirming Evidence = High KL\n(Fixed α = 2.0)', fontsize=14)
    ax1.legend(fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.set_xscale('log')
    
    # Right plot: Reversed scenario (confirming = low KL, contradicting = high KL)
    conf_obj_rev = results['reversed']['confirming_objectives']
    cont_obj_rev = results['reversed']['contradicting_objectives']
    
    ax2.plot(lambda_vals, conf_obj_rev, 'b-o', linewidth=2.5, markersize=6, 
             label='Confirming Evidence (high utility, low KL)')
    ax2.plot(lambda_vals, cont_obj_rev, 'r-s', linewidth=2.5, markersize=6, 
             label='Contradicting Evidence (low utility, high KL)')
    
    ax2.set_xlabel('Conservatism Parameter (λ)', fontsize=20)
    ax2.set_ylabel('Objective Value', fontsize=20)
    # ax2.set_title('Scenario 2: Contradicting Evidence = High KL\n(Fixed α = 2.0)', fontsize=14)
    ax2.legend(fontsize=14)
    ax2.grid(True, alpha=0.3)
    ax2.set_xscale('log')
    
    # Calculate and display KL values for context
    conf_orig_bayesian = prior_belief * results['original']['confirming_evidence'] / np.sum(prior_belief * results['original']['confirming_evidence'])
    cont_orig_bayesian = prior_belief * results['original']['contradicting_evidence'] / np.sum(prior_belief * results['original']['contradicting_evidence'])
    conf_orig_kl = entropy(conf_orig_bayesian, prior_belief)
    cont_orig_kl = entropy(cont_orig_bayesian, prior_belief)
    
    # Reversed scenario KLs
    conf_rev_bayesian = prior_belief * results['reversed']['confirming_evidence'] / np.sum(prior_belief * results['reversed']['confirming_evidence'])
    cont_rev_bayesian = prior_belief * results['reversed']['contradicting_evidence'] / np.sum(prior_belief * results['reversed']['contradicting_evidence'])
    conf_rev_kl = entropy(conf_rev_bayesian, prior_belief)
    cont_rev_kl = entropy(cont_rev_bayesian, prior_belief)

    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved evidence selection comparison to {save_path}")




def evidence_selection_2d_experiment(prior_belief: np.ndarray,
                                    utility_vector: np.ndarray,
                                    lambda_values: np.ndarray,
                                    alpha_values: np.ndarray) -> Dict:
    """Run 2D evidence selection experiment for heatmap visualization.
    
    Args:
        prior_belief: Prior belief distribution
        utility_vector: Linear utility coefficients (should favor state 1)
        lambda_values: Array of conservatism parameter values
        alpha_values: Array of Likelihood Weight parameter values
        
    Returns:
        Dictionary containing 2D grids of objective values
    """
    # Create evidence sources
    confirming_evidence, contradicting_evidence = create_evidence_sources(prior_belief)
    
    # Create meshgrids
    lambda_grid, alpha_grid = np.meshgrid(lambda_values, alpha_values)
    
    # Initialize result arrays
    confirming_objectives = np.zeros_like(lambda_grid)
    contradicting_objectives = np.zeros_like(lambda_grid)
    preference_map = np.zeros_like(lambda_grid)  # 1 for confirming, -1 for contradicting
    final_beliefs_state0 = np.zeros_like(lambda_grid)  # Final belief in state 0 after evidence selection
    
    # Sweep through all parameter combinations
    for i, alpha_val in enumerate(alpha_values):
        for j, lambda_val in enumerate(lambda_values):
            conf_obj = compute_objective_value(
                prior_belief, confirming_evidence, utility_vector, lambda_val, alpha_val)
            cont_obj = compute_objective_value(
                prior_belief, contradicting_evidence, utility_vector, lambda_val, alpha_val)
            
            confirming_objectives[i, j] = conf_obj
            contradicting_objectives[i, j] = cont_obj
            
            # Determine which evidence is preferred
            if conf_obj > cont_obj:
                preference_map[i, j] = 1  # Confirming preferred
                selected_evidence = confirming_evidence
            else:
                preference_map[i, j] = -1  # Contradicting preferred
                selected_evidence = contradicting_evidence
            
            # Compute final belief using the selected evidence
            final_belief = evidence_weighted_update(
                prior_belief, selected_evidence, utility_vector, lambda_val, alpha_val)
            final_beliefs_state0[i, j] = final_belief[0]  # Store belief in state 0
    
    return {
        'lambda_values': lambda_values,
        'alpha_values': alpha_values,
        'lambda_grid': lambda_grid,
        'alpha_grid': alpha_grid,
        'confirming_objectives': confirming_objectives,
        'contradicting_objectives': contradicting_objectives,
        'preference_map': preference_map,
        'final_beliefs_state0': final_beliefs_state0
    }


def attitude_polarization_experiment(prior_belief: np.ndarray,
                                   evidence: np.ndarray,
                                   lambda_values: np.ndarray,
                                   alpha_values: np.ndarray) -> Dict:
    """Run the attitude polarization experiment.
    
    Args:
        prior_belief: Shared prior belief distribution
        evidence: Shared evidence both agents observe
        lambda_values: Array of conservatism parameter values
        alpha_values: Array of Likelihood Weight parameter values
        
    Returns:
        Dictionary containing final beliefs for both agents under different parameters
    """
    # Two agents with different desired beliefs
    utility_agent1 = np.array([0.0, 1.0])  # Wants to believe p=1 (state 1)
    utility_agent2 = np.array([1.0, 0.0])  # Wants to believe p=0 (state 0)
    
    results = {
        'lambda_sweep': {
            'lambda_values': lambda_values,
            'agent1_beliefs': [],  # Belief in state 1
            'agent2_beliefs': []   # Belief in state 1
        },
        'alpha_sweep': {
            'alpha_values': alpha_values,
            'agent1_beliefs': [],  # Belief in state 1
            'agent2_beliefs': []   # Belief in state 1
        }
    }
    
    # Sweep lambda (fixed alpha = 2.0)
    fixed_alpha = 2.0
    for lambda_val in lambda_values:
        belief1 = evidence_weighted_update(
            prior_belief, evidence, utility_agent1, lambda_val, fixed_alpha)
        belief2 = evidence_weighted_update(
            prior_belief, evidence, utility_agent2, lambda_val, fixed_alpha)
        
        results['lambda_sweep']['agent1_beliefs'].append(belief1[1])  # Probability of state 1
        results['lambda_sweep']['agent2_beliefs'].append(belief2[1])  # Probability of state 1
    
    # Sweep alpha (fixed lambda = 1.0)
    fixed_lambda = 1.0
    for alpha_val in alpha_values:
        belief1 = evidence_weighted_update(
            prior_belief, evidence, utility_agent1, fixed_lambda, alpha_val)
        belief2 = evidence_weighted_update(
            prior_belief, evidence, utility_agent2, fixed_lambda, alpha_val)
        
        results['alpha_sweep']['agent1_beliefs'].append(belief1[1])  # Probability of state 1
        results['alpha_sweep']['agent2_beliefs'].append(belief2[1])  # Probability of state 1
    
    return results




def plot_evidence_selection_heatmaps(results_2d: Dict,
                                   save_path: str = "figures/evidence_selection_heatmaps.png"):
    """Plot heatmaps for evidence selection experiment.
    
    Args:
        results_2d: Results dictionary from evidence_selection_2d_experiment
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    lambda_vals = results_2d['lambda_values']
    alpha_vals = results_2d['alpha_values']
    
    # Plot 1: Confirming Evidence Objective Values (standard linear scaling)
    im1 = axes[0, 0].contourf(results_2d['lambda_grid'], results_2d['alpha_grid'], 
                              results_2d['confirming_objectives'], levels=20, cmap='Blues')
    axes[0, 0].set_xlabel('Conservatism (λ)', fontsize=20)
    axes[0, 0].set_ylabel('Likelihood Weight (α)', fontsize=20)
    axes[0, 0].set_title('Confirming Evidence:\nObjective Values', fontsize=20)
    axes[0, 0].set_xscale('log')
    axes[0, 0].set_yscale('log')
    plt.colorbar(im1, ax=axes[0, 0], shrink=0.8)
    
    # Plot 2: Contradicting Evidence Objective Values (standard linear scaling)
    im2 = axes[0, 1].contourf(results_2d['lambda_grid'], results_2d['alpha_grid'], 
                              results_2d['contradicting_objectives'], levels=20, cmap='Reds')
    axes[0, 1].set_xlabel('Conservatism (λ)', fontsize=20)
    axes[0, 1].set_ylabel('Likelihood Weight (α)', fontsize=20)
    axes[0, 1].set_title('Contradicting Evidence:\nObjective Values', fontsize=20)
    axes[0, 1].set_xscale('log')
    axes[0, 1].set_yscale('log')
    plt.colorbar(im2, ax=axes[0, 1], shrink=0.8)
    
    # Plot 3: Final Belief Landscape (standard linear scaling)
    im3 = axes[1, 0].contourf(results_2d['lambda_grid'], results_2d['alpha_grid'], 
                              results_2d['final_beliefs_state0'], levels=20, cmap='viridis')
    axes[1, 0].set_xlabel('Conservatism (λ)', fontsize=20)
    axes[1, 0].set_ylabel('Likelihood Weight (α)', fontsize=20)
    axes[1, 0].set_title('Final Belief in State 0\n(After Evidence Selection)', fontsize=20)
    axes[1, 0].set_xscale('log')
    axes[1, 0].set_yscale('log')
    plt.colorbar(im3, ax=axes[1, 0], shrink=0.8)
    
    # Add thick contour line for evidence selection crossover boundary
    crossover_contour = axes[1, 0].contour(results_2d['lambda_grid'], results_2d['alpha_grid'], 
                                          results_2d['preference_map'], levels=[0], 
                                          colors='white', linewidths=3, linestyles='-')
    
    # Plot 4: Objective Value Difference with symmetric log normalization (KEPT)
    objective_diff = results_2d['confirming_objectives'] - results_2d['contradicting_objectives']
    
    # Create a custom colormap that goes from red (negative) through white (zero) to blue (positive)
    from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
    
    # Define colors: red -> white -> blue
    colors = ['red', 'white', 'blue']
    n_bins = 256
    custom_cmap = LinearSegmentedColormap.from_list('red_white_blue', colors, N=n_bins)
    
    # Use symmetric log normalization for better sensitivity to small differences near zero
    max_abs_diff = np.max(np.abs(objective_diff))
    linear_threshold = max_abs_diff * 0.01  # 1% of max value as linear threshold
    
    im4 = axes[1, 1].contourf(results_2d['lambda_grid'], results_2d['alpha_grid'], 
                              objective_diff, levels=20, cmap=custom_cmap, 
                              norm=SymLogNorm(linthresh=linear_threshold, 
                                            vmin=-max_abs_diff, vmax=max_abs_diff))
    axes[1, 1].set_xlabel('Conservatism (λ)', fontsize=20)
    axes[1, 1].set_ylabel('Likelihood Weight (α)', fontsize=20)
    axes[1, 1].set_title('Objective Difference\n(Blue: Confirming, Red: Contradicting)', fontsize=20)
    axes[1, 1].set_xscale('log')
    axes[1, 1].set_yscale('log')
    plt.colorbar(im4, ax=axes[1, 1], shrink=0.8)
    
    # Add contour lines for preference boundary
    axes[1, 1].contour(results_2d['lambda_grid'], results_2d['alpha_grid'], 
                       objective_diff, levels=[0], colors='black', linewidths=2)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved evidence selection heatmaps to {save_path}")


def plot_attitude_polarization_results(results: Dict,
                                     prior_belief: np.ndarray,
                                     evidence: np.ndarray,
                                     save_path: str = "figures/attitude_polarization_experiment.png"):
    """Plot the attitude polarization experiment results.
    
    Args:
        results: Results dictionary from attitude_polarization_experiment
        prior_belief: The shared prior belief
        evidence: The shared evidence
        save_path: Path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Left plot: Lambda sweep
    lambda_vals = results['lambda_sweep']['lambda_values']
    agent1_beliefs_lambda = results['lambda_sweep']['agent1_beliefs']
    agent2_beliefs_lambda = results['lambda_sweep']['agent2_beliefs']
    
    ax1.plot(lambda_vals, agent1_beliefs_lambda, color='#2ca02c', linestyle='-', marker='o', 
             linewidth=2.5, markersize=6, label='Agent 1 (wants p=1)')
    ax1.plot(lambda_vals, agent2_beliefs_lambda, color='#8b3a8b', linestyle='-', marker='s', 
             linewidth=2.5, markersize=6, label='Agent 2 (wants p=0)')
    
    # Add reference lines
    ax1.axhline(y=prior_belief[1], color='gray', linestyle='--', linewidth=2, 
                label=f'Shared prior ({prior_belief[1]:.1%})')
    
    # Calculate Bayesian update for reference
    bayesian_posterior = prior_belief * evidence / np.sum(prior_belief * evidence)
    ax1.axhline(y=bayesian_posterior[1], color='black', linestyle=':', linewidth=2, 
                label=f'Bayesian Update ({bayesian_posterior[1]:.1%})')
    
    ax1.set_xlabel('Conservatism Parameter (λ)', fontsize=20)
    ax1.set_ylabel('Final Belief in State 1', fontsize=20)
    # ax1.set_title('Attitude Polarization vs Conservatism\n(Fixed α = 2.0)', fontsize=)
    ax1.legend(fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1)
    
    # Right plot: alpha sweep
    alpha_vals = results['alpha_sweep']['alpha_values']
    agent1_beliefs_alpha = results['alpha_sweep']['agent1_beliefs']
    agent2_beliefs_alpha = results['alpha_sweep']['agent2_beliefs']
    
    ax2.plot(alpha_vals, agent1_beliefs_alpha, color='#2ca02c', linestyle='-', marker='o', 
             linewidth=2.5, markersize=6, label='Agent 1 (wants p=1)')
    ax2.plot(alpha_vals, agent2_beliefs_alpha, color='#8b3a8b', linestyle='-', marker='s', 
             linewidth=2.5, markersize=6, label='Agent 2 (wants p=0)')
    
    # Add reference lines
    ax2.axhline(y=prior_belief[1], color='gray', linestyle='--', linewidth=2, 
                label=f'Shared prior ({prior_belief[1]:.1%})')
    ax2.axhline(y=bayesian_posterior[1], color='black', linestyle=':', linewidth=2, 
                label=f'Bayesian Update ({bayesian_posterior[1]:.1%})')
    
    ax2.set_xlabel('Likelihood Weight Parameter (α)', fontsize=20)
    ax2.set_ylabel('Final Belief in State 1', fontsize=20)
    # ax2.set_title('Attitude Polarization vs Likelihood Weight\n(Fixed λ = 1.0)', fontsize=14)
    ax2.legend(fontsize=14)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved attitude polarization results to {save_path}")


def run_motivated_reasoning_experiments():
    """Run both motivated reasoning experiments."""
    
    print("Running Motivated Reasoning: Evidence Selection and Attitude Polarization Study")
    
    # Experimental setup
    prior_belief = np.array([0.4, 0.6])  # Prior for evidence selection experiments
    
    # Separate prior for attitude polarization experiments (may create different dynamics)
    prior_belief_polarization = np.array([0.5, 0.5])  # Neutral prior for polarization
    
    # Parameter ranges for EVIDENCE SELECTION experiments
    lambda_values = np.logspace(-1, 2, 30)  # 0.1 to 100
    alpha_values = np.logspace(-1, 2, 30)   # 0.1 to 100
    
    # Higher resolution for heatmaps (evidence selection)
    lambda_values_2d = np.logspace(-1, 3, 500)  # 0.1 to 1000
    alpha_values_2d = np.logspace(0, 2, 500)   # 1 to 100
    
    # Parameter ranges for ATTITUDE POLARIZATION experiments (optimized for polarization effects)
    lambda_values_polarization = np.logspace(-1, 1, 40)   # 0.1 to 10 (focus on lower λ where polarization peaks)
    alpha_values_polarization = np.logspace(-1, 1, 40)  # 0.1 to 10 (wider range to capture α effects)
    
    print(f"Evidence Selection - Prior: {prior_belief} ({prior_belief[0]:.1%} state 0, {prior_belief[1]:.1%} state 1)")
    print(f"Attitude Polarization - Prior: {prior_belief_polarization} ({prior_belief_polarization[0]:.1%} state 0, {prior_belief_polarization[1]:.1%} state 1)")
    print(f"Evidence Selection - Lambda range: {lambda_values[0]:.1f} to {lambda_values[-1]:.1f}")
    print(f"Evidence Selection - alpha range: {alpha_values[0]:.1f} to {alpha_values[-1]:.1f}")
    print(f"Attitude Polarization - Lambda range: {lambda_values_polarization[0]:.1f} to {lambda_values_polarization[-1]:.1f}")
    print(f"Attitude Polarization - alpha range: {alpha_values_polarization[0]:.1f} to {alpha_values_polarization[-1]:.1f}")
    print()
    
    # Experiment 1: Evidence Selection
    print("Experiment 1: Evidence Selection")
    
    utility_vector = np.array([0.0, 1.0])  # Prefers believing state 1
    
    print(f"Agent utility: {utility_vector} (strongly prefers state 1)")
    
    # Show the evidence sources for both scenarios
    confirming_evidence, contradicting_evidence = create_evidence_sources(prior_belief)
    confirming_rev, contradicting_rev = create_evidence_sources_reversed(prior_belief)
    
    print(f"\nScenario 1 - Original:")
    print(f"Confirming evidence (supports state 1): {confirming_evidence}")
    print(f"Contradicting evidence (supports state 0): {contradicting_evidence}")
    
    print(f"\nScenario 2 - Reversed KL:")
    print(f"Confirming evidence (supports state 1): {confirming_rev}")
    print(f"Contradicting evidence (supports state 0): {contradicting_rev}")
    
    # Calculate KL divergences for context
    conf_bayesian = prior_belief * confirming_evidence / np.sum(prior_belief * confirming_evidence)
    cont_bayesian = prior_belief * contradicting_evidence / np.sum(prior_belief * contradicting_evidence)
    conf_kl = entropy(conf_bayesian, prior_belief)
    cont_kl = entropy(cont_bayesian, prior_belief)
    
    # Reversed scenario Bayesian updates
    conf_rev_bayesian = prior_belief * confirming_rev / np.sum(prior_belief * confirming_rev)
    cont_rev_bayesian = prior_belief * contradicting_rev / np.sum(prior_belief * contradicting_rev)
    conf_rev_kl = entropy(conf_rev_bayesian, prior_belief)
    cont_rev_kl = entropy(cont_rev_bayesian, prior_belief)
    
    print(f"\nScenario 1 - KL Analysis:")
    print(f"Bayesian update with confirming evidence: {conf_bayesian} (KL = {conf_kl:.3f})")
    print(f"Bayesian update with contradicting evidence: {cont_bayesian} (KL = {cont_kl:.3f})")
    
    print(f"\nScenario 2 - KL Analysis:")
    print(f"Bayesian update with confirming evidence: {conf_rev_bayesian} (KL = {conf_rev_kl:.3f})")
    print(f"Bayesian update with contradicting evidence: {cont_rev_bayesian} (KL = {cont_rev_kl:.3f})")
    print()
    
    # Run comparison experiment (lambda sweep only, no alpha)
    evidence_selection_results = evidence_selection_comparison_experiment(
        prior_belief, utility_vector, lambda_values)
    plot_evidence_selection_comparison(evidence_selection_results, prior_belief)
    
    # Run 2D experiments for heatmaps
    print("Computing 2D parameter landscape for evidence selection...")
    evidence_selection_results_2d = evidence_selection_2d_experiment(
        prior_belief, utility_vector, lambda_values_2d, alpha_values_2d)
    plot_evidence_selection_heatmaps(evidence_selection_results_2d)
    
    # Experiment 2: Attitude Polarization
    print("\nExperiment 2: Attitude Polarization")
    
    evidence = np.array([0.4, 0.6])  # Weak evidence for state 1
    
    print(f"Shared prior: {prior_belief_polarization}")
    print(f"Shared evidence: {evidence} (weak evidence for state 1)")
    print("Agent 1 utility: [0.0, 1.0] (wants to believe p=1)")
    print("Agent 2 utility: [1.0, 0.0] (wants to believe p=0)")
    
    # Calculate Bayesian update for reference
    bayesian_posterior = prior_belief_polarization * evidence / np.sum(prior_belief_polarization * evidence)
    evidence_strength = bayesian_posterior[1] - prior_belief_polarization[1]
    print(f"Bayesian Update: {bayesian_posterior} ({bayesian_posterior[1]:.1%} in state 1)")
    print(f"Evidence strength: {evidence_strength:.3f} ({evidence_strength*100:.1f} percentage points)")
    print()
    
    # Run 1D experiments only (no heatmaps needed for polarization)
    attitude_polarization_results = attitude_polarization_experiment(
        prior_belief_polarization, evidence, lambda_values_polarization, alpha_values_polarization)
    plot_attitude_polarization_results(
        attitude_polarization_results, prior_belief_polarization, evidence)
    
    print("Generated plots:")
    print("- figures/evidence_selection_experiment.png: Evidence selection comparison (original vs reversed KL scenarios)")
    print("- figures/evidence_selection_heatmaps.png: Evidence selection across full parameter space (heatmaps)")
    print("- figures/attitude_polarization_experiment.png: How agents with different goals react to same evidence (line plots)")
    
    return evidence_selection_results, attitude_polarization_results, prior_belief_polarization


if __name__ == "__main__":
    # Ensure figures directory exists
    os.makedirs('figures', exist_ok=True)
    
    # Run the main experiments (includes analyses)
    evidence_results, polarization_results, prior_belief_polarization = run_motivated_reasoning_experiments()
    