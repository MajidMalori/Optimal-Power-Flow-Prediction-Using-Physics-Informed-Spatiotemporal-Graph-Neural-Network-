"""
Professional Data Profile Visualization
Creates publication-quality plots showing load/generation patterns and data quality
"""

import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from src.constants import FeatureIndices, SYSTEM_PHYSICS

# Set professional style
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 16,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
})



def _load_valid(path):
    """Solved states (targets) of one fraction, keeping only valid time steps.
    Targets share the feature column layout but are noise-free and hold the
    solved dispatch for both PF and OPF data."""
    arr = np.array(np.load(path, mmap_mode='r'))
    vpath = path.replace('_targets_', '_valid_')
    if os.path.exists(vpath):
        arr = arr[np.load(vpath).astype(bool)]
    return arr

def plot_data_profile(config, case_name: str, output_path: str) -> str:
    """
    Create professional data profile visualization.
    """
    data_dir = os.path.join(config.get('output_dir', 'data/raw'), case_name)
    feature_pattern = os.path.join(data_dir, f"{case_name}_targets_frac*.npy")
    feature_files = sorted(glob.glob(feature_pattern))
    
    if not feature_files:
        print(f"No data found for {case_name} in {data_dir}")
        return None
    
    # Determine system base power for proper unit conversion
    physics = SYSTEM_PHYSICS.get(case_name, SYSTEM_PHYSICS['default'])
    s_base = physics['base_mva']
    hours_per_day = config.get('hours_per_day', 24)
    
    # Load all data
    all_features = []
    all_ren_fracs = []
    
    for f in feature_files:
        filename = os.path.basename(f)
        try:
            # Extract fraction from filename correctly
            parts = filename.replace('.npy', '').split('_')
            frac = 0.0
            for p in parts:
                if p.startswith('frac'):
                    frac = float(p.replace('frac', ''))
                    break
        except:
            frac = 0.0
            
        features = _load_valid(f)  # [samples, buses, 10]
        all_features.append(features)
        all_ren_fracs.extend([frac] * features.shape[0])
    
    features = np.vstack(all_features)  # [total_samples, buses, 10]
    ren_fracs = np.array(all_ren_fracs)
    n_samples, n_buses, _ = features.shape
    
    # Extract features
    p_load = features[:, :, FeatureIndices.P_LOAD]  # MW
    p_ext = features[:, :, FeatureIndices.P_EXT_GRID] # MW
    p_conv = features[:, :, FeatureIndices.P_CONV]  # MW
    p_ren = features[:, :, FeatureIndices.P_REN]    # MW
    vm = features[:, :, FeatureIndices.VM]  # Voltage magnitude in p.u.
    
    # Calculate hours per sequence (prevents shifting if timesteps aren't multiple of 24)
    all_hours = []
    for f_data in all_features:
        all_hours.append(np.arange(f_data.shape[0]) % hours_per_day)
    hours = np.concatenate(all_hours)
    
    unique_fracs = np.sort(np.unique(np.round(ren_fracs, 1)))
    
    # Create figure with 2x2 grid
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    # Color palette - professional gradients
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(unique_fracs)))
    
    # ========== PLOT 1: Demand vs. Supply Balance ==========
    ax1 = fig.add_subplot(gs[0, 0])
    
    # We'll use the 100% renewable case as the primary illustration for balance
    # or the highest available fraction
    target_frac = unique_fracs[-1]
    mask = np.abs(ren_fracs - target_frac) < 0.05
    
    # Calculate system-wide totals for the target fraction
    total_demand = np.sum(p_load[mask], axis=1)
    # Supply = Grid + Conv + Ren
    total_supply = np.sum(p_ext[mask] + p_conv[mask] + p_ren[mask], axis=1)
    
    time_axis = np.linspace(0, 24, hours_per_day, endpoint=False)
    
    # Calculate hourly averages for the lines
    demand_mean = np.array([np.mean(total_demand[hours[mask] == h]) for h in range(hours_per_day)])
    supply_mean = np.array([np.mean(total_supply[hours[mask] == h]) for h in range(hours_per_day)])
    
    ax1.plot(time_axis, demand_mean, color='#2c3e50', label='Total System Demand', linewidth=3, linestyle='-')
    ax1.plot(time_axis, supply_mean, color='#e67e22', label='Total System Generation', linewidth=2.5, linestyle='--')
    
    ax1.set_xlabel('Hour of Day', fontweight='bold')
    ax1.set_ylabel('Power (MW)', fontweight='bold')
    ax1.set_title(f'Demand vs. Supply Balance ({int(target_frac*100)}% Renewable)', fontweight='bold', pad=10)
    ax1.set_xticks(range(0, 25, 3))
    ax1.set_xticklabels([f'{h:02d}:00' for h in range(0, 25, 3)])
    ax1.set_xlim(0, 24)
    ax1.legend(loc='best', frameon=True, shadow=True)
    ax1.grid(True, alpha=0.3)
    
    # ========== PLOT 2: Daily Generation Mix (Stacked Area) ==========
    ax2 = fig.add_subplot(gs[0, 1])
    
    # Calculate the mix for the target fraction
    # Groups: External Grid, Conventional, Renewables
    # Note: If we had solar/wind flags, we'd split them here.
    # For now, we show the 3 main pillars.
    mix_ext = np.array([np.mean(np.sum(p_ext[mask][hours[mask] == h], axis=1)) for h in range(hours_per_day)])
    mix_conv = np.array([np.mean(np.sum(p_conv[mask][hours[mask] == h], axis=1)) for h in range(hours_per_day)])
    mix_ren = np.array([np.mean(np.sum(p_ren[mask][hours[mask] == h], axis=1)) for h in range(hours_per_day)])
    
    # Stack the data
    stack_data = np.vstack([mix_ext, mix_conv, mix_ren])
    stack_labels = ['External Grid', 'Conventional Gen', 'Renewable Gen']
    stack_colors = ['#34495e', '#95a5a6', '#2ecc71']
    
    ax2.stackplot(time_axis, stack_data, labels=stack_labels, colors=stack_colors, alpha=0.8)

    ax2.set_xlabel('Hour of Day', fontweight='bold')
    ax2.set_ylabel('Generation (MW)', fontweight='bold')
    ax2.set_title('Daily Generation Mix', fontweight='bold', pad=10)
    ax2.set_xticks(range(0, 25, 3))
    ax2.set_xticklabels([f'{h:02d}:00' for h in range(0, 25, 3)])
    ax2.set_xlim(0, 24)
    ax2.legend(loc='upper right', frameon=True, shadow=True, fontsize=8)
    ax2.grid(True, alpha=0.3)
    
    # ========== PLOT 3: Renewable Generation by Level ==========
    ax3 = fig.add_subplot(gs[1, 0])
    
    ren_by_level = []
    labels = []
    for i, frac in enumerate(unique_fracs):
        mask = np.abs(ren_fracs - frac) < 0.05
        total_ren = np.sum(p_ren[mask], axis=1)
        ren_by_level.append(total_ren)
        labels.append(f'{int(frac*100)}%')
    
    bp = ax3.boxplot(ren_by_level, tick_labels=labels, patch_artist=True,
                     boxprops=dict(facecolor='lightblue', alpha=0.7),
                     medianprops=dict(color='darkred', linewidth=2),
                     whiskerprops=dict(linewidth=1.5),
                     capprops=dict(linewidth=1.5))
    
    # Color boxes with gradient
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax3.set_xlabel('Renewable Penetration Level', fontweight='bold')
    ax3.set_ylabel('Total Renewable Generation (MW)', fontweight='bold')
    ax3.set_title('Renewable Generation Distribution', fontweight='bold', pad=10)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # ========== PLOT 4: Voltage Health & Data Diversity ==========
    ax4 = fig.add_subplot(gs[1, 1])
    
    # Calculate voltage statistics
    vm_mean = np.mean(vm, axis=0)  # Mean voltage per bus
    vm_std = np.std(vm, axis=0)    # Std voltage per bus
    
    # Create scatter plot: x=bus index, y=mean voltage, size=std
    bus_indices = np.arange(n_buses)
    scatter = ax4.scatter(bus_indices, vm_mean, s=vm_std*500, 
                         c=vm_std, cmap='RdYlGn_r', alpha=0.6, edgecolors='black', linewidth=0.5)
    
    # Add voltage limits
    v_min = physics['v_min']
    v_max = physics['v_max']
    ax4.axhline(v_min, color='red', linestyle='--', linewidth=2, alpha=0.7, label=f'Min Limit ({v_min} p.u.)')
    ax4.axhline(v_max, color='red', linestyle='--', linewidth=2, alpha=0.7, label=f'Max Limit ({v_max} p.u.)')
    ax4.axhline(1.0, color='green', linestyle=':', linewidth=1.5, alpha=0.5, label='Nominal (1.0 p.u.)')
    
    ax4.set_xlabel('Bus Index', fontweight='bold')
    ax4.set_ylabel('Mean Voltage (p.u.)', fontweight='bold')
    ax4.set_title('Voltage Health (bubble size = variability)', fontweight='bold', pad=10)
    ax4.set_ylim(max(0.85, vm_mean.min() - 0.02), min(1.15, vm_mean.max() + 0.02))
    ax4.legend(loc='best', frameon=True, shadow=True, fontsize=9)
    ax4.grid(True, alpha=0.3)
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax4, label='Voltage Std Dev (p.u.)')
    cbar.ax.tick_params(labelsize=9)
    
    # Main title
    fig.suptitle(f'Data Profile Analysis - {case_name.upper()} System ({n_buses} buses, {s_base:.0f} MVA base)',
                 fontsize=16, fontweight='bold', y=0.995)
    
    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    return output_path
