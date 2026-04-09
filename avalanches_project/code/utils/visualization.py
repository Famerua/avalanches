import numpy as np
import matplotlib.pyplot as plt
from calculations import cross_correlation_matrix, count_clusters, fit_power_law_before_dropoff
from scipy.stats import linregress
import pandas as pd
import os           




def visualize_binary_matrix(
    matrix_ds,
    delta_t,
    base_dt,
    start_time_sec,
    end_time_sec,
    start_channel,
    num_channels,
    output_prefix
):
    """
    Visualize a binary downsampled matrix of activity for a specific Δt.
    
    Parameters
    ----------
    matrix_ds : np.ndarray
        Downsampled binary matrix (channels × timepoints)
    delta_t : float
        Bin size in milliseconds
    base_dt : float
        Base sampling interval in milliseconds (e.g. 2 ms for 500 Hz)
    start_time_sec : float
        Start time in seconds for visualization
    end_time_sec : float
        End time in seconds for visualization
    start_channel : int
        Index of the first channel to visualize
    num_channels : int
        Number of channels to display
    output_prefix : str
        Prefix for saved figure filename
    """
    
    # Convert seconds → downsampled indices
    samples_per_bin = delta_t / base_dt  # factor used during downsampling
    start_idx = int(start_time_sec * 1000 / delta_t)
    end_idx = int(end_time_sec * 1000 / delta_t)
    end_idx = min(end_idx, matrix_ds.shape[1])  # safety limit

    # Time axis in seconds
    time_sec = np.arange(start_idx, end_idx) * (delta_t / 1000)

    # Select channels
    ch_start = start_channel
    ch_end = start_channel + num_channels
    sub_matrix = matrix_ds[ch_start:ch_end, start_idx:end_idx]

    # Time axis (seconds)
    time_sec = np.arange(start_idx, end_idx) * (delta_t / 1000)

    # Select channels
    ch_start = start_channel
    ch_end = start_channel + num_channels
    sub_matrix = matrix_ds[ch_start:ch_end, start_idx:end_idx]

    # Get coordinates of points where value == 1
    ch_indices, time_indices = np.where(sub_matrix == 1)
    times = time_sec[time_indices]
    chans = ch_start + ch_indices
    # Create figure
    fig, ax = plt.subplots(figsize=(15, 6))


    ax.scatter(times, chans, s=6, color='black', marker='.', alpha=0.7)

    ax.set_xlabel("Time (s)", fontsize = 16)
    ax.set_ylabel("Channels", fontsize = 16)
    ax.set_title(f"nLFP (Δt = {delta_t} ms)", fontsize = 17)

    # Only first and last channel labels
    ax.set_yticks([ch_start + 0.5, ch_start + num_channels - 0.5])
    ax.set_yticklabels([f"{ch_start+1}", f"{ch_start + num_channels}"], fontsize = 17)


    output_filename = f"results/images/{output_prefix}_binary_matrix_dt_{delta_t}ms_{start_time_sec:.1f}-{end_time_sec:.1f}s.png"
    fig.savefig(output_filename, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ Saved: {output_filename}")

def vis_cross_corr(matrixes_list, names_list, delta_t, t_min, t_max):
    plt.figure(figsize=(8, 5))
    for idx, arr in enumerate(matrixes_list):
        print
        t, corr = cross_correlation_matrix(arr,delta_t)
        mask = (t >= t_min) & (t <= t_max)
        plt.plot(t[mask], corr[mask], label=f'{names_list[idx]}', alpha=0.8)

    plt.axvline(0, color='k', linestyle='--', linewidth=0.7)
    plt.xlabel('t (s)')
    plt.ylabel('Mean ccf' )
    #plt.title(f'Cross-correlation between channels ({t_min:.0f} to {t_max:.0f} s)')
    plt.legend()
    plt.tight_layout()
    output_filename = f"/content/drive/MyDrive/avalanches_project/results/images/cross_corr_{names_list}_dt_{delta_t}ms_{t_min:.1f}-{t_max:.1f}s.png"
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ Saved: {output_filename}")
    


def plot_alpha_distributions(matrices_list, delta_ts,output_prefix, base_dt=2, num_channels=64, num_bins=28):
    """
    Analyzes and plots avalanche size distributions (alpha) for a list of binary matrices.

    Parameters:
    ----------
    matrices_list : list of np.ndarray
        List of binary matrices (channels x timepoints) for each delta_t.
    delta_ts : list
        List of delta_t values corresponding to the matrices.
    base_dt : int
        Base sampling interval (not used in this mock, but kept for signature).
    num_channels : int
        Total number of channels.
    num_bins : int
        Number of bins for the histogram.

    Returns:
    -------
    tuple (dict, dict)
        - alpha_results: Dictionary of {f'dt_{delta_t}': slope}
        - alpha_errors: Dictionary of {f'dt_{delta_t}': std_err}
    """
    alpha_results = {}
    alpha_errors = {}
    data_for_csv = []
    # Define colors for plotting
    colors =  ['blue', 'green', 'orange', 'red', 'purple']

    # --- Determine universal bins ---
    all_cluster_lengths = []
    for matrix_idx, current_matrix in enumerate(matrices_list):
        length = current_matrix.shape[1]
        cluster_counts, _, _ = count_clusters(current_matrix, 0, num_channels, length)
        if cluster_counts:
            all_cluster_lengths.extend(list(cluster_counts.keys()))

    universal_bins = []
    if all_cluster_lengths:
        min_len = min(all_cluster_lengths) if min(all_cluster_lengths) > 0 else 1
        max_len = max(all_cluster_lengths) + 1
        universal_bins = np.logspace(np.log10(min_len), np.log10(max_len), num=num_bins)
    else:
        print("Warning: No clusters found to determine bins.")
        return {}, {} # Return empty if no data
    # --- End of universal bin calculation ---

    # Create a single figure for all delta_t distributions
    fig, ax1 = plt.subplots(nrows=1, ncols=1, figsize=(10, 6))

    for matrix_idx, current_matrix in enumerate(matrices_list):
        delta_t = delta_ts[matrix_idx]
        color = colors[matrix_idx % len(colors)] # Cycle through colors
        print(f"Processing Δt = {delta_t} ms")

        length = current_matrix.shape[1]
        cluster_counts, _, _ = count_clusters(current_matrix, 0, num_channels, length)

        if not cluster_counts:
            print(f"  Skipping Δt = {delta_t} ms, no clusters found.")
            continue

        cluster_lengths = np.array(list(cluster_counts.keys()))
        counts = np.array(list(cluster_counts.values()))

        hist, bin_edges = np.histogram(cluster_lengths, bins=universal_bins, weights=counts, density=True)
        bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])
        valid = hist > 0

        if not np.any(valid):
            print(f"  Skipping Δt = {delta_t} ms, no valid histogram bins.")
            continue

        binned_sizes = bin_centers[valid]
        binned_probs = hist[valid]

        slope, intercept, x_fit, y_fit = fit_power_law_before_dropoff(binned_sizes, binned_probs)

        # Plot the binned avalanche size distribution
        ax1.loglog(binned_sizes, binned_probs, 'o-', markersize=6, color=color, label=f' Δt = {delta_t} ms')

        # Plot the fitted power law line
        if x_fit.any():
            ax1.loglog(x_fit, y_fit, '--', color=color)

        # Store fitted alpha coefficient and error
        alpha_results[f'dt_{delta_t}'] = slope
        
        # Calculate error
        current_error = np.nan # <-- ADDED: Initialize error for this loop
        if len(binned_sizes) > 1:
            try:
                # Ensure valid inputs for linregress
                valid_log_fit = np.isfinite(np.log10(binned_sizes)) & np.isfinite(np.log10(binned_probs))
                if np.sum(valid_log_fit) > 1:
                    _, _, _, _, std_err = linregress(np.log10(binned_sizes[valid_log_fit]), 
                                                      np.log10(binned_probs[valid_log_fit]))
                    alpha_errors[f'dt_{delta_t}'] = std_err
                    current_error = std_err # <-- ADDED: Store for CSV
                else:
                     alpha_errors[f'dt_{delta_t}'] = np.nan
            except ValueError:
                 alpha_errors[f'dt_{delta_t}'] = np.nan
        else:
            alpha_errors[f'dt_{delta_t}'] = np.nan

        # --- ADDED: Append data for CSV ---
        data_for_csv.append({
            'delta_t': delta_t,
            'alpha_value': slope,
            'std_error': current_error
        })

        # --- Shuffled data (as in original) ---
        shuffled_matrix = np.copy(current_matrix)
        np.random.shuffle(shuffled_matrix.T)
        shuffled_cluster_counts, _, _ = count_clusters(shuffled_matrix, 0, num_channels, length)

        if shuffled_cluster_counts:
            shuffled_cluster_lengths = np.array(list(shuffled_cluster_counts.keys()))
            shuffled_counts = np.array(list(shuffled_cluster_counts.values()))
            shuffled_hist, shuffled_bin_edges = np.histogram(shuffled_cluster_lengths, bins=universal_bins, weights=shuffled_counts, density=True)
            shuffled_bin_centers = np.sqrt(shuffled_bin_edges[:-1] * shuffled_bin_edges[1:])
            shuffled_valid = shuffled_hist > 0

            if np.any(shuffled_valid):
                ax1.loglog(shuffled_bin_centers[shuffled_valid], shuffled_hist[shuffled_valid], 'x--', markersize=6, color=color, alpha=0.6)
        # --- End of shuffling ---

    # Set labels and title for the plot
    ax1.set_ylim(bottom=1e-6) # Use 1e-6 instead of 10**(-6)
    ax1.set_xlabel('Avalanche Size (S)')
    ax1.set_ylabel('Probability P(S)')
    ax1.set_title('Avalanche Size Distribution (Alpha)')
    ax1.grid(True, which="both", linestyle="--", alpha=0.3)
    ax1.legend()

    # Save the figure
    plt.tight_layout()
    output_filename = f"results/images/{output_prefix}_alpha_distributions.png"
    # os.makedirs(os.path.dirname(output_filename), exist_ok=True) # Uncomment if using subdirs
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"✅ Saved alpha figure: {output_filename}")
    plt.show()

    output_csv_filename = f"results/tables/{output_prefix}_alpha_distributions.csv"
        # --- ADDED: Save results to CSV ---
    if data_for_csv: # Only save if we have data
        try:
            df = pd.DataFrame(data_for_csv)
            df = df.sort_values(by='delta_t') # Good practice to sort
            df.to_csv(output_csv_filename, index=False)
            print(f"✅ Saved alpha values to: {output_csv_filename}")
        except Exception as e:
            print(f"Error: Could not save CSV file. {e}")
    else:
        print("ℹ️ No data to save to CSV (no valid clusters found).")
    # --- End of CSV saving ---
    return alpha_results, alpha_errors



def plot_beta_fits(all_alpha_results, all_alpha_errors, delta_ts, file_names):
    """
    Plots alpha values vs. delta_t for one or more datasets on a single canvas,
    fits the slope (beta), and saves the beta/std_err for each dataset to a CSV.

    Parameters:
    ----------
    all_alpha_results : dict
        A dictionary where each key is a dataset name and each value is the 
        alpha_results dictionary (e.g., {'dt_2': -1.5, ...}).
        
    all_alpha_errors : dict
        A dictionary structured like all_alpha_results, but containing the
        alpha_errors dictionaries.
        
    delta_ts : list
        A list of delta_t values (must match those used to generate the alpha results).
        
    file_names : str
        A base name used for the combined output *image* file.
    """

    betas = []
    beta_errors = []
    plt.figure(figsize=(10, 6))

    dataset_names = list(all_alpha_results.keys())
    delta_ts_log = np.log10(delta_ts) # Use log scale for delta_t for fitting
    
    # Define colors for the different datasets
    colors = ['blue', 'green', 'orange', 'red', 'purple']

    for i, dataset_name in enumerate(dataset_names):
        alpha_results = all_alpha_results[dataset_name]
        alpha_errors = all_alpha_errors[dataset_name]
        color = colors[i]
        
        alphas = np.array([alpha_results.get(f'dt_{dt}', np.nan) for dt in delta_ts])
        errors = np.array([alpha_errors.get(f'dt_{dt}', np.nan) for dt in delta_ts])

        valid_indices = ~np.isnan(alphas)
        valid_delta_ts_log = delta_ts_log[valid_indices]
        valid_alphas = alphas[valid_indices]
        valid_delta_ts = np.array(delta_ts)[valid_indices]

        if len(valid_delta_ts_log) > 1: # Need at least 2 points to fit a line
            beta, intercept, r_value, p_value, std_err = linregress(valid_delta_ts_log, valid_alphas)

            # --- START: Modified Section to Save CSV ---
            # Define output directory and ensure it exists
            output_dir = "results/tables/"
            os.makedirs(output_dir, exist_ok=True)
            
            # Define the CSV filename using the current dataset_name
            output_csv_filename = f"{output_dir}{dataset_name}_beta_distributions.csv"
            
            # Create a dictionary and DataFrame for the data
            beta_data = {'beta': [beta], 'std_err': [std_err]}
            df = pd.DataFrame(beta_data)
            betas.append(beta)
            beta_errors.append(std_err)
            # Save the DataFrame to a CSV file
            df.to_csv(output_csv_filename, index=False)
            print(f"✅ Saved beta data: {output_csv_filename}")
            # --- END: Modified Section ---

            # Plot the alpha values
            plt.plot(valid_delta_ts, valid_alphas, 'o-', label=f'{dataset_name} (β = {beta:.2f})', color=color, alpha = 0.3)

            # Plot the fitted regression line
            x_fit_log = np.linspace(min(valid_delta_ts_log), max(valid_delta_ts_log), 100)
            y_fit = beta * x_fit_log + intercept
            x_fit_linear = 10**x_fit_log # Convert back to linear scale for plotting
            
            plt.plot(x_fit_linear, y_fit, '--', color=color, alpha=0.3) 

        elif len(valid_delta_ts_log) == 1:
            plt.plot(valid_delta_ts, valid_alphas, 'o-', label=f'{dataset_name} (N/A, 1 point)', color=color, alpha = 0.3)

    # --- Final plot formatting ---
    plt.xlabel('Δt (ms)')
    plt.ylabel('Alpha Coefficient (α)')
    plt.title('Alpha Coefficient vs. Δt (Beta Fit)')
    
    # --- THIS IS THE LINE YOU ASKED FOR ---
    plt.xscale('log') 
    # -------------------------------------
    
    # Ensure x-ticks show the actual delta_t values
    if delta_ts:
        plt.xticks(delta_ts, labels=[str(dt) for dt in delta_ts])
        
    plt.grid(True, which="both", linestyle="--", alpha=0.3)
    plt.legend()
    plt.tight_layout()

    # Invert y-axis if alphas are typically negative
    all_vals = [a for r in all_alpha_results.values() for a in r.values() if not np.isnan(a)]
    if all_vals and all(a < 0 for a in all_vals):
         plt.ylim(top=0)

    # Ensure the image output directory exists
    os.makedirs("results/images/", exist_ok=True)
    output_filename = f"results/images/{file_names}_beta_distributions.png"
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"✅ Saved beta figure: {output_filename}")
    plt.show()
    return betas, beta_errors



def plot_alpha_distributions_norm(matrices_list, delta_ts,output_prefix, beta, delta_t_dev, scaling_exp, num_channels=64, num_bins=28):
    """
    Analyzes and plots avalanche size distributions (alpha) for a list of binary matrices.

    Parameters:
    ----------
    matrices_list : list of np.ndarray
        List of binary matrices (channels x timepoints) for each delta_t.
    delta_ts : list
        List of delta_t values corresponding to the matrices.
    base_dt : int
        Base sampling interval (not used in this mock, but kept for signature).
    num_channels : int
        Total number of channels.
    num_bins : int
        Number of bins for the histogram.

    Returns:
    -------
    tuple (dict, dict)
        - alpha_results: Dictionary of {f'dt_{delta_t}': slope}
        - alpha_errors: Dictionary of {f'dt_{delta_t}': std_err}
    """
    alpha_results = {}
    alpha_errors = {}
  
    # Define colors for plotting
    colors =  ['blue', 'green', 'orange', 'red', 'purple']

    # --- Determine universal bins ---
    all_cluster_lengths = []
    for matrix_idx, current_matrix in enumerate(matrices_list):
        length = current_matrix.shape[1]
        cluster_counts, _, _ = count_clusters(current_matrix, 0, num_channels, length)
        if cluster_counts:
            all_cluster_lengths.extend(list(cluster_counts.keys()))

    universal_bins = []
    if all_cluster_lengths:
        min_len = min(all_cluster_lengths) if min(all_cluster_lengths) > 0 else 1
        max_len = max(all_cluster_lengths) + 1
        universal_bins = np.logspace(np.log10(min_len), np.log10(max_len), num=num_bins)
    else:
        print("Warning: No clusters found to determine bins.")
        return {}, {} # Return empty if no data
    # --- End of universal bin calculation ---

    # Create a single figure for all delta_t distributions
    fig, ax1 = plt.subplots(nrows=1, ncols=1, figsize=(10, 6))

    for matrix_idx, current_matrix in enumerate(matrices_list):
        delta_t = delta_ts[matrix_idx]
        color = colors[matrix_idx % len(colors)] # Cycle through colors
        print(f"Processing Δt = {delta_t} ms")

        length = current_matrix.shape[1]
        cluster_counts, _, _ = count_clusters(current_matrix, 0, num_channels, length)

        if not cluster_counts:
            print(f"  Skipping Δt = {delta_t} ms, no clusters found.")
            continue

        cluster_lengths = np.array(list(cluster_counts.keys()))
        counts = np.array(list(cluster_counts.values()))

        hist, bin_edges = np.histogram(cluster_lengths, bins=universal_bins, weights=counts, density=True)
        bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])
        valid = hist > 0

        if not np.any(valid):
            print(f"  Skipping Δt = {delta_t} ms, no valid histogram bins.")
            continue

        binned_sizes = bin_centers[valid]
        binned_probs = hist[valid]
        corr_coef = (delta_t/delta_t_dev)**(-beta)

    
        # Plot the binned avalanche size distribution
        ax1.loglog(binned_sizes*corr_coef, binned_probs*(delta_t**scaling_exp), 'o-', markersize=6, color=color, label=f' Δt = {delta_t} ms')



    # Set labels and title for the plot
    ax1.set_ylim(bottom=1e-6) # Use 1e-6 instead of 10**(-6)
    ax1.set_xlabel(rf"$S *\frac{{\Delta t}}{{{delta_t_dev}}} \, t^{{-{beta:.2f}}}$")


    ax1.set_ylabel(f"$P(S)\Delta t^{{{scaling_exp}}}$")
    ax1.set_title('Avalanche Size Distribution (Alpha)')
    ax1.grid(True, which="both", linestyle="--", alpha=0.3)
    ax1.legend()

    # Save the figure
    plt.tight_layout()
    output_filename = f"results/images/{output_prefix}_alpha_distributions_normalised.png"
    # os.makedirs(os.path.dirname(output_filename), exist_ok=True) # Uncomment if using subdirs
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"✅ Saved alpha figure: {output_filename}")
    plt.show()

   