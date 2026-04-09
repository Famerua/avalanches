import numpy as np
from scipy.signal import correlate
from collections import Counter
from scipy.stats import linregress

def downsample_binary_matrix(filtered_matrix, delta_t, base_dt):

    if delta_t % base_dt != 0:
        raise ValueError(f"delta_t shold be multiple {base_dt} ms!")

    factor = delta_t // base_dt
    num_channels, num_timepoints = filtered_matrix.shape
    new_timepoints = num_timepoints // factor
   

    matrix_down = np.zeros((num_channels, new_timepoints), dtype=int)
    for i in range(new_timepoints):
        matrix_down[:, i] = np.any(filtered_matrix[:, i * factor:(i + 1) * factor], axis=1)

    #print(matrix_down.shape)
    return matrix_down



def generate_n_lfp_occurance(signal, mean_values = None, std_values = None, sd = 3, delta_ts = [2,4,8,16,32], base_dt=2):
    
    filtered_matrix = np.zeros_like(signal, dtype=int)

    if mean_values is None:
        mean_values = np.mean(signal, axis=1)
    if std_values is None:
        std_values = np.std(signal, axis=1)
   

    threshold_values = mean_values - sd * std_values  

    
    for i in range(signal.shape[0]):  
        filtered_matrix[i, :] = np.where(signal[i, :] < threshold_values[i], 1, 0)
    
    occurancies = []

    for delta_t in delta_ts:
        matrix_ds = downsample_binary_matrix(filtered_matrix, delta_t, base_dt)
        occurancies.append(matrix_ds)

    return occurancies
        

        
def cross_correlation_matrix(data, delta_t):
    """
    Compute cross-correlation between all pairs of channels in a binary matrix.
    Returns the mean correlation (averaged over pairs) as a function of lag.
    """
    n_channels, n_bins = data.shape
    data = data - data.mean(axis=1, keepdims=True)
    lags = np.arange(-n_bins + 1, n_bins)
    mean_cross_corr = None
    n_pairs = 0

    for i in range(data.shape[0]):
        for j in range(data.shape[0]):
            if i != j:
                cc = correlate(data[i], data[j], mode='full').astype(np.float32)
                denom = np.sqrt(np.sum(data[i] ** 2) * np.sum(data[j] ** 2))
                if denom > 0:
                    cc /= denom
                if mean_cross_corr is None:
                    mean_cross_corr = cc
                else:
                    mean_cross_corr += cc
                n_pairs += 1
   

    mean_cross_corr /= n_pairs
    return lags * delta_t/1000, mean_cross_corr

def count_clusters(matrix, n_chan_min, n_chan_max, length):

    matrix_slice = matrix[n_chan_min:n_chan_max, :length]

    cluster_lifetimes = []
    cluster_sizes = []
    avalanches = []
    current_cluster = []

    for t in range(length):
        active_count = np.sum(matrix_slice[:, t]) 
        if active_count > 0:
            current_cluster.append(active_count)
        else:
            if current_cluster:
                cluster_lifetimes.append(len(current_cluster))
                cluster_sizes.append(sum(current_cluster))
                avalanches.append(current_cluster.copy())
                current_cluster = []

    # если лавина не закончилась
    if current_cluster:
        cluster_lifetimes.append(len(current_cluster))
        cluster_sizes.append(sum(current_cluster))
        avalanches.append(current_cluster.copy())

    cluster_lifetime_counts = Counter(cluster_lifetimes)
    cluster_sizes_counts = Counter(cluster_sizes)
    return cluster_sizes_counts, cluster_lifetime_counts, avalanches




def fit_power_law_before_dropoff(binned_sizes, binned_probs):
    """
    Identifies the drop-off point in a log-log plot and fits a linear regression
    to the data before the drop-off.

    Parameters:
    binned_sizes (array-like): The x-values (e.g., avalanche sizes) on a log scale.
    binned_probs (array-like): The y-values (e.g., probabilities) on a log scale.

    Returns:
    tuple: A tuple containing:
        - slope (float): The slope of the fitted linear regression line.
        - intercept (float): The intercept of the fitted linear regression line.
        - x_fit (array-like): X-values for plotting the fitted line.
        - y_fit (array-like): Y-values for plotting the fitted line.
    """
    # Calculate slopes between consecutive points on the log-log plot
    log_sizes = np.log10(binned_sizes)
    log_probs = np.log10(binned_probs)
    slopes = np.diff(log_probs) / np.diff(log_sizes)

    # Determine the index corresponding to the start of the right half of the data
    right_half_start_index = len(slopes) // 2

    # Find the index of the most abrupt slope change (most negative slope) within the right half
    most_abrupt_slope_index_right_half = np.argmin(slopes[right_half_start_index:])

    # Adjust the index to be relative to the original slopes array
    most_abrupt_slope_index = right_half_start_index + most_abrupt_slope_index_right_half

    # The drop-off point is the point *after* the most abrupt slope change
    drop_off_index = most_abrupt_slope_index + 1

    # Select data points before the drop-off index
    filtered_sizes = np.array(binned_sizes)[:drop_off_index]
    filtered_probs = np.array(binned_probs)[:drop_off_index]

    # Apply log10 transform to the filtered data
    log_filtered_sizes = log_sizes[:drop_off_index]
    log_filtered_probs = log_probs[:drop_off_index]

    # Perform linear regression on the log-transformed data
    slope, intercept, r_value, p_value, std_err = linregress(log_filtered_sizes, log_filtered_probs)

    # Generate x-values for the fitted line (in original scale)
    x_fit = np.logspace(np.log10(min(filtered_sizes)), np.log10(max(filtered_sizes)), 100)

    # Calculate corresponding y-values for the fitted line
    log10_y_fit = slope * np.log10(x_fit) + intercept

    # Convert y-values back to original scale
    y_fit = 10**log10_y_fit

    return slope, intercept, x_fit, y_fit