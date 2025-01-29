import numpy as np

def interquartile_mean(data, axis=None):
    # Compute Q1 and Q3 along the specified axis
    Q1 = np.percentile(data, 25, axis=axis, keepdims=True)
    Q3 = np.percentile(data, 75, axis=axis, keepdims=True)
    
    # Create a mask for filtering data points within the IQR
    mask = (data >= Q1) & (data <= Q3)
    
    # Apply the mask and compute the mean along the specified axis
    filtered_data = np.where(mask, data, np.nan)
    iqm = np.nanmean(filtered_data, axis=axis)
    std = np.nanstd(filtered_data, axis=axis)
    
    return iqm, std

# data = [np.ones(10) * i for i in range(10)]
# print(data)
# print(interquartile_mean(data, axis=0))