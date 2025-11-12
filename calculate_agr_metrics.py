import numpy as np
import pandas as pd


def get_agr_metrics(x, y):
    """
    Calculate metrics of agreement as described in the paper:
    
    Duveiller, Fasbender & Meroni (2016) Revisiting the concept of 
    a symmetric index of agreement for continuous datasets. 
    Scientific Reports volume 6, Article number: 19401 
    https://doi.org/10.1038/srep19401
    
    Please cite accordingly if you use this function.
    
    Parameters
    ----------
    x : array-like
        First vector of values
    y : array-like
        Second vector of values
        
    Returns
    -------
    pd.DataFrame
        DataFrame containing agreement metrics: L, L.unsys, f.sys, r, b, a, rmsd, bias
    """
    # Convert to numpy arrays
    x = np.array(x)
    y = np.array(y)
    
    # Size of the vectors (should be the same)
    n = len(x)
    
    if n <= 1 or len(y) != n:
        return pd.DataFrame({
            'L': [np.nan],
            'L_unsys': [np.nan],
            'f_sys': [np.nan],
            'r': [np.nan],
            'b': [np.nan],
            'a': [np.nan],
            'rmsd': [np.nan],
            'bias': [np.nan]
        })
    
    # Pearson moment-product coefficient of correlation
    r = np.corrcoef(x, y)[0, 1]
    
    # Means of the vectors
    x_m = np.mean(x)
    y_m = np.mean(y)
    
    # Covariance matrix (2x2 symmetric)
    S = np.cov(x, y)
    
    # Eigen decomposition (sorted to match R's descending order)
    eigenvalues, eigenvectors = np.linalg.eigh(S)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    h = np.column_stack([x - x_m, y - y_m]) @ eigenvectors[:, 1]
    
    # Kappa value to adjust when correlation is negative
    dot_sum = np.sum((x - x_m) * (y - y_m))
    if np.isnan(r):
        K = np.nan
    else:
        K = (1 if r < 0 else 0) * 2 * np.abs(dot_sum)
    
    # Sum of squared differences (SSD)
    SSD = np.sum((x - y) ** 2)
    
    # Sum of squared (unsystematic) differences
    SSDu = np.round(np.sum(2 * (h) ** 2), decimals=12)
    
    # Sum of squared (systematic) differences (as diff of both)
    SSDs = SSD - SSDu
    
    # The denominator, which maximizes the differences
    D = np.sum((x - x_m) ** 2) + np.sum((y - y_m) ** 2) + n * (x_m - y_m) ** 2 + K
    
    # Calc Lambda, the symmetric index of agreement
    L = np.round(1 - SSD / D, decimals=12)
    
    # Calc the unsystematic component of the index of agreement
    L_unsys = np.round(1 - SSDu / D, decimals=12)
    
    # Calc the fraction of systematic differences that are systematic
    f_sys = np.round(SSDs / SSD, decimals=12)
    
    # Calculate regression coefficients
    b = (eigenvalues[0] - S[0, 0]) / S[0, 1]
    a = y_m - b * x_m
    
    # Calc/report root mean square deviation (for comparison)
    rmsd = np.sqrt(SSD)
    
    # Add standard bias (for comparison)
    bias = np.mean(y - x)
    
    return pd.DataFrame({
        'L': [L],
        'L_unsys': [L_unsys],
        'f_sys': [f_sys],
        'r': [r],
        'b': [b],
        'a': [a],
        'rmsd': [rmsd],
        'bias': [bias]
    })


if __name__ == "__main__":
    # Example usage
    x = np.array([1, 2, 3, 4, 5])
    y = np.array([1.1, 2.2, 2.9, 4.1, 5.0])
    
    metrics = get_agr_metrics(x, y)
    print("Agreement Metrics:")
    print(metrics)
