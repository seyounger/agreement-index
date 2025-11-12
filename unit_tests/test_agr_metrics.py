"""
Unit tests to verify Python and R implementations of agreement metrics produce identical results.
"""

import unittest
import numpy as np
import pandas as pd
import subprocess
import json
import warnings
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from calculate_agr_metrics import get_agr_metrics


class TestAgrMetrics(unittest.TestCase):
    """Test that Python implementation matches R implementation"""
    
    def setUp(self):
        """Set up test data"""
        # Test case 1: Simple linear relationship with some noise
        self.x1 = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        self.y1 = np.array([1.1, 2.2, 2.9, 4.1, 5.0, 6.2, 6.8, 8.1, 9.0, 10.1])
        
        # Test case 2: More scattered data
        self.x2 = np.array([10, 20, 30, 40, 50])
        self.y2 = np.array([12, 19, 35, 38, 51])
        
        # Test case 3: Perfect agreement
        self.x3 = np.array([1, 2, 3, 4, 5])
        self.y3 = np.array([1, 2, 3, 4, 5])
        
    def run_r_code(self, x, y):
        """Run R code and get metrics"""
        # Create R script to run
        r_script = f"""
source('calculate-agr-metrics.R')
x <- c({','.join(map(str, x))})
y <- c({','.join(map(str, y))})
result <- get.Agr.Metrics(x, y)
cat(jsonlite::toJSON(result, digits=12, na="string"))
"""
        
        # Run R script
        try:
            result = subprocess.run(
                ['Rscript', '--vanilla', '-e', r_script],
                capture_output=True,
                text=True,
                check=True
            )
            # Extract JSON from output (might have other messages)
            output = result.stdout.strip()
            # Find the JSON array (starts with [ and ends with ])
            start = output.find('[')
            end = output.rfind(']') + 1
            if start >= 0 and end > start:
                json_str = output[start:end]
                parsed = json.loads(json_str)
                if isinstance(parsed, list) and parsed:
                    record = parsed[0]
                    cleaned = {}
                    for key, value in record.items():
                        if isinstance(value, str):
                            lower = value.lower()
                            if lower in {"na", "nan"}:
                                cleaned[key] = np.nan
                            elif lower == "inf":
                                cleaned[key] = np.inf
                            elif lower == "-inf":
                                cleaned[key] = -np.inf
                            else:
                                cleaned[key] = float(value)
                        elif value is None:
                            cleaned[key] = np.nan
                        else:
                            cleaned[key] = value
                    return cleaned
                return parsed
            else:
                self.fail(f"Could not find JSON in R output: {output}")
        except subprocess.CalledProcessError as e:
            self.fail(f"R script failed: {e.stderr}")
        except FileNotFoundError:
            self.skipTest("R or Rscript not found in PATH")
    
    def compare_metrics(self, x, y, tolerance=1e-10):
        """Compare Python and R implementations"""
        # Suppress expected division by zero warning for perfect agreement case
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            # Get Python results
            py_result = get_agr_metrics(x, y)
        
        # Get R results
        r_result = self.run_r_code(x, y)
        
        # Column name mapping (Python uses underscores, R uses dots)
        column_map = {
            'L': 'L',
            'L_unsys': 'L.unsys',
            'f_sys': 'f.sys',
            'r': 'r',
            'b': 'b',
            'a': 'a',
            'rmsd': 'rmsd',
            'bias': 'bias'
        }
        
        # R returns a list with one dict, extract it
        if isinstance(r_result, list) and len(r_result) > 0:
            r_result = r_result[0]
        
        # Compare each metric
        for py_col, r_col in column_map.items():
            py_val = py_result[py_col].iloc[0]
            r_val = r_result.get(r_col, np.nan)
            if r_val is None:
                r_val = np.nan
            
            with self.subTest(metric=py_col):
                # Both NaN is OK (R may return NA/NaN/NULL)
                if np.isnan(py_val) and np.isnan(r_val):
                    continue
                if np.isinf(py_val) and np.isinf(r_val) and np.sign(py_val) == np.sign(r_val):
                    continue
                self.assertAlmostEqual(
                    py_val, r_val, delta=tolerance,
                    msg=f"{py_col}: Python={py_val}, R={r_val}"
                )
    
    def test_linear_relationship(self):
        """Test case 1: Linear relationship with noise"""
        self.compare_metrics(self.x1, self.y1)
    
    def test_scattered_data(self):
        """Test case 2: More scattered data"""
        self.compare_metrics(self.x2, self.y2)
    
    def test_perfect_agreement(self):
        """Test case 3: Perfect agreement"""
        self.compare_metrics(self.x3, self.y3)

    def test_strong_negative_correlation(self):
        """Dataset with negative correlation to validate eigenvector ordering"""
        x = np.array([0.4967141530112327, -0.13826430117118466, 0.6476885381006925,
                      1.5230298564080254, -0.23415337472333597])
        y = np.array([-0.23413695694918055, 1.5792128155073915, 0.7674347291529088,
                      -0.4694743859349521, 0.5425600435859647])
        self.compare_metrics(x, y)

    def test_zero_variance_series(self):
        """When one series is constant results should match R's NA/Inf semantics"""
        x = np.array([1, 1, 1, 1])
        y = np.array([1, 2, 3, 4])
        self.compare_metrics(x, y)
    
    def test_edge_case_single_value(self):
        """Test edge case: single value returns NaN"""
        x = np.array([1])
        y = np.array([1])
        result = get_agr_metrics(x, y)
        
        # All values should be NaN
        for col in result.columns:
            self.assertTrue(np.isnan(result[col].iloc[0]))
    
    def test_edge_case_empty(self):
        """Test edge case: empty arrays return NaN"""
        x = np.array([])
        y = np.array([])
        result = get_agr_metrics(x, y)
        
        # All values should be NaN
        for col in result.columns:
            self.assertTrue(np.isnan(result[col].iloc[0]))


if __name__ == '__main__':
    unittest.main(verbosity=2)
