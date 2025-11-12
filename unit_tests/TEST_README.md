# Testing Agreement Metrics Implementation

## Running the Tests

### Prerequisites

**Python:**
- numpy
- pandas

**R:**
- jsonlite package

Install R package if needed:
```r
install.packages("jsonlite")
```

### Run Tests

```bash
python test_agr_metrics.py
```

## Test Cases

The test suite includes:

1. **Linear relationship with noise** - 10 data points with small deviations
2. **Scattered data** - 5 data points with more variation
3. **Agreement** - Identical x and y values
4. **Edge case: single value** - Verifies NaN handling
5. **Edge case: empty arrays** - Verifies NaN handling