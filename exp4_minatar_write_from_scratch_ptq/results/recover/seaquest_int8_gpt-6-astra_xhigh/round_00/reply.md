This sparse MLP implements a mostly fixed-column, left-facing controller. Its first layer detects the submarine’s row, approximate diver locations, nearby danger, and a low-oxygen surfacing condition. The second layer scores firing and vertical movement, with additional gates preventing unsafe surfacing.

Quantization perturbs both feature thresholds and carefully balanced offsets. For example, otherwise empty rows now produce different firing and movement baselines; tanh and the large output weights amplify those differences. The edits below approximately equalize those baselines, adjust one sensitive danger threshold, and compensate for relative output-offset rounding. This is an analytically motivated repair, not a verified score improvement.

```edits
# Adjust the sensitive column-7 danger threshold.
W1[103, 16] = 80
W1[163, 17] = 80
W1[223, 18] = 80
W1[283, 19] = 80
W1[343, 20] = 80
W1[403, 21] = 80
W1[463, 22] = 80
W1[523, 23] = 80

# Equalize quiet-state firing baselines while retaining strong row gating.
b2[0:8] = -73
W2[1, 0] = 85
W2[2, 1] = 96
W2[3, 2] = 103
W2[4, 3] = 106
W2[5, 4] = 107
W2[6, 5] = 106
W2[7, 6] = 103
W2[8, 7] = 96

# Match ordinary upward-movement baselines to the firing baselines.
b2[9:15] = -73
W2[3, 9] = 102
W2[4, 10] = 109
W2[5, 11] = 112
W2[6, 12] = 113
W2[7, 13] = 112
W2[8, 14] = 109

# Recalibrate the special oxygen-dependent ascent from row 2.
b2[8] = -123
W2[2, 8] = 120

# Match downward-movement baselines, retaining anticipatory danger inputs.
b2[16:24] = -73
W2[0, 16] = 81
W2[1, 17] = 92
W2[2, 18] = 99
W2[3, 19] = 102
W2[4, 20] = 103
W2[5, 21] = 102
W2[6, 22] = 99
W2[7, 23] = 96

# Use an otherwise unused constant unit for small relative logit corrections.
b2[26] = 1
W3[26, 4] = 6
W3[26, 5] = 1
```