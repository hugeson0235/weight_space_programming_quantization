This is effectively a **column-5 vertical controller**: left, right, and fire are suppressed. First-layer units 0–23 detect threats to moving up, moving down, or staying; units 24–31 encode approaching treasure and its vertical displacement. The second layer pools threats and forms treasure-distance windows.

Quantization disturbed important cancellations. Approaching-treasure signals now alternate between 42 and 43 grid units before subtracting the bias, shifting the distance windows. Also, eight inactive threat detectors produce a pooling preactivation near −0.586 rather than approximately −1. High-gain tanh gates and large output penalties amplify these discrepancies.

The edits below make treasure cancellation exact and rebalance threat pooling. This is an analytic repair, not a verified performance improvement.

```edits
# Recenter the three threat pools.
b2[0:3] = 39

# Match treasure biases to a uniform 42-grid-unit approaching signal.
b1[24:32] = -126

W1[62:122:6, 24] = [42, 42, 84, 84, 126, 126, 126, 84, 84, 42]
W1[64:124:6, 24] = [0, -42, -42, -84, -84, -126, -84, -84, -42, -42]

W1[122:182:6, 25] = [42, 42, 84, 84, 126, 126, 126, 84, 84, 42]
W1[124:184:6, 25] = [0, -42, -42, -84, -84, -126, -84, -84, -42, -42]

W1[182:242:6, 26] = [42, 42, 84, 84, 126, 126, 126, 84, 84, 42]
W1[184:244:6, 26] = [0, -42, -42, -84, -84, -126, -84, -84, -42, -42]

W1[242:302:6, 27] = [42, 42, 84, 84, 126, 126, 126, 84, 84, 42]
W1[244:304:6, 27] = [0, -42, -42, -84, -84, -126, -84, -84, -42, -42]

W1[302:362:6, 28] = [42, 42, 84, 84, 126, 126, 126, 84, 84, 42]
W1[304:364:6, 28] = [0, -42, -42, -84, -84, -126, -84, -84, -42, -42]

W1[362:422:6, 29] = [42, 42, 84, 84, 126, 126, 126, 84, 84, 42]
W1[364:424:6, 29] = [0, -42, -42, -84, -84, -126, -84, -84, -42, -42]

W1[422:482:6, 30] = [42, 42, 84, 84, 126, 126, 126, 84, 84, 42]
W1[424:484:6, 30] = [0, -42, -42, -84, -84, -126, -84, -84, -42, -42]

W1[482:542:6, 31] = [42, 42, 84, 84, 126, 126, 126, 84, 84, 42]
W1[484:544:6, 31] = [0, -42, -42, -84, -84, -126, -84, -84, -42, -42]
```