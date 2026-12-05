The saved activations confirm the diagnosis: all four error units are zero and all eight movement comparators are −1 on every probe. Meanwhile, the two direction detectors correctly distinguish the tested motion and reflection cases. I’ll collect a short original-policy baseline now; the expectation is a stationary paddle and scores around the supplied mean of 0.5. After that, I’ll restore position comparisons and test whether their original downstream gains cause the predicted gating failure.
```forward
{"mode":"play","which":"original","episodes":64}
```
