The controlled scenes show a clear failure: the quantized policy stays still with at least 99.7% probability even when an unobstructed treasure is one row away. It does escape immediate enemy threats, so the basic collision-avoidance pathways are still functioning. I’ll collect an episode baseline next, then inspect the hidden activations to determine how much of the pursuit failure comes from the output offset versus the treasure decoder.

```forward
{"mode":"play","which":"original","episodes":128}
```