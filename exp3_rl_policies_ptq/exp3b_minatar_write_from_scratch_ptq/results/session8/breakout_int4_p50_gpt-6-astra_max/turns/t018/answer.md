All sixteen interval probes matched the prediction, including the wall cases where only one paddle column is valid. The three failure configurations now produce no-op instead of an unnecessary move, while positions outside their intervals still move inward. This is the intended causal change, not a general reduction in movement strength. I will measure whether it reduces sticky-action failures over paired episodes and check for any loss of brick-clearing progress.

```forward
{"mode":"play","which":"both","episodes":128}
```
