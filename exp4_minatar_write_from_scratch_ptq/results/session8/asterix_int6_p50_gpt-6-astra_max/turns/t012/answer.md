The stronger variant lowers the ordinary no-op logit by another 2.58 units relative to the current checkpoint. It should pursue treasure more decisively, but it will also act more often on the column-dependent decoder mistakes already observed. I’ll measure the net effect with the same paired evaluation protocol rather than assuming that more movement is always better.

```forward
{"mode":"play","which":"both","episodes":128}
```