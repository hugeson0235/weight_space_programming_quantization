The restored network made both predicted wrong-way decisions: it moved left for the descending-right case and right for the descending-left case. It also moved in two ascending cases where the paddle was already at the intended central target. This confirms that the large comparison weights bypass the direction gates. I will measure this incomplete repair against the original on paired episodes before reducing those eight weights, so we can separate “the paddle moves again” from useful control.

```forward
{"mode":"play","which":"both","episodes":128}
```
