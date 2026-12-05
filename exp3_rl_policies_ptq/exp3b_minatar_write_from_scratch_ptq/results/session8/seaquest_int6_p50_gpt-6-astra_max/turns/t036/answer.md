Halving the cancellation fixes the one-diver bullet case and the previously lethal column-6 two-diver case: both now evade almost certainly. It still waits too often when the two-diver bullet is one cell farther away, but it preserves firing at the distant left-side enemy in the control. The main cost is that an enemy at column 3 now triggers evasion instead of firing. I’ll measure the survival-versus-shooting tradeoff on paired episodes.
```forward
{"mode":"play","which":"both","episodes":128}
```