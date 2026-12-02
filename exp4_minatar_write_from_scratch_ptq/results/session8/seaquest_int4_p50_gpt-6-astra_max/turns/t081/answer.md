The last candidate scored 39.83 ± 1.97, providing no clear improvement over the retained repair’s 42.27 ± 1.88, so the saved network remains `best_7`. Its 419 targeted integer changes are now frozen; I will use the remaining passes for validation rather than further tuning. First, I will compare it with the original quantized network on 128 fresh, matched episodes. A large paired gain would support the repair, while a substantial drop would indicate that its earlier result overstated its reliability.

```forward
{"mode":"play","which":"both","episodes":128}
```The last candidate scored 39.83 ± 1.97, providing no clear improvement over the retained repair’s 42.27 ± 1.88, so the saved network remains `best_7`. Its 419 targeted integer changes are now frozen; I will use the remaining passes for validation rather than further tuning. First, I will compare it with the original quantized network on 128 fresh, matched episodes. A large paired gain would support the repair, while a substantial drop would indicate that its earlier result overstated its reliability.

```forward
{"mode":"play","which":"both","episodes":128}
```