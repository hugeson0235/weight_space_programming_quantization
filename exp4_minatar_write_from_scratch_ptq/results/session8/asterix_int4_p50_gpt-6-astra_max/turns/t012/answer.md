The treasure probes now behave as intended: treasure above selects up, treasure below selects down, and treasure on the current row selects waiting with at least 99.8% probability. These choices are consistent across the tested approach columns, and passed treasure is ignored. Safety also overrides treasure when the desired route is dangerous. I’ll now measure the combined repair on paired episodes; improved collection as well as survival would confirm that the recoding is useful in play.

```forward
{"mode":"play","which":"both","episodes":128}
```