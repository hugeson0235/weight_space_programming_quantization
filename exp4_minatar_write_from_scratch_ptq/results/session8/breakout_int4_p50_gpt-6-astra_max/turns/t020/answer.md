The traces confirm the coverage problem: all four recorded interval-policy episodes ended with no reward in their last 100 steps, repeatedly visiting the same bottom positions while two or three bricks remained. The new variant restores the original preferred catch column during early descent but retains the two-column margin for the final three actions. I will test it on paired episodes now. A useful result would recover brick-clearing rate while retaining substantially more survival than the single-column policy.

```forward
{"mode":"play","which":"both","episodes":128}
```
