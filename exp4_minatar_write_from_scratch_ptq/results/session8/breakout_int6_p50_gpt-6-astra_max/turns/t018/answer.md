All twelve checks passed: the formerly weak upward cases now move correctly, aligned rising cases remain no-op, and descending direction selection is unchanged. That supports the targeted gain adjustment rather than a broader rewrite of the direction detector. I’ll measure this candidate on another 128 paired episodes. A substantial gain beyond the earlier 3.55 mean would show that the weak activation was an important practical failure, not just a synthetic edge case.
```forward
{"mode":"play","which":"both","episodes":128}
```
