This version passes the main safety check: the close-bullet probe now chooses evasive movement about 99.7% of the time, and the two-diver-plus-enemy probe also evades. It preserves empty-row behavior reasonably closely and raises pursuit of a diver two rows above from about 0.1% to 29.9%. The tradeoff is slower movement toward an adjacent diver, so the episode result is still uncertain. I’ll measure whether the improved longer-range pursuit outweighs that cost.
```forward
{"mode":"play","which":"both","episodes":128}
```