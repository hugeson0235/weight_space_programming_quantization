The previous read confirms that all original hidden activations stayed exactly unchanged; the relay alone added 4.95 up-logit units in emergencies and about 0.09 in the normal controls. I’ve increased its output weight from 4 to 8, targeting the measured 6.42-logit deficit in the hardest emergency probe. This should be enough to overcome that deficit without globally suppressing firing. I’ll compare it with the original on another 128 paired episodes.
```forward
{"mode":"play","which":"both","episodes":128}
```