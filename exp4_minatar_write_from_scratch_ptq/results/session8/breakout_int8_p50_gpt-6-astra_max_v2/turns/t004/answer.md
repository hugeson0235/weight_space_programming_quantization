The saved logits are identical across all probes: left and right are both about −30.24, versus 0 for no-op. That explains why the network cannot respond to either side of the board. I’ll now measure its episode-level behavior and obtain a baseline trace. A stationary paddle with scores near the stated 0.5 would confirm that this is the dominant practical failure.

```forward
{"mode":"play","which":"original","episodes":32}
```