The escape input fixed the mirrored emergency tests: it chose the immediately safe direction with probability essentially 1 in both cases. It also preserved blocked-pursuit behavior, but firing at a shootable left enemy fell to 51%, an important cost. I’ll measure the net effect rather than assume the emergency improvement outweighs that cost. If it does not improve play, the next test will narrow the danger threshold so weak peripheral signals do not trigger escape.
```forward
{"mode":"play","which":"both","episodes":128}
```
