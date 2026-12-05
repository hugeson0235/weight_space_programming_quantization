The doubled-penalty candidate changes 26 integers: 13 look-ahead connections and 13 matching row-gating weights. The calculated safe-state offset error is under 0.0015, so this should isolate the effect of a threat two rows away. I’ll probe the recorded fatal configuration and nearby controls before measuring episode scores.
```forward
{"mode":"read","which":"both","inputs":[
{"cells":{"player":[[3,5],[3,6]],"trail":[[3,6]],"gauge":[[9,2],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"gauge":[[9,2],[9,8]]}},
{"cells":{"player":[[6,5],[6,6]],"trail":[[6,6]],"gauge":[[9,2],[9,8]]}},
{"cells":{"player":[[6,5],[6,6]],"trail":[[6,6]],"gauge":[[9,2],[9,8]],"danger":[[7,0],[8,5]],"reward":[[7,0],[8,5],[8,2]]}},
{"cells":{"player":[[6,5],[6,6]],"trail":[[6,6]],"gauge":[[9,2],[9,8]],"danger":[[7,0],[8,4]],"reward":[[7,0],[8,4],[8,2]]}},
{"cells":{"player":[[6,5],[6,6]],"trail":[[6,6]],"gauge":[[9,2],[9,8]],"danger":[[7,0],[8,6]],"reward":[[7,0],[8,6],[8,2]]}},
{"cells":{"player":[[6,5],[6,6]],"trail":[[6,6]],"gauge":[[9,2],[9,8]],"danger":[[7,0],[8,7]],"reward":[[7,0],[8,7],[8,2]]}},
{"cells":{"player":[[6,5],[6,6]],"trail":[[6,6]],"gauge":[[9,2],[9,8]],"danger":[[6,5],[8,5]],"reward":[[6,5],[8,5]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"gauge":[[9,2],[9,8]],"danger":[[3,0],[2,5]],"reward":[[3,0],[2,5],[2,2]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"gauge":[[9,0],[9,1],[9,8]],"danger":[[2,5]],"reward":[[2,5]]}},
{"cells":{"player":[[0,5],[0,6]],"trail":[[0,6]],"gauge":[[9,2],[9,8]],"danger":[[2,5]],"reward":[[2,5]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"gauge":[[9,2],[9,8]],"reward":[[3,2]]}}
]}
```
