The weight sums support an output-offset problem: the fire row weights leave a +6.58 logit residual when their gates are off, while the analogous up residual is approximately zero. This is not proof of the lost full-precision values, but it explains why small movement signals can be hidden. I’ve changed only `b3[fire]` from 31 to 30. The next matched read should show exactly the predicted fire-logit reduction, improved emergency ascent, and no change to hidden activations.
```forward
{"mode":"read","which":"both","inputs":[
{"cells":{"player":[[3,5],[3,6]],"trail":[[3,6]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"reward":[[2,8]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"reward":[[6,8]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"reward":[[4,8]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"reward":[[4,8]],"gauge":[[9,0],[9,1],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"reward":[[3,8],[4,8]],"gauge":[[9,0],[9,1],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"reward":[[2,8],[3,8],[4,8],[5,8]],"gauge":[[9,0],[9,1],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"danger":[[4,6]],"reward":[[4,6]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"danger":[[3,5]],"reward":[[3,5]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[2,5],[2,6]],"trail":[[2,6]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[1,5],[1,6]],"trail":[[1,6]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}}
]}
```