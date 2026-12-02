The recorded activations pinpoint the bottleneck: in the four-diver emergency case, the relevant up unit is already at 0.99956, so increasing its input cannot add much. Its up logit is 59.34, below fire’s 65.76. The new relay should add roughly five up-logit units during low oxygen while barely changing ordinary decisions. I’ll check that selectivity, including a dangerous destination row, before measuring play.
```forward
{"mode":"read","which":"both","inputs":[
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"reward":[[6,8]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"reward":[[4,8]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"reward":[[4,8]],"gauge":[[9,0],[9,1],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"reward":[[3,8],[4,8]],"gauge":[[9,0],[9,1],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"reward":[[2,8],[3,8],[4,8],[5,8]],"gauge":[[9,0],[9,1],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"danger":[[3,5]],"reward":[[3,5],[4,8]],"gauge":[[9,0],[9,1],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"reward":[[4,8]],"gauge":[[9,0],[9,1]]}},
{"cells":{"player":[[1,5],[1,6]],"trail":[[1,6]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[2,5],[2,6]],"trail":[[2,6]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,5],[9,6],[9,7],[9,8],[9,9]]}}
]}
```