Only four output weights are changed; all hidden computations are back to the original network. For the commonly occupied middle rows, the selected boundary-row units are inactive, so their edits should lower fire and down together by about 2.58 logits while leaving up unchanged. That should modestly improve ascent without producing the large increase in downward movement seen in the rejected bias edit. I’ll check the action probabilities in empty, emergency, and danger states before playing.
```forward
{"mode":"read","which":"both","inputs":[
{"cells":{"player":[[3,5],[3,6]],"trail":[[3,6]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[5,5],[5,6]],"trail":[[5,6]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[6,5],[6,6]],"trail":[[6,6]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[7,5],[7,6]],"trail":[[7,6]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[8,5],[8,6]],"trail":[[8,6]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"reward":[[4,8]],"gauge":[[9,0],[9,1],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"reward":[[3,8],[4,8]],"gauge":[[9,0],[9,1],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"danger":[[4,6]],"reward":[[4,6]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"danger":[[3,5]],"reward":[[3,5]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[2,5],[2,6]],"trail":[[2,6]],"gauge":[[9,0],[9,1],[9,8]]}},
{"cells":{"player":[[1,5],[1,6]],"trail":[[1,6]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}}
]}
```