This temporary edit changes only the detector operating point; it is not ready for a play test. I’ll measure its responses to zero, one, and two divers and to one and two bullets in the same row. A useful result would give a substantial one-diver increment, a smaller bullet decrement, and no huge jump when a second diver appears. Those recorded values will also let me compensate the row-score baselines algebraically rather than guessing them.
```forward
{"mode":"read","which":"both","inputs":[
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"reward":[[4,8]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"reward":[[4,0],[4,9]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"danger":[[4,8]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"danger":[[4,0],[4,9]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"danger":[[4,6]],"reward":[[4,0],[4,6],[4,9]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}},
{"cells":{"player":[[4,5],[4,6]],"trail":[[4,6]],"danger":[[4,7]],"gauge":[[9,0],[9,1],[9,2],[9,3],[9,4],[9,8]]}}
]}
```