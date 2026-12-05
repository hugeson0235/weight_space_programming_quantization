I’ll first check which decisions fail in play, then use controlled inputs to trace those failures to particular units. The weights suggest a row-based controller: it identifies the submarine’s row, scores nearby rows for divers and danger, and chooses among firing, moving up, and moving down. Coarse rounding could disturb both the row scores and the large cancellations at the output layer. I’ll inspect baseline traces before choosing an edit, and reserve paired episode tests for measuring repairs.
```forward
{"mode":"play","which":"original","episodes":128}
```