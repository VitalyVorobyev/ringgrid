# C4: Can weak codes place a board together?

**Parked.** Small views add nothing to a calibration that has full views ([e07](../experiments/e07-coverage/README.md)). Reopen for cameras that never see the whole board.

**Answer so far.** Unknown. ringgrid turns each marker into one exact ID or nothing, and only then votes. In blurred crops most rings are
found and few are read. With the true codes supplied, 24 instead of 11 of 36 crops are placed, nearly all of the gain in two
conditions with only six independent scenes each. [e02](../experiments/e02-stage-substitution/README.md)

That is a hint that the information is lost at this step, not that an algorithm can recover it: after enough blur some words look
the same.

## Next experiment

Offline, from the sector intensities the decoder already reports: score every placement of the labelled lattice by the likelihood of all
sector profiles together, against the hypothesis "not this board". First measure how often the truth is among the best few.

## What would prove it wrong

The truth is rarely among the best placements, or wrong placements occur more often than the stated rate on foreign boards,
permuted IDs and texture. Showing a rate below 1e-4 with no error takes 29,956 independent views.

Reading a position code from many uncertain bits together is known: PuzzleBoard votes over positions, and the calib-targets library adds soft
evidence. What may be new is a stated rate of wrong placements with the option to refuse: see [literature](../literature.md).
