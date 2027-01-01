# C3: Can we detect markers beyond 55° of tilt?

**Answer so far.** Not with ringgrid 0.21: at 65° it places no board in the synthetic test. Giving it the true tilt alone or the true edge
positions alone does not help; both together place all six views, as do exact starting points with an exact shape.
[e02](../experiments/e02-stage-substitution/README.md)

So the start point and the shape have to improve together. radsym can now supply both from the image: an ellipse fitted in closed form
to the gradient directions around a proposal, and votes for tilted circles in dense patterns.

## Next experiment

Offer radsym's ellipse to the outer-edge estimate (`ring/outer_estimate.rs`) as one more hypothesis, and repeat the 50 to 70° test with at
least 30 independent poses per condition.

## What would prove it wrong

No more correct markers, or any additional wrong one. What it is worth: going from 45° to 65° of tilt lowers the
random ray error by a quarter ([e07](../experiments/e07-coverage/README.md)). Useful for ringgrid, not needed for the paper.
