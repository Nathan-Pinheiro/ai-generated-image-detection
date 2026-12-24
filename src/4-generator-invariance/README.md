# Strategy 4 - Generator-invariant representation

Status: **placeholder**.

Motivation: the one-class and supervised anomaly experiments show that the
learned signal is largely a generator statistic. This experiment will train a
representation that is explicitly discouraged from encoding generator identity,
using a gradient-reversal generator head (domain-adversarial training) or an
IRM-style penalty across generators.

Evaluation will follow the common protocol: cross-validation over 1, 3 and 5
training generators, seen vs unseen generator, and original vs resized image.
A generator probe on the learned features will be reported alongside AUC to
check that generator information actually decreases.
