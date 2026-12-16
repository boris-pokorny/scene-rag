"""The service chassis: deployment code every composition root of `extraction` shares.

Reading settings out of an environment mapping, connecting to MongoDB, the polling loop with
its backoff, and the concurrency policies a step runs its batches under. None of it decides
what a step writes, so none of it is fingerprinted.

The chassis is a leaf: it imports no step or role, and reads no environment itself; each
step's ``bootstrap`` hands it the variables it binds. Each step keeps owning its interfaces
(its own ``Dispatcher`` Protocol, say), which the classes here satisfy structurally.
"""
