"""The service chassis: deployment code every composition root of `retrieval` shares.

Reading settings out of an environment mapping, connecting to MongoDB, the polling loop with
its backoff, the concurrency policies a step runs its batches under, the HTTP layer under
every client, and pulling a model into Ollama. None of it decides what a step writes or the
role answers, so none of it is fingerprinted.

The chassis is a leaf: it imports no step or role, and reads no environment itself; each
``bootstrap`` hands it the variables it binds. Each step and role keeps owning its interfaces
(its own ``Dispatcher`` Protocol, its own backend errors), which the classes here satisfy
structurally or which its clients translate into.
"""
