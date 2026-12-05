# `moqui-math-worker` Architecture & IPC

> Skeleton created in M0; populated in M6.

## Isolation Boundary

All C/C++ backed engines (`tch`, `highs`, `russcip`, `ort`, `opencv`, OpenFOAM) execute in a separate `moqui-math-worker` binary outside `moqui` server memory. Communication uses framed length-prefixed JSON over stdin/stdout with explicit timeouts and crash recovery.
