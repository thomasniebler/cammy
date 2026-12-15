# Face Process CODEMAP

## Overview

Runs the face pipeline (`face_pipeline.py`) in a **child process** at low priority, so the
200-300 ms face embedding does not compete with hand tracking for the CPU. `FaceProcess` is
the parent-side proxy and a drop-in for `FacePipeline` where the app uses it
(`performance.face_process`, default on; `false` keeps the in-thread pipeline).

## Directory

```
src/cammy/face_process.py        FaceProcess (proxy) and _child_main (child loop)
src/cammy/common/identity_store.py   IdentityStore, shared with face_pipeline
tests/test_face_process.py, tests/face_stub.py   (stub pipeline run in the child)
```

## Structure

```
parent (main.py, server.py)                       child (spawned, name "CammyFaces")
  FaceProcess.process(frame) ───────pipe───────▶  _child_main(): FacePipeline.process()
  .enroll_identity(...)      request/answer        os.nice(face_nice), TF threads = face_threads
  .remove_identity(name)     one at a time         answers ("ok", value) / ("error", text)
  .identity_store ──▶ _ReloadingIdentityStore       writes identity JSON files
        (reload() re-reads the files: the child writes them, deletions included)
```

## Lifecycle

- `spawn` start method: a fresh interpreter, no shared TensorFlow/GIL state.
- Ready handshake after the models load and are warmed up with a dummy embedding (`pipeline.warm_up()`,
  under `startup_timeout_s`, so the first real request does not pay for model loading); a child that does not
  become ready is killed and replaced (restarts are rate limited to one per 5 s).
- A request that is not answered within `request_timeout_s` kills and replaces the child.
- A dead child is restarted on the next request; failures return "no faces" / `False`.
- `close()` asks the child to exit, then kills it; no process is left behind. It waits at most 0.5 s for
  a request in flight and otherwise kills the child, which also releases the blocked request.
- Blocking calls belong on their own thread (face loop, `run_in_executor` in the REST handlers).

## Child environment

- The identity directory of the proxy's store is passed to the child (`identity_dir` in the factory
  kwargs, turned into an `IdentityStore` there): both sides always use the same files.
- `face_threads` becomes `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS` and `TF_NUM_*` in the environment the
  child is *spawned* with (restored in the parent right after), because the spawned interpreter imports
  NumPy before `_child_main` runs; `nice` is applied in the child.

## Configuration

`performance.face_process` (bool), `performance.face_nice` (15), `performance.face_threads` (2),
`performance.face_fps` (how often the face loop calls `process`).
