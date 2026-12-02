# Experimental local centralized TITO

Your runner owns the TITO sessions and their training evidence.
Pi runs in local Docker and calls a loopback forwarder over a read-only Unix
socket mount. The agent container has Docker networking disabled throughout
the trial. The runner holds the inference credential. Each task gets its own
short-lived trajectory bearer.

Run from a Cookbook source checkout. Use Harbor 0.21.0, local Docker Compose,
a prepared single-step Pi image with Python 3.11 or later, and the SDK build
with TITO Unix listener support. Prepare dependencies in the image so setup, agent,
and verification in the same task container can run offline. The image uses
the default root user and leaves Pi's loopback port 18765 free.

Call the example from a Python program with a `RolloutSetup` that uses a fixed
deployment sampler and the tokenizer revision certified for the TITO renderer.

```python
from pathlib import Path

from training.examples.tito_centralized_local.run import run_local_trials

outcomes = await run_local_trials(
    setup,
    [Path("prepared-task")],
    renderer_name="deepseek_v41_flash",
    trials_dir=Path("local-tito-trials"),
)
```

Each outcome includes the Harbor verifier reward and the SDK trajectory sealed
at the end of agent execution. Use `outcome.rollout` for training samples that
passed the shared Cookbook materializer. An infrastructure exception can
abort the example batch. The caller owns the sampler supplied in `setup`.

## Adapting the example to a remote sandbox

The remote sandbox needs a reachable, authenticated HTTPS model endpoint on
infrastructure you operate. Scope each credential to one active trajectory and revoke it at seal.
Keep the upstream credential, session administration, and training evidence on
the trusted runner. Restrict sandbox egress to the intended model endpoint
and limit that endpoint to the model functions needed by the harness. Plan
for full-history request bytes on the remote link. If the owner exits before
sealing a trajectory, treat the unsealed result as failed.

This example exercises local Docker only.
