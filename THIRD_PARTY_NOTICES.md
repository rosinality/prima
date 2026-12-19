# Third-party notices

prima is MIT-licensed (see LICENSE). It includes material from:

## Freehand (MIT)

`crates/prima-core/src/prompt.md`, the prompt the model sees, is adapted from Freehand's
(https://github.com/microsoft/FreeHand). Freehand is Copyright (c) Microsoft Corporation and licensed under the MIT
License; its full text is in `licenses/Freehand-MIT.txt`.

## Agent Client Protocol schema (Apache-2.0)

`crates/prima/tests/acp-v2-schema.json` and `crates/prima/tests/acp-v2-unstable-schema.json` are copies of
`schema/v2/schema.json` (commit 4ae1273) and `schema/v2/schema.unstable.json` (commit 32be409) from
https://github.com/agentclientprotocol/agent-client-protocol, unmodified, used by the tests to check prima's
messages. They are licensed under the Apache License, Version 2.0; its text is in `licenses/Apache-2.0.txt`.
