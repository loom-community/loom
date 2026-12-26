# R6 Evaluation Integrity Protocol

## Purpose

R6 treats sealed evaluation data as an integrity boundary. Proposer-visible
context may contain task-independent scores and error categories, but it must
not contain sealed inputs, hidden answers, evaluation keys, or raw verifier
material.

The sealed task set is registered before a run. The registration records a
sorted path and SHA-256 manifest plus a commitment over that manifest. File
paths are resolved beneath the declared root. A path that escapes the root is
rejected. The evaluator verifies the commitment before using the set and
returns failure when a registered file changes.

Each run records a journal digest before the integrity marker is appended.
Verification uses `Archive.verify_journals` when that archive implementation is
available. The compatibility path uses the journal's own digest API. A changed
event, reordered event, or changed value makes verification fail.

## Contamination model

Training contamination occurs when sealed tasks or answer-bearing material
enter model training, prompt examples, retrieval data, fixtures, or proposer
context before evaluation. This protocol can detect configured markers and
sensitive field names in proposer-visible context. It cannot prove that a model
has never seen equivalent information outside the inspected context.

Runtime tampering occurs after registration. It includes changing sealed files,
altering journal events, replacing the expected commitment, or bypassing the
evaluator. Manifest and journal verification cover file and event changes.
They do not establish trust in the host, filesystem, interpreter, cryptographic
key storage, or a compromised evaluator process.

## Output rules

Diagnostics expose only fixed categories such as `sealed_marker` and
`sensitive_field`. They do not include raw context, sealed input, hidden answer,
evaluation key, or file contents. Sanitized evaluation failures should expose
input digests and bounded error categories only.

## Limitations

The protocol provides tamper evidence and a contamination tripwire. It does not
provide a trusted execution environment, prevent pre-registration training
contamination, identify semantically equivalent leaked answers, or guarantee
that an external archive implementation is correctly deployed. Operators must
retain the pre-registration record and compare it with the run evidence.
