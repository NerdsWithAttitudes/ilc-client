# Executable-Encryption Security Model

## Evaluator adversary

The target adversary controls the evaluator device and receives:

- the encrypted executable artifact and encrypted inputs;
- the evaluator runtime, provider parameters, and local execution transcript;
- execution-profile identifier, augmented row count/order, public opcodes and
  operand types, public stages, tensor shapes, and external port positions.
  The current API's input/output identifiers are also public and should not
  contain confidential semantics.

The evaluator does not receive an encryption or decryption secret, a decrypt
oracle, plaintext graph edges, plaintext input/output incidence, or labels
identifying real versus nonce rows. Setup, encryption, and decryption belong to
the owner/service role. Runtime execution uses an evaluator-only provider view:
the CKKS view has no secret key, and the ILC view has no server object, decrypt
context, or server bearer token.

The benchmark orchestrator necessarily retains the owner provider so it can
measure encryption and validate decrypted outputs after evaluation. Process
co-location in the benchmark is not the adversarial deployment: a physical
evaluator deployment must provision only the evaluator view (or its serialized
public state) on the evaluator device.

The canonical machine-readable contract is `ACTIVE_EVALUATOR_MODEL` in
`src/ilc/executable/adversary.py`. It grants artifact inspection, local
evaluation, supported homomorphic operations, ciphertext copy/replacement/
reordering, and public-opcode modification. Its transcript validator rejects
server requests, decryptions, validity signals, plaintext outputs, and owner
responses. An incidence challenge whose model permits any such feedback is
inadmissible rather than silently receiving the confidentiality claim.

## Fixed public profiles

An `ExecutableProfile` fixes input-shape quotas and typed operation quotas by
public execution stage. Its identifier is the full SHA-256 digest of a
canonical JSON serialization of those quotas, the profile version, and its
scope. Compiled and encrypted artifacts carry the immutable profile, not a
free-form label. Both encryption and evaluation recompute the commitment and
verify that the public row metadata exactly exhausts the committed quotas.

The compiler embeds real rows into those slots and fills every unused slot with
a nonce row. Programs compiled under the same profile therefore expose the same
opcode/type/stage distribution even when their semantic operations differ.
Compilation without an explicit profile fails closed.

A `program-derived` profile is an explicit convenience and benchmark mode. It
does not hide that program's operation histogram and is recorded as such in the
benchmark receipt. The incidence-privacy claim requires a `fixed-family`
profile selected independently of the challenge bit, such as one derived from
at least two declared family members or a deployment capacity policy.

## Incidence-privacy game

1. The adversary may obtain encryptions of admissible chosen tensors.
2. It chooses two valid programs `P0` and `P1` admitted by the same fixed public
   profile and frozen external-interface contract. Their realized transcript
   leakage must be identically distributed under that profile, but need not be
   pointwise equal under shared compiler coins. The programs may differ in
   semantic rows, adjacency, or input/output incidence and use common challenge
   inputs.
3. The challenger samples `b`, encrypts the incidence and inputs of `Pb`, and
   gives the artifact to the adversary.
4. The adversary controls evaluation. It may copy, replace, reorder, or apply
   any supported public operation to ciphertexts and may alter public opcodes.
   It observes the resulting ciphertexts and local transcripts, but receives no
   decryption, validity decision, owner response, or plaintext-result feedback.
5. The adversary retains encryption-oracle access and outputs a guess for `b`.

The target is

```text
Adv_incidence(A) = |Pr[A(view(P_b)) = b] - 1/2|
```

bounded by the selected provider's ciphertext-indistinguishability advantage,
plus any explicitly analyzed leakage or composition term. This is a conditional
cryptographic claim, not something a finite unit test can prove.

This is active-evaluator confidentiality, not execution integrity. Efficient
tampering is additional adversarial post-processing of the challenge view; it
must not increase distinguishing advantage beyond the bound above. Tampering
may still corrupt the result or prevent completion.

## Encrypted logical branches

`SELECT` is a public runtime opcode with two candidate dependencies. Its branch
choice is encoded directly in the encrypted adjacency row: exactly one edge is
active across the row's left and right candidate halves. Real `SELECT` rows
activate the owner-selected dependency; nonce `SELECT` rows activate a random
dependency during compilation. Both candidate subgraphs are still evaluated on
the fixed public schedule, after which encrypted incidence selects one value:

```text
left_i  = Sum_j A^L_i[j] * value_j
right_i = Sum_j A^R_i[j] * value_j
value_i = left_i + right_i
Sum_j A^L_i[j] + Sum_j A^R_i[j] = 1.
```

Thus the logical branch is hidden while the physical instruction trace remains
profile-determined. This avoids revealing a branch through timing or control
transfer. It is encrypted static program control flow; arbitrary predicates
computed from runtime data are a separate extension and are not claimed here.

The branch-incidence challenge fixes one public family profile and chooses two
programs that differ only in encrypted branch choices or encrypted branch-arm
incidence. The adversary receives one encrypted artifact, controls its
evaluation and tampering, observes the same public opcode/type/stage trace, and
must guess which branch program was supplied without decryption or owner
feedback. Its advantage is included directly in `Adv_incidence` because branch
choice is part of the encrypted adjacency ciphertext replaced by the hybrid.

### Conditional reduction

Let `N` be the number of independently randomized provider ciphertext
components in the challenge view, including packed or auxiliary
representations, not merely the number of logical tensors. If the provider is multi-message IND-CPA
secure in the presence of its public evaluation keys, its evaluator transcript
depends only on the declared profile, and no decryption feedback is available,
then a standard ciphertext-by-ciphertext hybrid gives

```text
Adv_incidence(A) <= N * Adv_provider_IND-CPA(B) + Adv_profile + Adv_trace.
```

For a fixed-family profile and data-independent evaluator schedule,
`Adv_profile = Adv_trace = 0`. Public homomorphic evaluation and adversarial
tampering are efficient post-processing, so they cannot increase the hybrid's
distinguishing advantage.

For the CKKS adapter this is conditional on decisional Ring-LWE security for
the exact OpenFHE CKKS-RNS parameter receipt, multi-message composition, and
the usual circular/KDM assumption for published multiplication, summation, and
rotation evaluation keys. Approximate correctness additionally requires the
recorded depth and precision bounds. The receipt must therefore record the
full provider configuration and repetition count; the presence of OpenFHE is
not itself a proof for an unspecified parameter set. The experimental offline
ILC provider still makes no IND-CPA claim.

## Executable gates

The test suite enforces the implementation obligations supporting that game:

- provider artifacts contain no plaintext edge or input/output route copy;
- independently compiled programs admitted by one fixed profile have the same
  frozen challenge contract, including when their semantic operation differs;
- their evaluator primitive-call traces are identical;
- hidden incidence remains semantically binding to the decrypted result;
- opposite encrypted branch choices produce opposite correct outputs while
  exposing identical public profiles and evaluator primitive-call traces;
- a program-derived profile is retained as a negative control and does leak the
  operation histogram;
- profile commitments are canonical, and forged commitments or row schedules
  inconsistent with the committed quotas are rejected before evaluation;
- evaluator views contain no decrypt API or owner secret/credential;
- execution performs no server request.

The challenge freezes the public program identifier, fixed-family profile
identifier and scope, and external input/output identifiers and shapes before
compilation. Realized node schedules remain declared transcript leakage. Their
security requirement is distributional equivalence under the fixed-family
sampler, not pointwise equality under shared random coins. In particular, an
`{ADD, MUL}` program and an `{ADD}` program consume different numbers of filler
draws before schedule shuffling and opaque row-ID generation; the same PRNG
seed can therefore produce different realized public rows even though each
view has the same fixed-family distribution. Shared-seed identity coupling is
not used as a proof.
These are noninterference and correctness tests, not empirical evidence of
ciphertext indistinguishability. They do not replace the provider reduction or
create an IND-CPA claim for experimental offline ILC.

| Statement | Validation status |
| --- | --- |
| Nonce compilation preserves plaintext semantics | Executable correctness tests with independently randomized compilations |
| Branch incidence is hidden state and affects the result | Equal-profile opposite-branch test plus malformed-incidence negative controls |
| Public evaluator traces do not depend on hidden incidence | Primitive-trace equality and one-batch-per-public-stage tests |
| Evaluation is offline and exposes ciphertext outputs only | Route instrumentation plus the typed transcript boundary |
| Tampering can corrupt semantics without granting feedback | Active-incidence manipulation test and forbidden-feedback negative controls |
| Hidden incidence is computationally indistinguishable | Conditional reduction to the selected provider; not established by unit tests |
| Experimental offline ILC is IND-CPA secure | Not claimed |

## Credential and process boundary

The local TinyChain kernel, using the configured Falcon-512 public key, verifies
the evaluator token and its route claims on local WASM invocation. This package
does not decode a token and trust unsigned claim text. The evaluator token must
authorize only the installed local evaluation library; it must not authorize
the hosted encryption/decryption library. Live integration must demonstrate
that local evaluation succeeds while hosted decrypt and encrypt routes reject
that credential.

The in-process `evaluator_view` is an API custody check: it removes the CKKS
secret key and ILC server/decrypt capabilities from the evaluator object graph.
It is not an operating-system isolation proof. A physical adversarial deployment
must serialize or otherwise provision only public context, evaluation keys,
encrypted state, and the evaluator credential into a separate process/device.
Until provider-public-state serialization is validated, claims are limited to
that deployment contract rather than claiming the benchmark process itself is
compartmentalized.

## Exclusions and feedback boundary

The current interpreter has a public, profile-determined operation schedule,
but the implementation and tests do not claim cache, timing, power, or fault
side-channel resistance. This model does not provide execution integrity, availability, side-channel
resistance, or protection when a decryption key/token is present on the
attacker-controlled evaluator. It also does not cover a deployment that reports
decryption success, plaintext outputs, or owner reactions to the evaluator.
Those signals can create chosen-ciphertext or selective-failure channels and
must be eliminated or analyzed separately.
