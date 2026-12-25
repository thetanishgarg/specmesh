# Security policy

Please report vulnerabilities privately through GitHub's "Report a vulnerability" (Security
tab) rather than in public issues. Include a reproduction if you can. We aim to acknowledge
reports within 72 hours.

In scope: anything that lets a client change another client's output, read another
session's data, crash or exhaust a server or gateway, bypass API-key checks, or make the
verifier accept output the target model would not produce.

Note on the trust model: drafting clients are untrusted by design. A client sending bad
drafts only slows down its own requests; that alone is not a vulnerability. Neither is a
client that misreports its draft distribution to skew its own *sampled* output: the default
sampled verifier has to take that distribution on trust. Run the server with
`--strict-sampling` where it matters (evaluations, watermarks, resold output).
