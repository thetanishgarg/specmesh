# Security policy

Please report vulnerabilities privately through GitHub's "Report a vulnerability" (Security
tab) rather than in public issues. Include a reproduction if you can. We aim to acknowledge
reports within 72 hours.

In scope: anything that lets a client change another client's output, read another
session's data, crash or exhaust a server or gateway, bypass API-key checks, or make the
verifier accept output the target model would not produce.

Note on the trust model: drafting clients are untrusted by design. A client sending bad
drafts only slows down its own requests; that alone is not a vulnerability. This assumes the
server's default for sampled mode, which ignores client-sent draft distributions;
`--trust-client-draft-probs` is for deployments where every client is trusted.
