# Security policy

Please report vulnerabilities privately through GitHub's "Report a vulnerability" (Security
tab) rather than in public issues. Include a reproduction if you can. We aim to acknowledge
reports within 72 hours.

In scope: anything that lets a client change another client's output, read another
session's data, crash or exhaust a server or gateway, bypass API-key checks, or make the
verifier accept output the target model would not produce.

Note on the trust model: drafting clients are untrusted by design. A client sending bad
drafts only slows down its own requests; that alone is not a vulnerability. By default the
server verifies sampled requests by coupled sampling, which does not rely on the draft
distribution a client reports, so a client cannot steer sampled output either. A server
started with `--trust-client-draft-probs` uses the client's distribution for higher
acceptance; there a dishonest client can push its own output towards tokens the model rates
as unlikely (for example past a refusal), so use that flag only with devices you control.
