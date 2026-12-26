# Security Policy

## Reporting a Vulnerability

Please open a private GitHub Security Advisory on `krishna-bairagi/rankjam`.

## Security & Safety Invariants

- **Offline static/symbolic protocol analysis:** `rankjam verify` validates JSON Protocol IR strictly (`extra="forbid"`, finite numbers) without executing user code.
- **No input clobbering:** CLI commands check `os.path.samefile` and case-insensitive path aliases before writing, and use atomic sibling replacement.
- **Zero-CDN HTML & strict escaping:** HTML reports escape all dynamic strings via `html.escape` and make zero external network requests.
