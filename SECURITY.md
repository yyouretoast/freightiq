# Security Policy

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately via **GitHub Security Advisories** ("Report a vulnerability" in the repository's **Security** tab). Include:
- Affected file(s) and line number(s)
- Reproduction steps or proof of concept
- Potential impact

## Scope Notes

- FreightIQ uses a read-only SQLite connection (`?mode=ro`), SQL authorizer, progress-handler timeout, and secret redaction for UI errors.
- API keys (`GROQ_API_KEY`, `OPENAI_API_KEY`, `TAVILY_API_KEY`, `FMCSA_WEB_KEY`) must be supplied via `.env` or runtime session state and never committed.
