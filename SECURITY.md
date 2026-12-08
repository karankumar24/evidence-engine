# Security

## What evidence-engine does on your machine

evidence-engine runs locally as a web app on `127.0.0.1:8000` with a Postgres database from `docker-compose.yml`. It has no login. Anyone who can reach the port can upload papers and read results, so keep it on your own machine or behind something that adds auth.

It reads the papers you upload (PDF and DOCX) and writes:

- the uploaded files, under `UPLOAD_DIR`
- BM25 search indexes, under `INDEX_DIR`
- claims, verdicts and the passages it found, in the Postgres database
- downloaded model files, in the Hugging Face cache

The verdict models run locally. The only call that leaves your machine is the optional Explain button: if you set `LLM_API_KEY`, the claim and the passage it is explaining are sent to the LLM endpoint you configured (Gemini by default). With no key, nothing is sent.

## Limits

- There is no rate limit on the Explain endpoint. If you expose the app to people you don't trust, they can spend tokens on your key. [docs/DEPLOY.md](docs/DEPLOY.md) says more.
- Uploads are limited by `MAX_FILE_SIZE_MB` and checked by file type, but the PDF and DOCX parsers (PyMuPDF, python-docx) handle whatever you give them. Don't upload files you wouldn't open yourself.
- Never commit `.env`. [.env.example](.env.example) lists the settings with no secrets in it.

## Reporting a vulnerability

If you find a way to read or write files outside `UPLOAD_DIR` and `INDEX_DIR`, run code through an upload, or get at an API key or uploaded papers, report it privately. Open this repository's **Security** tab and choose **Report a vulnerability**. If that option isn't shown, open an issue that says only that you have a security report, with no details, and a private channel will be arranged. Please don't put details in a public issue.

This is a single-maintainer project with no bug bounty. You'll get an honest answer about whether and when it will be fixed.
