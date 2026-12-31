# Changelog

Notable changes to this repository appear in this file.

## [1.0.0] - 2026-12-30

### Added

- Search, social-preview, and crawler metadata (`og-card.png`, `robots.txt`, `sitemap.xml`, `llms.txt`, canonical link, Open Graph, Twitter Card, JSON-LD `Dataset` markup, and `#root` fallback heading) injected by `scripts/publish_site.py`.
- Repository metadata and release configuration (`README.md`, `CHANGELOG.md`, `SECURITY.md`, `.editorconfig`, `cog.toml`, `.github/ttech-public-actions`).
- Unit tests covering idempotent HTML metadata injection and site asset copying.
