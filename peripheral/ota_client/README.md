# OTA HTTP(S) client

`ota_client.elf` supports `info`, `check <manifest_url>`, `update <manifest_url>`,
`fetch <package_url>`, `confirm`, `rollback`, and `fs-recover`. Run it without
arguments for the full option list. `check` compares the manifest version with
the installed firmware; `update` downloads and installs its package. `fetch`
installs a package URL without a manifest.

The manifest is a JSON object:

```json
{"version": 12, "url": "https://updates.example.com/device.kota", "sha256": "<64 lowercase hex digits>", "size": 123456}
```

`version` (unsigned 32-bit integer) and `url` are required. `sha256` (whole
package) and `size` (bytes) are optional but should both be set for updates.
Use `--ca-cert <pem>` for HTTPS. `--timeout <seconds>` (default 15) bounds TCP
connection establishment, TLS handshake, and each socket I/O wait; DNS lookup
is performed by the system resolver and may take longer. `--retries <n>`
controls interrupted downloads; `--stream` installs without a staging file.

For production, provision a public key on the device and require a signed
`.kota` with `--require-sig` (or pass `--pubkey <algo> <file>`). A plain HTTP
`fetch` has no manifest digest or size pinning; without signature enforcement,
neither the download nor the package is authenticated. Do not use `--insecure`
outside development.
