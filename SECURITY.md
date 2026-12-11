# Security and privacy

Please report security problems through GitHub's private vulnerability reporting
where enabled. Do not include private images, API tokens or credentials in issues.

## Public studio boundary
- The browser fetches static same-origin HTML, JS, verified catalog/weights and
  WebAssembly runtime. It does not upload photos, frames, computed results or telemetry.
- Camera access is user initiated, video only, and tracks are released on disconnect,
  leaving the studio, page hide and device end. Browser developer tools can independently
  verify the network behavior. The hosting provider still receives normal asset requests.
- Inputs are bounded by compressed byte size and decoded dimensions; animated media is
  rejected in image mode. A single Worker executes one operation at a time. Work can be
  interrupted by terminating the Worker; only one loaded browser model is retained.
- HTTPS and CSP restrict origin use; static Pages cannot independently enforce all
  HTTP security headers (e.g. frame-ancestors). Set those at a production edge.
- Media decoding and ONNX runtime still depend on browser/OS security updates.

## API deployment
- Loopback is the local default. For remote deployments set VF_REQUIRE_API_KEY=true
  and VF_API_KEY to a generated secret; use TLS, gateway rate limiting, request deadlines
  and network isolation. Rotate secrets using the deployment platform. Never embed the key
  in public JavaScript or a URL.
- Bounded request bytes, file count, pixel count, model catalog, NMS candidates,
  concurrent requests and session cache. No arbitrary artifact URLs, model uploads,
  pickle loading, user-supplied filesystem paths, persistent files or request-body logs.
- Model download SHA-256 plus exact byte length checked before atomic installation;
  the serving path refuses missing or mismatched artifacts. Source revision pinned.
- Non-root container, read-only root, bounded temporary storage, resource limits.
- API means server-side media processing; use it only on infrastructure trusted to receive media.
  The public studio is not connected to the API.
- Per-process metrics and auth are not multi-tenant identity or distributed admission control.
  Add a gateway and scoped identities before external production use.
- The GitHub Actions pipeline pins actions by commit, limits write permissions to
  the Pages deployment job and runs real-model, API, browser and security-boundary tests.

This demo is not validated for medical diagnosis, safety-critical inspection,
biometric identification, surveillance, military targeting or high-impact decisions.
