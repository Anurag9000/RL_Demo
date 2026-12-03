#!/usr/bin/env bash
set -euo pipefail

destination=${1:?usage: install_podman_remote_client.sh DESTINATION}
version=v4.9.3
archive=podman-remote-static-linux_amd64.tar.gz
expected_sha256=b21cad103bda0c71648e424b40730bb59e668fc5bb98ed17209c9b1c93880991
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl -fL --retry 2 \
  "https://github.com/containers/podman/releases/download/${version}/${archive}" \
  -o "$tmp/$archive"
printf '%s  %s\n' "$expected_sha256" "$tmp/$archive" | sha256sum -c -
tar -xzf "$tmp/$archive" -C "$tmp"
install -D -m 0755 "$tmp/bin/podman-remote-static-linux_amd64" "$destination"
sha256sum "$destination"
