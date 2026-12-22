#!/usr/bin/env bash
# Sends a folder that must not be published (e.g. CheXTemporal panels showing CheXpert X-rays) to Sahar's PC through
# this repository: tar.gz, encrypted to the public key training/transfer_key.asc (its private key exists only on that
# PC), committed alone on the branch `transfer` (no checkout, main untouched) and pushed. Refuses while the repository
# is public unless ALLOW_PUBLIC=1 (then only the ciphertext is public). The receiver deletes the branch after decrypting.
# Usage: bash training/send_encrypted.sh <folder> [branch]      PUSH=0: encrypt and commit locally, do not push
set -euo pipefail
folder="${1:?folder to send}"
branch="${2:-transfer}"
[[ -d "$folder" ]] || { echo "No folder $folder"; exit 1; }
command -v gpg >/dev/null || { echo "gpg not found"; exit 1; }
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
key="$here/transfer_key.asc"
if [[ "${PUSH:-1}" == 1 && "${ALLOW_PUBLIC:-0}" != 1 ]]; then
  url="$(git -C "$here" remote get-url origin)"
  [[ "$url" == *github.com* ]] || { echo "Cannot check the visibility of $url: not sending (ALLOW_PUBLIC=1 sends)"; exit 1; }
  slug="$(echo "$url" | sed -E 's#^(https://github.com/|git@github.com:)##; s#\.git$##')"
  status="$(curl -s -o /dev/null -w '%{http_code}' "https://api.github.com/repos/$slug")"
  # Without credentials the API answers 404 for a private repository and 200 for a public one.
  [[ "$status" == 404 ]] || { echo "github.com/$slug is public or unreachable (HTTP $status): not sending" \
                                    "(ALLOW_PUBLIC=1 sends the encrypted file anyway)"; exit 1; }
fi
work="$(mktemp -d)"
export GNUPGHOME="$work/gnupg"
mkdir "$GNUPGHOME"
chmod 700 "$GNUPGHOME" 2>/dev/null || true  # not possible on Git Bash (Windows); gpg only warns
cleanup() { gpgconf --kill gpg-agent >/dev/null 2>&1 || true; rm -rf "$work"; }
trap cleanup EXIT
gpg --batch --quiet --import "$key"
recipient="$(gpg --batch --with-colons --list-keys | awk -F: '/^fpr/ {print $10; exit}')"
payload="$work/payload.tar.gz.gpg"
tar -C "$(dirname "$folder")" -czf - "$(basename "$folder")" \
  | gpg --batch --yes --trust-model always --encrypt --recipient "$recipient" --output "$payload"
blob="$(git -C "$here" hash-object -w "$payload")"
tree="$(printf '100644 blob %s\tpayload.tar.gz.gpg\n' "$blob" | git -C "$here" mktree)"
commit="$(git -C "$here" commit-tree "$tree" -m "Encrypted transfer: $(basename "$folder") (key $recipient)")"
echo "[transfer] $(basename "$folder"): $(du -h "$payload" | cut -f1) encrypted to $recipient, commit $commit"
if [[ "${PUSH:-1}" == 1 ]]; then
  git -C "$here" push -f origin "$commit:refs/heads/$branch"
  echo "[transfer] pushed to branch $branch"
fi
