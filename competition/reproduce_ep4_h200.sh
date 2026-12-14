#!/usr/bin/env bash
set -euo pipefail

# Reproduce the custom 4x H200 / EP4 / LoRA A/B sweep from a clean checkout.
# Requires Hugging Face CLI auth and permission to launch h200x4 HF Jobs.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
INPUT_DIR="${INPUT_DIR:-$HOME/halo-h200-probe/ep4-input}"
OUTPUT_DIR="${OUTPUT_DIR:-$HOME/halo-h200-probe/ep4-output}"
BASE_COMMIT="f46dfdbb0bd1217101ed308fd449485d0602d01e"
CANDIDATE_COMMIT="a895a27eb198cc912acd731ee2fa70556aaa923d"
BRANCH="opt-nemotron"

command -v git >/dev/null 2>&1 || { echo "git is required" >&2; exit 1; }
command -v hf >/dev/null 2>&1 || { echo "Install huggingface_hub CLI first" >&2; exit 1; }
mkdir -p "$INPUT_DIR" "$OUTPUT_DIR"

HEAD="$(git -C "$REPO" rev-parse "$CANDIDATE_COMMIT^{commit}")"
[[ "$HEAD" == "$CANDIDATE_COMMIT" ]] || { echo "Candidate commit mismatch" >&2; exit 2; }
git -C "$REPO" cat-file -e "$BASE_COMMIT^{commit}"
git -C "$REPO" merge-base --is-ancestor "$BASE_COMMIT" "$CANDIDATE_COMMIT" || {
  echo "Pinned base is not an ancestor of candidate" >&2; exit 2;
}

# Source-only archives from exact immutable commits. These do not include the
# submission docs commit and therefore always benchmark the intended code SHA.
git -C "$REPO" archive --format=tar --prefix=halo/ "$BASE_COMMIT" > "$INPUT_DIR/base.tar"
git -C "$REPO" archive --format=tar --prefix=halo-head/ "$CANDIDATE_COMMIT" > "$INPUT_DIR/candidate.tar"
printf '{"base_commit":"%s","candidate_commit":"%s"}\n' \
  "$BASE_COMMIT" "$CANDIDATE_COMMIT" > "$INPUT_DIR/commits.json"
cp "$SCRIPT_DIR/ep4_h200_sweep.py" "$INPUT_DIR/ep4_h200_sweep.py"
cp "$SCRIPT_DIR/ep4_h200_entrypoint.sh" "$INPUT_DIR/entrypoint.sh"
chmod +x "$INPUT_DIR/entrypoint.sh"

if [[ -z "${HF_TOKEN:-}" ]]; then
  HF_TOKEN="$(hf auth token 2>/dev/null || true)"
  export HF_TOKEN
fi
[[ -n "${HF_TOKEN:-}" ]] || { echo "Run hf auth login first" >&2; exit 3; }
hf auth whoami

hf jobs run \
  --name nemotron-ep4-h200-reproduction \
  --flavor h200x4 \
  --timeout 8h \
  --scheduling-timeout 2h \
  --secrets HF_TOKEN \
  -v "$INPUT_DIR:/input:ro" \
  -v "$OUTPUT_DIR:/output:rw" \
  public.ecr.aws/whitecircle/halo:hopper-1.3.1 \
  bash /input/entrypoint.sh

printf '\nResult archive is expected at: %s/ep4_h200_sweep_results.tar.gz\n' "$OUTPUT_DIR"
