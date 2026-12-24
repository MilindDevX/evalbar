#!/usr/bin/env bash
# Run by action.yml. Diffs two run files, writes the table to the job summary and to one pull
# request comment that later pushes update, then exits with the gate's result.
set -euo pipefail

args=("$BASE" "$HEAD" --format markdown)
if [[ -n "$FAIL_ON_DROP" ]]; then args+=(--fail-on-drop "$FAIL_ON_DROP"); fi
if [[ -n "$MAX_COST_INCREASE" ]]; then args+=(--max-cost-increase "$MAX_COST_INCREASE"); fi
while IFS= read -r scorer; do
  if [[ -n "$scorer" ]]; then args+=(--scorer "$scorer"); fi
done <<< "$SCORERS"

table="$(mktemp)"
gate=0
evalbar diff "${args[@]}" > "$table" || gate=$?
if [[ ! -s "$table" ]]; then
  exit $((gate > 0 ? gate : 1)) # no diff was made (bad input); evalbar has said why
fi
cat "$table" >> "$GITHUB_STEP_SUMMARY"

if [[ -n "$PR_NUMBER" ]]; then
  # Hidden first line that identifies our comment on the next push.
  export MARKER="<!-- evalbar-diff: $COMMENT_KEY -->"
  body="$(mktemp)"
  { echo "$MARKER"; cat "$table"; echo; echo "<sub>evalbar, commit ${HEAD_SHA:0:7}</sub>"; } > "$body"

  post_comment() {
    local comments="repos/$GITHUB_REPOSITORY/issues/$PR_NUMBER/comments" ids
    ids="$(gh api "$comments?per_page=100" --paginate --jq '.[] | select(.body | startswith(env.MARKER)) | .id')" || return
    if [[ -n "$ids" ]]; then
      gh api "repos/$GITHUB_REPOSITORY/issues/comments/${ids%%$'\n'*}" --method PATCH --field "body=@$body" --silent
    else
      gh api "$comments" --method POST --field "body=@$body" --silent
    fi
  }
  # A comment that cannot be posted must not hide or change the gate's result.
  post_comment || echo "::warning title=evalbar::Could not comment on the pull request. The job needs" \
    "'pull-requests: write', which pull requests from forks never get. The diff is in the job summary."
fi

exit "$gate"
