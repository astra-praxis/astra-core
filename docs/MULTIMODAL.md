# Multimodal (Images) — Scope, Invariants, Decisions

Single source of truth for Astra's image pipeline. Host code comments point
here (`astra-core/docs/MULTIMODAL.md`); older references to
`MULTIMODAL_SPEC.md` / `IMAGES.md` are stale — those files never existed in
this repository.

Status: core image primitives and provider transport are implemented.
End-to-end image workflows are still being completed:

- User image input: mobile path available; desktop paste input pending.
- Tool image reads: runtime path available; frontend display pending.
- Generated images: artifact persistence available; thread inline
  integration pending.
- History restore and rewind: verification and fixes pending.

Video and screen capture are reserved, not built (§8).

## 1. Scope & non-goals

In scope: user image input, `read_file` image results, `generate_image`
output, chat display, history restore.

Non-goals (do not build without a new decision): a media/asset registry
crate, an asset GC service, video capture/understanding, screen capture
daemons, message-model rewrites, extra event buses. Existing primitives
(`ImageContent`, `MessageContent::ToolImage`, `ToolOutput.images`,
`MediaRef`, provider adapters) are sufficient.

## 2. Message model & budgets

- `MessageContent` (internally tagged, snake_case): `Text`, `Image`,
  `ToolImage { call_id, image }`, `ToolUse`, `ToolResult`.
- `ImageContent` is an inline, normalized PNG (base64 + width/height). There
  is deliberately no mime field and no URL/asset-reference variant in the
  chat message model. Generation-side references (`MediaRef`) live only in
  the generation protocol and never enter `ChatMessage` directly.
- Budgets (hard limits, enforced by `validate_images` before every model
  request): ≤ 4 images per request (user + tool images share one budget,
  counted on the compacted request view), ≤ 2 MiB per image, longest edge
  ≤ 1568 px. Token estimate: `85 + 170 * ceil(w/512) * ceil(h/512)` —
  base64 is never counted as text.
- Budget retention (no auto-eviction, no silent truncation): the runtime
  never drops images already in the context to make room for new ones.

  | Source | When the budget is exhausted |
  |---|---|
  | User uploads | Highest priority; kept, never auto-replaced |
  | `read_file` tool images | Artifact kept; explicit notice that the image did not enter the model context |
  | `task_result` generated images | All artifacts kept; non-inlined images stay previewable and can be loaded on demand (e.g. `read_file` on a specific image) later |
  | Screen frames (future) | Temporary; only the current frame, never appended continuously (§8) |

  A later turn may always load a specific non-inlined image on demand; a
  full budget must not make previously generated images unreachable.
- Persistence invariant: stored messages preserve the canonical
  `ChatMessage` representation, including inline image content
  (`messages.message` = full JSON). Model request views may apply
  compaction and other documented transformations (§2 budgets);
  provider serialization is handled separately by adapters. Restoring a
  stored message requires deserialization only, with no semantic
  conversion.
- Compaction drops images from the *model view* (kept in persistent
  history, represented by the summary). Known cost: the first compaction's
  summarizer request still receives the full untrimmed view, images
  included.

## 3. Tool images (`read_file`)

- A successful image read returns `ToolOutput { content: "image/png: WxH",
  images: [ImageContent], artifacts: [image metadata] }` — text and image
  travel together; the run loop appends the image as `ToolImage { call_id }`
  into the same user-role message as the tool result.
- Image reads reject `offset`/`limit` (no silent text downgrade); source
  budget 20 MiB / 24M px; decode is serialized (semaphore 1).
- The full image reaches the model but never the event stream (§6).

## 4. Generated images (`generate_image` → chat content)

Pipeline: tool (paid confirmation inside the tool is the only gate) →
background task → provider (OpenAI Images, forced `b64_json`) → host
`MediaStore` persists `{app_data_dir}/media/{uuid}` → model polls
`task_result`.

`task_result` output rules:

1. **Generation capacity is not coupled to the context budget.** A request
   may produce 1–20 images; none are ever dropped because of context limits.
2. Every successfully persisted media output becomes a structured
   `Artifact` (`asset:{id}` + metadata) → `ToolCallCompleted` event →
   frontend previews via `media_read_asset` (lazy data URL).
3. Up to `MAX_IMAGES_PER_REQUEST` (4) *stored* image outputs are additionally
   inlined into `ToolOutput.images` → `MessageContent::ToolImage` → SQLite →
   next-turn model context. This makes generated images first-class chat
   content and lets the model "see" what it produced.
4. Inline failures (unreadable asset, over-budget pixels, unsupported
   format) are reported explicitly in the tool text; the artifact remains.
   Nothing fails silently. TemporaryUrl outputs stay artifact-only (not yet
   downloadable by id from the tool context).
5. Inline image attachment is **best-effort and must not invalidate an
   otherwise successful `task_result`**: tool text and artifacts always
   persist, and the task stays successful even if every inline is
   rejected. The runtime must explicitly report inline rejection (which
   images did not enter the model context, and why) while preserving the
   successful tool result and all artifacts; images are attached as
   `ToolImage` only when the current request budget allows. Rejected
   inlines stay previewable artifacts and can be loaded on demand later.

Error responsibility layers — each layer reports its own failures
explicitly; a lower layer never rolls back an already successful task:

| Error origin | Owner |
|---|---|
| Asset unreadable / unknown id | `task_result` inline step |
| Decode, format, size normalization | image normalization (`read_file` / inline normalize) |
| Per-request image budget | runtime, before the model request is built |
| Model vision capability | provider/runtime capability validation |

Read-side access to asset bytes goes through `astra_generation::AssetSource`
(host `MediaStore` implements it; `None` keeps results artifact-only — this
keeps `task_tools::register` usable without a storage backend).

## 5. Vision gating (capability-config only)

There is **no user-facing image toggle**. The only gate is model capability,
resolved once per provider configuration:

1. Explicit declaration wins: `models = [{ id = "...", vision = true|false }]`.
2. Otherwise name-based inference (`infer_model_capabilities`).
3. Neither confirms support → vision is **off** for that model, and an image
   request fails with an actionable error telling the user how to declare
   `vision = true` for unlisted models. Unknown ≠ unsupported: declaration is
   the escape hatch, so unknown models are never silently stripped of images
   — they fail loudly instead.
4. `ResolvedModel.vision` is wired into the backend (`with_capabilities`);
   the OpenAI-compatible backend's transport switch (`ImageEncoding`) is
   derived from it. The Anthropic backend supports native image
   serialization; actual vision availability is still determined by the
   resolved model capability — backend protocol support alone does not
   imply that every Anthropic model supports vision.
5. All rejections are loud (`validate_images`): messages with images never
   get sent as text-only.

Vision capability comes only from the provider/model configuration; there
is no separate user authorization switch. "Latest configuration" (D5)
therefore means the latest provider/model settings — a configuration edit
never re-opens images for a resolved model that cannot accept them.

Vision state is bound to the provider/model configuration: changing model or
endpoint rebuilds the cached Thread between runs (existing `dest_changed`
semantics); a running request is never interrupted by a configuration edit,
and queued messages are gated again with the current configuration at send
time.

## 6. Events & frontend display

Events never carry image bytes (asserted by tests; `agent_events.log` stays
free of base64). The UI learns about images through user entries
(`UserImage`, base64 from the input path), structured `Artifact`s on
`ToolCallCompleted` (asset references), and `ToolImage` content restored
from history.

Target frontend behavior — treat this as the acceptance bar, not the
currently verified state:

- User entries render attached images.
- `ToolImage` content is restored and rendered where applicable.
- Structured image artifacts render as inline thumbnails in tool cards.
- Thumbnails load lazily through `media_read_asset`.
- Clicking a thumbnail opens a zoomable preview.
- Load failures show an explicit error state.

Frontend display rules: no internal paths, no base64 in text, no broken
message when an image fails to load.

## 7. Persistence & history

Generated images persist in the runtime thread as `ToolImage` content
inside the full `ChatMessage` JSON; restored threads therefore re-send
them to the model subject to §2 budgets. UI history restoration and rewind
must preserve and render `tool_result` text and `tool_image` entries (D6);
tool call args are not reconstructed. The UI history replay path
(`agent_sessions.json`) is not considered complete until restoration and
rewind tests verify this behavior. Asset files are never garbage-collected
today, so `asset:{id}` references stay resolvable — a future GC must
respect this dependency first.

## 8. Forward compatibility

- **Video**: `MediaRef { kind: Video }`, `MediaLocation`,
  `OperationKind::VideoGeneration` and `Modality::Video` already exist in the
  generation/capability layers. A future `MessageContent::Video` variant is
  additive for the tagged enum, but old binaries reading new rows will fail
  deserialization — cross-version DB sharing needs a tolerance strategy (or
  a schema bump) before shipping video content. Video must be
  reference-based (`MediaRef`), never inline base64.
- **Screen capture**: temporary screenshots may reuse `Image` inline content.
  Screen frames are ephemeral: they are not persisted unless the user
  explicitly saves or submits them as message content, continuous frames
  are never appended to the thread, and any capture cache keeps only the
  latest frame (overwrite policy). No per-frame assets, no new daemon, no
  high-frequency event streaming.
- `ImageEncoding` currently doubles as the OpenAI-compatible transport
  switch; treat it as derived from resolved vision capability, not an
  independent user setting.

## 9. Decision record (2026-12)

| # | Decision |
|---|---|
| D1 | Vision gating comes from provider/model capability configuration only; there is no separate user authorization switch. Explicit declaration > inference; unresolved → deny with actionable error. Backend image serialization support (e.g. Anthropic) does not by itself mark every model vision-capable — the resolved model capability decides. |
| D2 | Generation keeps 1–20 image capacity; ≤ 4 inlined per request; the rest stay artifacts, previewable in the UI. |
| D3 | Preview data source: original artifacts + existing read commands (`media_read_asset` / `preview_read_file`); no byte duplication for display. |
| D4 | Display: tool-card inline thumbnails + click-to-zoom first; no message/event protocol additions for phase 1–2. |
| D5 | Configuration changes never interrupt a running request; "latest configuration" means the latest provider/model settings only (no independent user image toggle exists); queued messages re-gate at send time. |
| D6 | Rewind/history restore keeps `tool_result` text and `tool_image` content; tool call args are not reconstructed. |
| D7 | No silent image loss anywhere: count over-limit, unsupported vision, decode failure, queue retry, restore — each has an explicit outcome. |
| D8 | Inline image attachment is best-effort: over-budget inlines never invalidate a successful tool result — text and artifacts always persist and every rejection is reported. No auto-eviction of images already in context; user uploads have highest priority. |
