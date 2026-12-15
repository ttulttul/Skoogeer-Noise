# Changelog

## Unreleased
- Text Overlay and Image Compare now share selected fonts with compatible ComfyUI-Modal workers.
- Added `Text Overlay (Markdown)` for placing styled text in a padded image box with optional shadow and background. Markdown tables support column alignment and wrapped cells.
- `Next Seeds` now checks `count` at run time and raises a clear error when it is outside `1..4096`. ComfyUI only enforces widget ranges for typed-in values, so a linked count, for example from a `Primitive Int` set to `randomize`, could arrive as a huge negative number (a confusing `count_per_output must be positive` error) or a huge positive one (an effectively endless run).
- Added a second output to `Model Merge Multiple` with model names and normalized weights in a Markdown table.
- Restored missing Primitive dropdowns when reopening Diffusion Model Names workflows. Removing a Primitive now keeps the remaining model selections in order without duplicating the last one.

## 1.2.67 - 2026-12-14
- Added `Model Merge Multiple` with relative weights and a new socket for each additional model.

## 1.2.66 - 2026-12-14
- Added `Diffusion Model Names` (`model/batch`). Connect 1–50 `unet_name` primitives to run `Load Diffusion Model` once per name in socket order.

## 1.2.65 - 2026-12-03
- `Image Channel Match` has a new optional `reference_mask` input. When it is connected, the reference statistics come only from masked reference pixels, each weighted by its mask value, so a face can be matched to the skin in the reference rather than to the whole frame. Unconnected, every reference pixel counts, as before.
- The mask is resized to the reference and may have batch 1 or the reference's batch size. A reference sample whose mask is entirely zero falls back to all of its pixels and logs a warning. In `oklch` and `cielch` the mask also weights the hue rotation.

## 1.2.64 - 2026-12-03
- Added `Image Channel Match` (`image/color`), the `IMAGE` counterpart of `Latent Channel Match`. It transfers each channel's mean and standard deviation from a `reference` image onto a `target` image in the chosen `color_space`, with the same `mix` and optional `mask` inputs.
- `color_space` offers perceptual spaces (`oklab` (default), `oklch`, `cielab`, `cielch` (HCL), `xyz`) and device/workflow spaces (`srgb`, `display_p3`, `adobe_rgb`, `cmyk`, `acescg`, `linear_srgb` (Rec. 709 primaries)). Images are treated as sRGB, converted into the space, matched, and converted back to sRGB, clamped to `0..1`.
- In `oklch` and `cielch`, lightness and chroma get mean/std transfer and hue is rotated so its chroma-weighted circular mean matches the reference; hue spread is kept. `cmyk` is a naive device conversion with no ink profile, so its match is approximate. Extended-gamut CMYK+ (ECG) is not offered because it needs press-specific ink characterisation.

## 1.2.63 - 2026-11-19
- Added `Random Float` (`utils/random`), which emits seeded random floats between `min` and `max`. `count` sets how many: `1` acts as a single `FLOAT`, and a larger count gives a `FLOAT` list so downstream nodes run once per value. Raising `count` keeps the earlier values unchanged.

## 1.2.62 - 2026-11-19
- `Bounding Box` has a new `minimum_active` input and `empty` output. `empty` is true when the share of mask pixels above `threshold` (0 to 1, counted before noise filtering) is below `minimum_active`, and always true when no pixel is above `threshold`, so a switch node can skip later processing. Both were added last so saved workflows keep their widget values and links.

## 1.2.61 - 2026-11-19
- `Bounding Box` has a new `bounded_mask` output: the input mask cropped to each box, from `(x, y)` to `(x + width, y + height)`. It is a `MASK` list with one crop per mask, because boxes in a batch can differ in size. An empty box gives a single zero pixel.

## 1.2.60 - 2026-11-19
- Added `Bounding Box` (`Mask/Analysis`), which outputs the `x`, `y`, `width`, and `height` of the box around a mask's pixels above `threshold`, one box per mask in the batch, plus a `filtered_mask` showing the pixels that were bounded. `padding` grows the box, clamped to the mask.
- `noise_filter = main_blob` ignores stray specks and clumps. It drops crumbs smaller than `min_clump_ratio` of the biggest clump, groups clumps within `merge_distance` empty pixels into blobs, and keeps the blob with the most total mask value (plus any blob scoring at least `secondary_blob_ratio` of it).
- Blob grouping uses its own run-based connected-component labelling and summed-area dilation, so it needs no new dependencies and its speed does not depend on `merge_distance`.

## 1.2.59 - 2026-11-19
- `Mustache Template` now honors `{{name:randomize}}` in its own template text. Each such placeholder draws a fresh value from the variable's original list (weights and nested references included), so `The sky is {{color}}. The clock is {{color:randomize}}.` gives the clock its own color within a single prompt. Previously the option was ignored there and every occurrence used the sampled value.
- `{{name:repeat}}` in the template reuses the most recent value used for that variable in the same prompt. Plain `{{name}}` and `{{name:static}}` still use the sampled value, so existing templates render exactly as before.
- Template draws are seeded from the sampler's `seed` and each entry's position. `Mustache Variable Sampler` entries carry their source lists through `Merge Mustache Variable Sets` and the list utilities; entries without them fall back to the sampled value and log a warning.

## 1.2.58 - 2026-11-17
- Added `Image Compare (Side by Side)`, the pack's first ComfyUI v3 (`comfy_api.latest`) node. It places two images side by side or stacked with a user-supplied label for each, modelled on Comfyroll's `CR Simple Image Compare`.
- The `font` dropdown lists every font face installed on the ComfyUI server, by family and style. `SKOOGEER_FONT_DIRS` adds more folders, and `Pillow default` works when no fonts are installed.
- Options cover label position (bottom, top, none), horizontal or vertical layout, how `image_b` is resized to match `image_a` (`fit`, `stretch`, `none`), gap, border, a dark or light theme, and an automatic font size. Batches are compared pair by pair.

## 1.2.57 - 2026-11-12
- Added `Mask Gaussian Blur`, the `MASK` counterpart of `Latent Gaussian Blur`. It blurs `(H,W)`, `(B,H,W)`, or `(B,1,H,W)` masks with a separable Gaussian, keeps the input shape, and clamps to `0..1`. `sigma` goes up to `100` because masks are usually image-sized, and an optional `limit_mask` limits where the blur applies.

## 1.2.56 - 2026-11-07
- Added `Float Range`, a list-valued `FLOAT` source (start, stop, step, `include_stop`) for sweeps such as a KSampler denoise sweep. It also outputs the item `count`.
- `repeat_each` and `repeat_list` repeat each value or the whole list, so two list inputs can line up as a full grid even though ComfyUI pairs list inputs by position.
- Values are rounded to 10 decimals so steps like 0.1 give clean values, and ranges over 10,000 items, zero steps, and steps that point away from `stop` raise errors.

## 1.2.55 - 2026-11-05
- Added `Load Mustache Variables`, which reads `Mustache Variables` YAML from a file. It has a **choose file** button that browses the ComfyUI server's filesystem through a new `/skoogeer/mustache/browse` route, and it re-runs when the file contents change.
- The package now ships a `web/` frontend extension (`WEB_DIRECTORY`).

## 1.2.52 - 2026-05-28
- Added a `mode` control to `ImageToBatch` and `LatentToBatch`; `replace` is now the default behavior, while `insert` preserves the previous shift-right behavior.
- Added regression coverage for replacement mode keeping batch size unchanged and for multi-item replacement bounds.

## 1.2.51 - 2026-05-28
- Added `ImageToBatch` and `LatentToBatch` nodes for inserting image or latent items into existing batches at a selected index.
- Added tests for prepend, middle insert, append, multi-item insert, latent metadata preservation, and invalid index handling.

## 1.2.50 - 2026-05-27
- Added `Models List`, a list-valued `MODEL` utility node for fan-out workflows that feed multiple model patcher objects into downstream nodes such as native `KSampler`.
- Added regression coverage for the node contract and ComfyUI's current list-mapping behavior for `KSampler.model`.

## 1.2.28 - 2026-05-21
- Added `clamp_cfg_after` to `KSampler (LoRA Sigma Inverse)` so scaled CFG can snap to `1.0` after a selected sampling step instead of relying only on the linear LoRA-strength curve.
- Added regression coverage for the CFG clamp boundary behavior.

## 1.2.27 - 2026-04-15
- Added `scale_cfg` to `KSampler (LoRA Sigma Inverse)` so CFG can be reduced dynamically toward `1.0` as scheduled LoRA strength increases.
- Added regression coverage for dynamic CFG scaling in both the hook fallback path and the bypass injection path.

## 1.2.26 - 2026-04-01
- TurboQuant runtime stats now reset automatically at the start of each new sampling run via a sampler pre-CFG hook, so fallback summaries no longer accumulate stale counts across runs.
- Added regression coverage for the per-run stats reset behavior.

## 1.2.25 - 2026-04-01
- Changed `Model (TurboQuant Attention)` defaults to conservative values for diffusion use: `bits=8`, `quantize_values=disable`, `use_qjl=disable`, `max_token_product=262144`, and `memory_margin_mb=1024`.
- Added an explicit warning log when users choose aggressive TurboQuant settings that are likely to hurt image quality or still be slower than baseline.

## 1.2.24 - 2026-04-01
- Reworked `Model (TurboQuant Attention)` to preserve ComfyUI's original optimized attention kernel by passing transformed `q/k/v` back into `original_func(...)` instead of materializing dense logits in Python.
- Added `max_token_product` and `memory_margin_mb` guards so oversized or memory-risky attention calls skip cleanly before OOM.
- Temporarily disabled the QJL correction path at runtime because it reintroduced dense-memory blowups on large diffusion layers.

## 1.2.23 - 2026-04-01
- Added TurboQuant runtime instrumentation with applied/fallback counters, per-reason skip tracking, periodic summary logging, and optional per-fallback logging.
- Added `log_every` and `log_fallbacks` controls to `Model (TurboQuant Attention)` and test coverage for the new stats behavior.

## 1.2.22 - 2026-04-01
- Added `Model (TurboQuant Attention)`, a second `MODEL` patch node that applies a TurboQuant-inspired attention override with random orthogonal rotation, scalar quantization, and optional QJL-style residual correction on logits.
- Locked `Model (RotorQuant Attention)` back to `keep_components=3` because the lossy `1`/`2` component variants produced poor image quality in practice.
- Added test coverage for the TurboQuant model patcher and updated RotorQuant tests for the exact-only behavior.

## 1.2.21 - 2026-04-01
- Added `Model (RotorQuant Attention)`, a ComfyUI-style `MODEL` patch node that injects an experimental RotorQuant-inspired attention override through `transformer_options`.
- The override uses deterministic 3D rotor blocks with optional per-triplet rank reduction (`keep_components=1..3`) and falls back cleanly to any previously installed attention override when its gating conditions are not met.
- Added tests covering exact full-rank behavior, compressed-path shape preservation, delegate fallback, and non-mutating model clone patching.

## 1.2.19 - 2026-03-01
- Fixed intermittent bypass-LoRA CPU/GPU mismatches by synchronizing adapter tensors to the active UNet input device at runtime in `KSampler (LoRA Sigma Inverse)`.
- Added test coverage for adapter-device synchronization behavior.

## 1.2.18 - 2026-03-01
- Added `min_lora_step` and `max_lora_step` to `KSampler (LoRA Sigma Inverse)` to gate LoRA application by step index.
- Added `-1` unbounded semantics for step gates, so each side defaults to always enabled when set to `-1`.

## 1.2.16 - 2026-03-01
- Added `min_lora_strength` to `KSampler (LoRA Sigma Inverse)` so LoRA strength can interpolate from a non-zero (or negative) start value to `max_lora_strength` across the sigma schedule.

## 1.2.14 - 2026-03-01
- Optimized `KSampler (LoRA Sigma Inverse)` to prefer one-time bypass LoRA injection with runtime multiplier updates, avoiding per-step LoRA repatching for adapter-based LoRAs.
- Added bypass-path test coverage and retained hook-scheduling fallback for non-bypass-compatible LoRA patch types.

## 1.2.13 - 2026-03-01
- Added `KSampler (LoRA Sigma Inverse)`, a KSampler-style node with embedded model-only LoRA loading and per-step sigma-inverse LoRA strength scheduling.
- Added tests covering sigma-inverse schedule math and scheduled hook application behavior.

## 1.1.0 - 2025-12-23
- Added `Latent Noise` and `Image Noise` nodes.

## 1.0.0 - 2025-12-23
- Initial release.
- Extracted Mesh Drag nodes and Latent Channel Stats Preview from `ComfyUI-FlowMatching-Upscaler`.
