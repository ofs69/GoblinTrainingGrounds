# Export and parity

```
python goblintrain.py export <project> --run mine --pack mine
```

`export` converts a checkpoint into a **pack** in a GoblinScript bundle.
Then it verifies the export against the Python pipeline.

- The bundle is `projects/<project>/bundle` unless you set `--bundle`.
- The first export writes the full bundle.
- A later export checks that the perception matches, then adds its pack.

## Bundle

A bundle (format 5) holds one frozen perception and any number of packs:

```
bundle/
  manifest.json        everything the Rust side reads
  vjepa_pca.onnx       encoder + PCA projection, traced fp16
  transnet.onnx        shot boundaries
  packs/<name>/
    head.onnx          frontend + trunk + every deploy head, per chunk
    mask.onnx          attention for auto-crop and the GUI preview
    env_step.onnx      one step of the envelope's AR decode
```

The manifest block of the pack records the decode contract:

- chunk and context lengths, converted to the row grid of the bundle
- the styling constants (stillness gate, dwell lock thresholds, reversal
  snap, amplitude bound, sub-frame mode, …)
- the seed and step count of the envelope.

Export reads these values from `goblintrain/jepa_infer.py` and
`goblintrain/common.py`. Nobody copies them by hand. The bundle and the
Python decoder are one decode. A hand-copied literal becomes incorrect
without warning when a constant changes.

### Export privacy

Every export removes ONNX metadata and doc strings, including stack
traces in nested graphs and functions. Adding a pack also checks the
shared graphs and all existing packs. This runs even with `--no-parity`.

The manifest stores `model-` followed by the first 16 hex digits of the
cleaned `head.onnx` SHA-256 digest in each pack's `checkpoint` field.
Export passes the local checkpoint directly to parity. Older packs can
be cleaned without their original checkpoints.

Pack names and labels are public. Use `--pack` and `--label` to choose
what appears in the bundle. Before replacing any files, export checks
the graphs and manifest for local usernames, paths and stack traces.
It stops if it detects a remaining match, an external tensor or an
ONNX file missing from the manifest. Keep unrelated graphs outside the
bundle directory.

### Shared inference graphs

The CUDA and DirectML clients use the same bundle. A new full export
reorders the columns and bias of each QKV projection once. The result
holds the even channels of Q and K together, then the odd channels,
then V. Each block rotates the pairs in fp32 and restores their original
order before packed fp16 attention. The graph shares the traced sine
and cosine operations across blocks so each backend keeps its own
rounding. The key mean retains the original shape and reduction axis.
Adding a pack to an existing bundle reuses its encoder without retracing it.

The CPU head accepts an optional `pooled_prefix` of shape
`(1, channels, prefix_rows)`. Its default is empty, so callers can send
the whole window with just `x_i8` and `cut`. The `pooled` output holds the
row-local features for the entire window. GoblinScript keeps the last
`2 * ctx` rows in memory for the next full window. With the standard
chunk and context, it pools 1,024 new rows and runs the temporal trunk
over all 3,072. It processes partial windows in full. Graphs without
`pooled` work with the same decoder.

## Verification layers

1. **Trace-time verify** (part of `export`): ONNX Runtime runs each traced
   graph against the torch module it was traced from. The fixtures have
   the shape of real data. On a mismatch, the export stops. Graphs are
   traced into a staging directory. They are promoted file by file only
   after all checks pass. Thus a failed export does not change the
   existing bundle. The exporter also checks the grouped input of each
   attention block against the traced operations on CPU, and compares
   the head's full-window results with prefix reuse on the same fixture.
2. **Parity** (runs after export unless `--no-parity`): one prepared clip
   of your project goes through the bundle graphs and through the Python
   pipeline. Requirements:
   - latents correlate above the gate
   - each published track agrees row for row within tolerance: phase,
     level, rails, envelope (autoregressive decode included) and the
     reversal heads.

   The level and the rails are sharpened expectations. On a row where two
   bins almost tie, the two backends use a different fp32 accumulation
   order. This can move that one row by a tenth of a position. Thus a
   track whose worst row exceeds the bar still passes when both are true:
   - its mean difference is less than a tenth of the bar
   - its correlation holds.

   The report prints the worst row, the mean and the count of rows over
   the bar. A wrong graph moves every row and fails both conditions.
   `--clip <id>` selects the clip.
3. **`--rust`** sends the same rows to the GoblinScript executable.
   The command uses the newest application build in `goblinscript/target/release`,
   `goblinscript/target/debug` or directly in `goblinscript/dist`. It skips
   the UI lab. To check a specific unpacked package, pass its executable
   with `--rust --exe PATH` on the export command.
4. **`goblintrain.py check`**: the standing decode-invariant check.
   Fixtures pin the constants that both decoders copy. Thus a value
   changed on one side only fails the check.

## Use a pack

From the training repository root, open the desktop app with the exported
bundle and the pack named by `--pack`. Substitute the path to the
executable if it is outside your PATH.

```
goblinscript --bundle projects/mine/bundle --model mine
```

Select videos in **Videos**, then press **Draft**. In **Queue**, open a
completed draft in **Edit**. Use **Compare** to view another model's
script alongside the current one.

To draft from a shell, supply a video or folder. Add `--review` to open
the editor after drafting.

```
goblinscript --bundle projects/mine/bundle --model mine video.mp4
```

- A directory passed with `--bundle` overrides the bundle inside a release
  binary. Thus a released `goblinscript.exe` drafts with your pack, the
  same as a build from source.
- `--models mine,v0.6.0` writes two drafts from one encode. Both packs
  must be in the supplied bundle. Use this option separately from
  `--review`, which lets you switch models in the editor.
- The latent cache key depends only on the perception. Thus a pack switch
  runs only the heads again, not the encode.

For a standalone build, see the [client build instructions](../goblinscript/README.md#building-it).
The packager embeds the contents of `goblinscript/bundle/`. To try an
export without changing that directory, use `--bundle` as shown above.
