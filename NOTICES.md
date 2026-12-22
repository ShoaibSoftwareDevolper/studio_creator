# Ownership and dependencies

No new license is granted for PersonalStudio. The owner retains their rights. Access to source code does not establish permission to redistribute it or a client's media.

This checkout contains application source, configuration, schemas, guidance and dependency manifests. It supplies no fonts, LUTs, sound recordings, reference images, model weights, Chrome, FFmpeg binaries, vendored Python wheels or JavaScript dependency tree.

- The [Python lock](uv.lock) and [speech lock](workers/speech/uv.lock) select packages from PyPI. Review the installed distributions' metadata and license files before redistributing any environment. PyAV wheels can contain FFmpeg libraries. Consult [FFmpeg legal information](https://ffmpeg.org/legal.html) for your particular build.
- The [graphics lock](graphics/package-lock.json) records npm packages and available license declarations. Remotion 4.0.550 uses [its own license and pricing terms](https://www.remotion.dev/docs/license). Check eligibility and telemetry before browser rendering or team use. Installation confers no paid entitlement. Skia is the default director renderer.
- The optional [multilingual Tiny checkpoint](https://huggingface.co/Systran/faster-whisper-tiny) has an MIT model card. Preserve its upstream notices. Setup checks four files against pinned sizes and SHA-256 at revision `d90ca5fe260221311c53c58e660288d3deb8d356`.
- Optional [PP-HumanSeg](https://github.com/opencv/opencv_zoo/tree/main/models/human_segmentation_pphumanseg) and noise reduction weights require separate rights checks. See the [manual](docs/owner/manual.md). The local pipelines can work without these weights.
- DejaVu, Liberation and Noto fonts must be obtained separately. Check embedding, commercial-use and delivery rights for all supplied assets. Credit each creator as required. Keep model, reference and stock licenses with the private project.

Review upstream terms again when versions or use cases change.
