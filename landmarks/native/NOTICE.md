# Pinocchio and native client

Pinocchio: Copyright (C) 2007 Ilya Baran, LGPL-2.1-or-later.
Full license: [pinocchio/COPYING](pinocchio/COPYING).
[Upstream](https://github.com/jingma-git/Pinocchio), revision
`814aae71bbca70a07aca82440fd382e5a7143440`.
`embedding_cli.cpp` and `anatomical_branches.h` are also supplied under
LGPL-2.1-or-later with full source.

Local modifications (recorded 2026-10-15; present by 2026-10-09):
- `embedding.cpp`, `pinocchioApi.h`: optional matched-penalty output.
- `utils.h`: equivalent constexpr power of three for the MSVC array bound.

Client change on 2026-10-15: `--human-template` exports the public
`HumanSkeleton` after the library's bounding-box normalization.

Client changes on 2026-10-16: shared geometry for parallel template searches;
torso-rooted anatomical domains restrict candidate joints before embedding.

Rebuild from the supplied source with the installed Windows MSVC toolchain:

```python
from landmarks.native_embedding import build_embedding
exe, receipt = build_embedding('C:/path/to/new-build-cache')
```

The build retains `build.cmd`, compiler logs and the import library. The client
`motionroom_embedding.exe` dynamically links `motionroom_embedding_native.dll`.
Replace the adjacent DLL with a compatible modified DLL, or set
`MOTIONROOM_RIG_EMBEDDING_EXE` to an independently rebuilt executable with that
DLL beside it. User replacements are not overwritten or rejected by hash.
The source ZIP includes all library/client sources and the build generator.
Product terms must preserve the LGPL component's modification rights and
reverse engineering for debugging those modifications.
