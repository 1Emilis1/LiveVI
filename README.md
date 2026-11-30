# LiveVI

LiveVI is an experimental, Windows-only Xbox Series compatibility layer for running a user-supplied copy of the game. It is a modified fork of [VIctory](https://github.com/Marvisak/VIctory), licensed under GPL-3.0-or-later.

> **You must provide your own legally obtained game files.** This repository contains no game files, keys, saves, screenshots, or proprietary assets. Keep your files outside this repository.
>
> **Unofficial project.** LiveVI is not affiliated with, endorsed by, or sponsored by Rockstar Games or Take-Two Interactive.
> Please help out this project by creating pull requests.
> This project is mainly for AMD cards, NVIDIA support is not planned yet.

## Status

**Experimental and not playable.** It can reach the game's menus and intro and has reached gameplay, but large parts of the world still render incorrectly or not at all. Expect very low frame rates, missing or black surfaces, material/texture pop-in, and instability. A previous run caused a D3D12 device hang; a later Nov. 30, 2026 baseline run exited cleanly, but the graphics problems remained.

The most recent source change in this snapshot was built on Nov. 30, 2026, but has **not** been verified in a game run. The last uncaptured gameplay measurements before that change were 6.5–9.3 FPS in a heavy scene, with substantial system-memory use, shared-memory spill, texture backlog, and buffer-descriptor allocation failures. These are observations from one development PC, not performance promises or confirmed causes of every visual defect.

Known open issues:

- Shadowed areas, cars, and other materials can appear black or incorrectly colored; some surfaces later change appearance. The exact cause of each visible surface is not established.
- Some room geometry and other world content is missing. One water compute shader translation failure is known; it does not explain the broad rendering problems.
- Texture uploads can lag behind gameplay. Memory pressure and buffer-descriptor region saturation are measured contributors to investigate, but no single root cause for all pop-in has been proven.
- Performance is far below playable, particularly in gameplay. Shader and pipeline coverage is incomplete.
- GPU device hangs have occurred in earlier runs. The latest baseline run exited cleanly, but stability is not established.
- The latest texture-alias retry change has not yet had a live game run. Per-run development logs and handoffs are intentionally not part of this export.
- The latest recorded test report (Nov. 28, 2026) had a failing `depth_bounds` GPU test on both an AMD GPU and the WARP software adapter; no later resolution is recorded. The latest source changes have not been validated on Windows hardware.

Do not treat a successful build as evidence that the game will run correctly. This project is a work in progress and is provided without warranty.

## Requirements

- Windows 10 or 11, 64-bit (Linux and macOS are not supported).
- A 64-bit CPU with AVX2.
- A Direct3D 12 GPU with Shader Model 6.6; mesh-shader support is needed for more of the world to render.
- Rust and Cargo. The repository pins the toolchain in [`rust-toolchain.toml`](rust-toolchain.toml); `rustup` installs it automatically.
- A compatible, legally obtained game installation/dump supplied by you. LiveVI does not help obtain or bypass access controls for game files.
- Several GiB of available Windows committed memory at startup. The game can use substantial system memory and GPU memory.

Compatibility with game builds is not guaranteed. The current source has no populated known-build list, and this project is not a supported consumer release.

### Development test PC

The reported gameplay measurements come from one development system:

- **CPU:** AMD Ryzen 7 9800X3D
- **GPU:** AMD Radeon RX 9070 XT, 16 GB VRAM (about 13.5 GiB available as the local D3D12 budget)
- **Memory:** 32 GB DDR5
- **OS:** Windows 11 IoT Enterprise LTSC

This is the machine used for development, not a minimum or recommended specification. Other CPUs, GPUs, drivers, and memory configurations have not been validated.

## Build and run

Open PowerShell in the repository folder. Keep the game files and all generated data outside the repository. Build LiveVI first:

```powershell
Copy-Item victory.example.toml victory.toml
```

Edit `victory.toml` and set `paths.game_dir` to the folder containing the title executable and its companion files. The file is ignored by Git. Then build and check the configuration:

```powershell
cargo build --locked --release --bin livevi
target\release\livevi.exe config
```

After the build, you can double-click `Launch LiveVI.bat`, choose your game's executable in the file picker, and LiveVI will launch it. The launcher sets `VICTORY_GAME_DIR` for that run; it does not edit game settings or move your files. You can also launch from PowerShell as below.

Run the executable from that game folder:

```powershell
target\release\livevi.exe run "D:\path\to\your\game\game_scarlett_master.exe" --execute
```

Replace the example path with the executable in your own compatible game files. The actual executable name may differ by game build. Saves and runtime data default to `%LOCALAPPDATA%\victory\data`; generated caches default to `%LOCALAPPDATA%\victory\cache`. You can set `VICTORY_DATA_DIR` and `VICTORY_CACHE_DIR` to move them. The runtime refuses to write game-derived data into the repository.

For a diagnostics build:

```powershell
cargo build --locked --profile diag --bin livevi --features diagnostics
```

This creates `target\diag\livevi.exe`. Diagnostics can slow the game down. Real-GPU runs may hang or reset the display driver; save your work first.

## Development checks

These checks do not need game files:

```powershell
cargo xtask install-hooks
cargo xtask policy
cargo test --locked --workspace
```

The asset-policy check is an allowlist for repository contents. Do not add game files, screenshots, shader dumps, logs containing proprietary data, or generated game-derived assets.

## Controls

With no controller connected, the focused game window accepts keyboard input as a gamepad:

| Keys | Gamepad |
|---|---|
| W A S D / I J K L | Left / right stick |
| Arrow keys | D-pad |
| Enter, Backspace, X, Y | A, B, X, Y |
| Q / E, Z / C | Shoulders, triggers |
| F / H | Stick clicks |
| Esc, Tab | Menu, View |

XInput controllers are also supported.

## Credits and license

- LiveVI is based on [VIctory](https://github.com/Marvisak/VIctory) by Marvisak and its contributors. The code is distributed under the [GNU GPL version 3 or later](LICENSE). Preserve upstream notices when modifying or redistributing it.
- The memory-page guard is attributed to myokex ([victory-amd](https://github.com/myokex/victory-amd), commit `c6dc4d8`), adapting VIctory PR #115 by Spexivus, its correction by joroyt, and part of VIctory #1122 by tightfall. The read-beside fix for kernel reads into title memory is attributed to Joshua Odom (commit `10ea38e` in the same fork family). Relevant source notices are retained.
- Third-party dependency licenses remain applicable; see `Cargo.lock` and the license notices in the source.

This is an unofficial fan project. All game trademarks and content belong to their respective owners.
