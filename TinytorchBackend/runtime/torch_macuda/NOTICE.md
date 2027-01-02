# Third-party notices

`remote-driver/` is the CUDA driver compatibility library and socket server from macuda commit `e797e313654ad1c7dd86d60667751ab3872c3a12`. These files retain the upstream MIT license in [LICENSE-MACUDA](LICENSE-MACUDA).

macuda's `libtinynv` is based on tinygrad. NVIDIA open GPU kernel module source used at build time, CUDA Toolkit redistribution headers, the pinned GSP firmware, and TinyGPU's signed DriverKit application each retain their upstream licensing and distribution terms. The bootstrap step fetches these into the ignored `.build/` directory. It does not copy them into this repository.

The Linux PyTorch packages and container image are third-party software. Their exact pinned dependencies are listed in [requirements-linux-arm64.lock](requirements-linux-arm64.lock) and their licenses are provided by their respective upstreams.
