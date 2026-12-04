#!/bin/sh
# Name the staged VirGL driver for the SGFX loader. Applications open it with
# dlopen and never link it; each application repository owns its own rustflags.
# The driver is built only for the architectures listed in bundle.toml.
set -eu
if [ -e "$1/libsgfx_scarlet_virgl.so" ]; then
    printf 'abi=2\nname=scarlet-virgl\ngpu_backend=virtio-gpu\nlibrary=libsgfx_scarlet_virgl.so\n' > "$1/scarlet-virgl.sgfx-driver"
fi
