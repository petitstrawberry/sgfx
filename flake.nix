{
  description = "SGFX graphics runtime and Vulkan driver for Scarlet";

  nixConfig = {
    extra-substituters = [ "https://scarlet-rust-toolchain.cachix.org" ];
    extra-trusted-public-keys = [
      "scarlet-rust-toolchain.cachix.org-1:p+coBExi0nNTIvWF/oM9H9/1/GhwFtqGZ2Vs+4pYl6o="
    ];
  };

  inputs = {
    # The Scarlet toolchain and its Cargo builder.
    scarlet-rust-nix.url = "github:petitstrawberry/scarlet-rust-nix/2e7661dd631ff2bad8226f58624d3c85b698569a";
    # The toolchain's own package set, so its cached builds are reused.
    nixpkgs.follows = "scarlet-rust-nix/nixpkgs";
  };

  outputs =
    { nixpkgs, scarlet-rust-nix, ... }:
    let
      lib = nixpkgs.lib;
      systems = [
        "aarch64-darwin"
        "aarch64-linux"
        "x86_64-linux"
      ];
      triples = {
        aarch64 = "aarch64-unknown-scarlet";
        riscv64 = "riscv64gc-unknown-scarlet";
        x86_64 = "x86_64-unknown-scarlet";
      };
    in
    {
      # Scarlet artifacts, for Scarlet images to compose:
      #
      #   scarlet-<arch>         the native runtime, as platforms/scarlet stages
      #                          it: the VirGL driver plugin under lib/sgfx and
      #                          its loader configuration
      #   scarlet-<arch>-vulkan  the Vulkan driver, lib/libvulkan_sgfx.so
      packages = lib.genAttrs systems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          src = lib.fileset.toSource {
            root = ./.;
            fileset = lib.fileset.unions [
              ./Cargo.toml
              ./Cargo.lock
              ./LICENSE
              ./crates
              ./platforms/scarlet/install-config.sh
            ];
          };
          # One set of offline sources for the workspace lock.
          cargoDeps = scarlet-rust-nix.lib.vendorCargoDeps {
            inherit pkgs;
            name = "sgfx";
            lockFile = "${src}/Cargo.lock";
            hash = "sha256-5PQqwvyLzG8hk7tm3Si2jKxcgsW7qZbBYrLFgrR5BQg=";
          };
          build =
            arch: args:
            scarlet-rust-nix.lib.buildRustPackage (
              {
                inherit pkgs src cargoDeps;
                target = triples.${arch};
              }
              // args
            );

          runtime =
            arch:
            build arch {
              name = "sgfx-scarlet-${arch}";
              package = "sgfx-backend-scarlet-virgl-plugin";
              libraries = [ "sgfx_scarlet_virgl" ];
              postInstall = ''
                mkdir -p $out/lib/sgfx $out/share/licenses/sgfx
                mv $out/lib/libsgfx_scarlet_virgl.so $out/lib/sgfx/
                sh ${src}/platforms/scarlet/install-config.sh $out/lib/sgfx
                cp ${src}/LICENSE $out/share/licenses/sgfx/LICENSE
              '';
            };

          vulkan =
            arch:
            build arch {
              name = "sgfx-scarlet-${arch}-vulkan";
              package = "vulkan-sgfx";
              libraries = [ "vulkan_sgfx" ];
              defaultFeatures = false;
            };
        in
        {
          scarlet-aarch64 = runtime "aarch64";
          scarlet-riscv64 = runtime "riscv64";
          scarlet-x86_64 = runtime "x86_64";
          scarlet-aarch64-vulkan = vulkan "aarch64";
          scarlet-riscv64-vulkan = vulkan "riscv64";
          scarlet-x86_64-vulkan = vulkan "x86_64";
        }
      );
    };
}
