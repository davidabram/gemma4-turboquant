{
  description = "llama.cpp TurboQuant CUDA shell for NixOS";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true;
        config.cudaSupport = true;
      };
    in {
      devShells.${system}.default = pkgs.mkShell {
        packages = with pkgs; [
          git
          cmake
          gnumake
          gcc
          pkg-config
          cudaPackages.cudatoolkit
          cudaPackages.cuda_nvcc
          cudaPackages.cuda_cudart
          cudaPackages.cuda_cccl
          cudaPackages.libcublas
          cudaPackages.libcurand
          cudaPackages.libcusparse
          python3
          python3Packages.huggingface-hub
        ];

        shellHook = ''
          export CUDA_PATH=${pkgs.cudaPackages.cudatoolkit}
          export CUDA_HOME=${pkgs.cudaPackages.cudatoolkit}
          export CUDAToolkit_ROOT=${pkgs.cudaPackages.cudatoolkit}

          export LD_LIBRARY_PATH=/run/opengl-driver/lib:${pkgs.lib.makeLibraryPath [
            pkgs.cudaPackages.cudatoolkit
            pkgs.cudaPackages.cuda_cudart
            pkgs.cudaPackages.libcublas
            pkgs.cudaPackages.libcurand
            pkgs.cudaPackages.libcusparse
            pkgs.stdenv.cc.cc.lib
          ]}:$LD_LIBRARY_PATH

          echo "CUDA shell ready"
          nvcc --version || true
          nvidia-smi || true
        '';
      };
    };
}