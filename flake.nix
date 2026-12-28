{
  description = "avkit's build tools";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-26.11";

  outputs = { nixpkgs, ... }:
    let
      system = "aarch64-darwin";
      pkgs = nixpkgs.legacyPackages.${system};
      # What the workspace needs beyond Rust and macOS: `vmaf` builds libvmaf from source.
      tools = pkgs.buildEnv {
        name = "avkit-tools";
        paths = with pkgs; [
          meson
          ninja
        ];
        pathsToLink = [ "/bin" ];
      };
    in
    {
      # Just the tools, for the scripts.
      packages.${system}.default = tools;

      # The same tools for work by hand: `nix develop`.
      devShells.${system}.default = pkgs.mkShellNoCC { packages = [ tools ]; };
    };
}
