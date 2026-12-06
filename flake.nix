{
  description = "Telegram bot backed by a local llama-server";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      packages = forAllSystems (
        pkgs:
        let
          python = pkgs.python313;
          sanyallm = python.pkgs.buildPythonApplication {
            pname = "sanyallm";
            version = "0.1.0";
            pyproject = true;
            src = ./.;
            build-system = [ python.pkgs.hatchling ];
            dependencies = with python.pkgs; [
              httpx
              python-telegram-bot
            ];
            nativeBuildInputs = [ pkgs.makeWrapper ];
            postFixup = ''
              wrapProgram $out/bin/sanyallm \
                --prefix PATH : ${pkgs.lib.makeBinPath [ pkgs.ffmpeg ]}
            '';
            doCheck = false;
            meta = {
              description = "Telegram bot backed by a local llama-server";
              mainProgram = "sanyallm";
            };
          };
        in
        {
          default = sanyallm;
          inherit sanyallm;
        }
      );

      devShells = forAllSystems (
        pkgs:
        let
          python = pkgs.python313.withPackages (
            ps: with ps; [
              httpx
              python-telegram-bot
              huggingface-hub
            ]
          );
        in
        {
          default = pkgs.mkShell {
            packages = [
              python
              pkgs.uv
              pkgs.ruff
              pkgs.ffmpeg
            ];
            shellHook = ''
              export PYTHONPATH="$PWD/src''${PYTHONPATH:+:$PYTHONPATH}"
            '';
          };
        }
      );

      apps = forAllSystems (pkgs: {
        default = {
          type = "app";
          program = "${self.packages.${pkgs.stdenv.hostPlatform.system}.default}/bin/sanyallm";
        };
      });
    };
}
