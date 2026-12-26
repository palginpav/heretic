# SPDX-License-Identifier: AGPL-3.0-or-later

import json
import shlex
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class LauncherTests(unittest.TestCase):
    def setUp(self) -> None:
        cache_tmp = ROOT / ".cache" / "tmp"
        self.assertTrue(cache_tmp.resolve().is_relative_to(ROOT))
        cache_tmp.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=cache_tmp)
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.project = self.work / "project with spaces"
        self.project.mkdir()
        self.launcher = self.project / "run.sh"
        shutil.copy2(ROOT / "run.sh", self.launcher)
        for preset in ("spar", "spar-opt", "ara-fast", "ara-turbo", "ara-refine"):
            shutil.copy2(ROOT / f"config.{preset}.toml", self.project)
        self.caller = self.work / "caller"
        self.caller.mkdir()
        self.model = self.caller / "My Model"
        self.model.mkdir()
        self.adapter_log = self.work / "adapter.json"
        self.heretic_log = self.work / "heretic.json"

        self.tools = self.work / "bin"
        self.tools.mkdir()
        # Only known system utilities and a fake adapter are discoverable by PATH.
        for utility in ("bash", "dirname", "realpath", "mkdir", "cat"):
            (self.tools / utility).symlink_to(Path("/usr/bin") / utility)
        self.adapter = self.tools / "run-on-v100"
        self.heretic = self.project / ".venv" / "bin" / "heretic"
        self.heretic.parent.mkdir(parents=True)
        self.env = {
            "PATH": str(self.tools),
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "HERETIC_REQUIRE_V100": "0",
            "HERETIC_CONFIG_FILE": "custom config.toml",
            "CUDA_HOME": "/usr/local/cuda",
            "CUDA_PATH": "/usr/local/cuda",
            "TMPDIR": str(cache_tmp),
            "XDG_CACHE_HOME": str(ROOT / ".cache"),
            "IPYTHONDIR": str(ROOT / ".cache" / "ipython"),
            "TRITON_HOME": str(ROOT / ".cache" / "triton"),
            "CUDA_CACHE_PATH": str(ROOT / ".cache" / "cuda"),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        self.write_fake(
            self.adapter,
            f"""
import json, os, sys
from pathlib import Path
Path({str(self.adapter_log)!r}).write_text(json.dumps(sys.argv[1:]))
if os.environ.get("FAKE_ADAPTER_EXIT"):
    sys.exit(int(os.environ["FAKE_ADAPTER_EXIT"]))
# Simulate sudo filtering environment variables before executing the command.
for name in ("HERETIC_REQUIRE_V100", "TMPDIR", "HF_HOME", "CUDA_HOME", "PATH", "HERETIC_SPAR_MODE", "HERETIC_SPAR_OPT_MODE", "HERETIC_ARA_MODE"):
    os.environ.pop(name, None)
os.execv(sys.argv[1], sys.argv[1:])
""",
        )
        self.write_fake(
            self.heretic,
            f"""
import json, os, sys
from pathlib import Path
Path({str(self.heretic_log)!r}).write_text(json.dumps({{
    "argv": sys.argv[1:], "cwd": os.getcwd(), "env": dict(os.environ),
}}))
sys.exit(int(os.environ.get("FAKE_HERETIC_EXIT", "0")))
""",
        )

    def write_fake(self, path: Path, code: str) -> None:
        path.write_text("#!/usr/bin/python3\n" + code)
        path.chmod(0o755)

    def invoke(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(self.launcher), *args],
            cwd=self.caller,
            env=self.env,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )

    def read_invocation(self) -> dict:
        return json.loads(self.heretic_log.read_text())

    def assert_no_execution(self) -> None:
        self.assertFalse(self.adapter_log.exists())
        self.assertFalse(self.heretic_log.exists())

    def test_adapter_receives_exact_arguments_and_project_environment(self) -> None:
        result = self.invoke(
            "./My Model", "--batch-size", "1", "--save-directory", "with spaces"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        invocation = self.read_invocation()
        expected = [
            "--model",
            str(self.model),
            "--batch-size",
            "1",
            "--save-directory",
            "with spaces",
        ]
        self.assertEqual(invocation["argv"], expected)
        self.assertEqual(invocation["cwd"], str(self.project))
        adapter_args = json.loads(self.adapter_log.read_text())
        self.assertEqual(adapter_args[0], "/usr/bin/env")
        self.assertIn("HERETIC_REQUIRE_V100=1", adapter_args)
        self.assertEqual(
            adapter_args[-len(expected) - 1 :], [str(self.heretic), *expected]
        )
        environment = invocation["env"]
        self.assertEqual(environment["HERETIC_REQUIRE_V100"], "1")
        self.assertEqual(environment["HERETIC_CONFIG_FILE"], "custom config.toml")
        self.assertEqual(environment["CUDA_HOME"], "/usr")
        self.assertEqual(environment["CUDA_PATH"], "/usr")
        self.assertEqual(
            environment["PATH"].split(":")[:2], [str(self.heretic.parent), "/usr/bin"]
        )
        cache = self.project / ".cache"
        for variable, relative in {
            "XDG_CACHE_HOME": ".",
            "HF_HOME": "huggingface",
            "HF_HUB_CACHE": "huggingface/hub",
            "HF_DATASETS_CACHE": "huggingface/datasets",
            "TORCH_HOME": "torch",
            "TRITON_HOME": "triton",
            "CUDA_CACHE_PATH": "cuda",
            "IPYTHONDIR": "ipython",
            "TMPDIR": "tmp",
            "TMP": "tmp",
            "TEMP": "tmp",
        }.items():
            with self.subTest(variable=variable):
                self.assertEqual(environment[variable], str(cache / relative))
        self.assertTrue((cache / "tmp").is_dir())

    def test_target_forms_and_hugging_face_ids(self) -> None:
        for target in (
            ("--target", "org/model"),
            ("--target=org/model",),
            ("--model", "org/model"),
            ("--model=org/model",),
            ("org/model",),
        ):
            with self.subTest(target=target):
                result = self.invoke(*target, "--quantization", "bnb_4bit")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    self.read_invocation()["argv"],
                    ["--model", "org/model", "--quantization", "bnb_4bit"],
                )

    def test_quokka_kernel_default_is_scoped_and_overridable(self) -> None:
        self.assertEqual(self.invoke("./My Model").returncode, 0)
        self.assertNotIn("USE_HUB_KERNELS", self.read_invocation()["env"])
        (self.model / "modeling_quokka.py").touch()
        for target in ("./My Model", "Maincode/Matilda-Quokka-1-40B"):
            result = self.invoke("--target", target)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("USE_HUB_KERNELS=0", json.loads(self.adapter_log.read_text()))
            self.assertEqual(self.read_invocation()["env"]["USE_HUB_KERNELS"], "0")

        self.env["USE_HUB_KERNELS"] = "1"
        self.assertEqual(self.invoke("./My Model").returncode, 0)
        self.assertEqual(self.read_invocation()["env"]["USE_HUB_KERNELS"], "1")

    def test_quokka_trust_is_scoped_to_canonical_project_directory(self) -> None:
        trusted = self.project / "models" / "Matilda-Quokka-1-40B"
        trusted.mkdir(parents=True)
        alias = self.caller / "quokka alias"
        alias.symlink_to(trusted, target_is_directory=True)
        decoy = self.caller / trusted.name
        decoy.mkdir()
        self.env["HERETIC_TRUSTED_MODEL_PATH"] = str(decoy)

        for target in (str(trusted), "./quokka alias"):
            with self.subTest(target=target):
                result = self.invoke(target)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(
                    f"HERETIC_TRUSTED_MODEL_PATH={trusted}",
                    json.loads(self.adapter_log.read_text()),
                )
                self.assertEqual(
                    self.read_invocation()["env"]["HERETIC_TRUSTED_MODEL_PATH"],
                    str(trusted),
                )

        for target in (str(decoy), "./My Model", "Maincode/Matilda-Quokka-1-40B"):
            with self.subTest(target=target):
                result = self.invoke(target)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotIn(
                    "HERETIC_TRUSTED_MODEL_PATH", self.read_invocation()["env"]
                )

        trusted.rmdir()
        trusted.symlink_to(decoy, target_is_directory=True)
        result = self.invoke(str(trusted))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("HERETIC_TRUSTED_MODEL_PATH", self.read_invocation()["env"])

    def test_quokka_fast_defaults_and_cli_overrides(self) -> None:
        trusted = self.project / "models" / "Matilda-Quokka-1-40B"
        trusted.mkdir(parents=True)
        alias = self.caller / "quokka alias"
        alias.symlink_to(trusted, target_is_directory=True)
        self.env["USE_HUB_KERNELS"] = "1"

        result = self.invoke("--fast", "./quokka alias")
        self.assertEqual(result.returncode, 0, result.stderr)
        invocation = self.read_invocation()
        self.assertEqual(
            invocation["argv"],
            [
                "--model",
                str(trusted),
                "--batch-size",
                "8",
                "--response-prefix",
                "</think>\n\n",
            ],
        )
        self.assertEqual(invocation["env"]["HERETIC_QUOKKA_MODE"], "fast")
        self.assertEqual(invocation["env"]["HERETIC_TRUSTED_MODEL_PATH"], str(trusted))
        self.assertEqual(invocation["env"]["HERETIC_REQUIRE_V100"], "1")
        self.assertEqual(invocation["env"]["USE_HUB_KERNELS"], "0")

        for overrides in (
            ("--batch-size", "2", "--response-prefix", ""),
            ("--batch-size=0", "--response-prefix=Chosen prefix"),
        ):
            result = self.invoke(str(trusted), "--fast", *overrides)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                self.read_invocation()["argv"], ["--model", str(trusted), *overrides]
            )

    def test_quokka_benchmark_is_offline_and_guarded(self) -> None:
        trusted = self.project / "models" / "Matilda-Quokka-1-40B"
        trusted.mkdir(parents=True)
        self.env["HF_HUB_OFFLINE"] = "0"
        self.env["USE_HUB_KERNELS"] = "1"
        for mode in ("benchmark", "benchmark-long"):
            result = self.invoke(f"--{mode}", str(trusted))
            self.assertEqual(result.returncode, 0, result.stderr)
            invocation = self.read_invocation()
            self.assertEqual(
                invocation["argv"],
                ["--model", str(trusted), "--response-prefix", "</think>\n\n"],
            )
            for variable, value in {
                "HERETIC_QUOKKA_MODE": mode,
                "HERETIC_REQUIRE_V100": "1",
                "HERETIC_TRUSTED_MODEL_PATH": str(trusted),
                "USE_HUB_KERNELS": "0",
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
            }.items():
                self.assertEqual(invocation["env"][variable], value)

    def test_spar_config_is_explicit_and_scoped(self) -> None:
        for target in (("./My Model",), ("--target", "./My Model")):
            result = self.invoke("--spar", *target)
            self.assertEqual(result.returncode, 0, result.stderr)
            environment = self.read_invocation()["env"]
            config = f"HERETIC_CONFIG_FILE={self.project / 'config.spar.toml'}"
            self.assertIn(config, json.loads(self.adapter_log.read_text()))
            self.assertIn(
                "HERETIC_SPAR_MODE=1", json.loads(self.adapter_log.read_text())
            )
            self.assertEqual(
                environment["HERETIC_CONFIG_FILE"],
                str(self.project / "config.spar.toml"),
            )
            self.assertEqual(environment["HERETIC_SPAR_MODE"], "1")
            self.assertNotIn("HERETIC_TRUSTED_MODEL_PATH", environment)

        self.env["HERETIC_SPAR_MODE"] = "1"
        self.assertEqual(self.invoke("./My Model").returncode, 0)
        environment = self.read_invocation()["env"]
        self.assertEqual(environment["HERETIC_CONFIG_FILE"], "custom config.toml")
        self.assertNotIn("HERETIC_SPAR_MODE", environment)

    def test_accelerated_ara_modes_are_exclusive(self) -> None:
        for mode in ("--ara-fast", "--ara-turbo", "--ara-refine"):
            for other in ("--spar", "--benchmark", "--benchmark-long"):
                result = self.invoke(mode, other, "./My Model")
                self.assertNotEqual(result.returncode, 0)
                self.assert_no_execution()
        for left, right in (
            ("--ara-fast", "--ara-turbo"),
            ("--ara-fast", "--ara-refine"),
            ("--ara-turbo", "--ara-refine"),
        ):
            self.assertNotEqual(self.invoke(left, right, "./My Model").returncode, 0)
        self.assert_no_execution()

    def test_spar_opt_composes_with_fast_and_scopes_its_preset(self) -> None:
        trusted = self.project / "models" / "Matilda-Quokka-1-40B"
        trusted.mkdir(parents=True)
        self.env["HERETIC_SPAR_OPT_MODE"] = "stale"
        options = ["--batch-size", "32", "--n-trials", "100", "--response-prefix", ""]
        result = self.invoke(
            "--dry-run", "--spar-opt", "--fast", str(trusted), *options
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_no_execution()
        command = shlex.split(result.stdout.splitlines()[1])
        self.assertIn("HERETIC_SPAR_OPT_MODE=1", command)
        self.assertIn(
            f"HERETIC_CONFIG_FILE={self.project / 'config.spar-opt.toml'}", command
        )
        result = self.invoke("--spar-opt", "--fast", str(trusted), *options)
        self.assertEqual(result.returncode, 0, result.stderr)
        run = self.read_invocation()
        self.assertEqual(run["argv"], ["--model", str(trusted), *options])
        self.assertEqual(run["env"]["HERETIC_SPAR_OPT_MODE"], "1")
        self.assertEqual(run["env"]["HERETIC_QUOKKA_MODE"], "fast")
        self.assertEqual(run["env"]["HERETIC_TRUSTED_MODEL_PATH"], str(trusted))
        self.assertEqual(run["env"]["HERETIC_REQUIRE_V100"], "1")
        self.assertEqual(run["env"]["USE_HUB_KERNELS"], "0")
        self.assertEqual(
            run["env"]["HERETIC_CONFIG_FILE"],
            str(self.project / "config.spar-opt.toml"),
        )
        result = self.invoke("--spar-opt", str(trusted))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("HERETIC_QUOKKA_MODE", self.read_invocation()["env"])
        self.assertEqual(self.read_invocation()["argv"], ["--model", str(trusted)])
        self.assertEqual(self.invoke("--spar", str(trusted)).returncode, 0)
        self.assertNotIn("HERETIC_SPAR_OPT_MODE", self.read_invocation()["env"])
        self.assertEqual(self.read_invocation()["env"]["HERETIC_SPAR_MODE"], "1")
        self.assertEqual(self.invoke(str(trusted)).returncode, 0)
        self.assertNotIn("HERETIC_SPAR_OPT_MODE", self.read_invocation()["env"])
        self.assertEqual(
            self.read_invocation()["env"]["HERETIC_CONFIG_FILE"], "custom config.toml"
        )

    def test_spar_opt_conflicts_with_other_modifier_and_benchmark_modes(self) -> None:
        for mode in (
            "--spar",
            "--ara-fast",
            "--ara-turbo",
            "--ara-refine",
            "--benchmark",
            "--benchmark-long",
        ):
            for first, second in (("--spar-opt", mode), (mode, "--spar-opt")):
                with self.subTest(first=first, second=second):
                    result = self.invoke(first, "./My Model", second)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn("--spar-opt", result.stderr)
                    self.assert_no_execution()

    def test_accelerated_ara_scopes_quokka_and_preserves_overrides(self) -> None:
        trusted = self.project / "models" / "Matilda-Quokka-1-40B"
        trusted.mkdir(parents=True)
        for mode in ("fast", "turbo", "refine"):
            option = f"--ara-{mode}"
            result = self.invoke(option, "--target", str(trusted))
            self.assertEqual(result.returncode, 0, result.stderr)
            run = self.read_invocation()
            self.assertEqual(run["env"]["HERETIC_ARA_MODE"], mode)
            self.assertEqual(run["env"]["HERETIC_REQUIRE_V100"], "1")
            self.assertEqual(run["env"]["HERETIC_QUOKKA_MODE"], "fast")
            self.assertEqual(run["env"]["HERETIC_TRUSTED_MODEL_PATH"], str(trusted))
            self.assertEqual(
                run["env"]["HERETIC_CONFIG_FILE"],
                str(self.project / f"config.ara-{mode}.toml"),
            )
            self.assertEqual(
                run["argv"][2:],
                ["--batch-size", "32", "--response-prefix", "</think>\n\n"],
            )
            options = [
                "--batch-size=0",
                "--response-prefix",
                "custom",
                "--n-trials",
                "5",
            ]
            result = self.invoke("--fast", option, str(trusted), *options)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(self.read_invocation()["argv"][2:], options)
            result = self.invoke(option, "./My Model")
            self.assertEqual(result.returncode, 0, result.stderr)
            run = self.read_invocation()
            self.assertNotIn("HERETIC_QUOKKA_MODE", run["env"])
            self.assertNotIn("HERETIC_TRUSTED_MODEL_PATH", run["env"])
            self.assertEqual(run["argv"], ["--model", str(self.model)])

    def test_refine_source_and_parents_are_forwarded(self) -> None:
        trusted = self.project / "models" / "Matilda-Quokka-1-40B"
        trusted.mkdir(parents=True)
        opts = [
            "--ara-refine-source",
            "journal with spaces.jsonl",
            "--ara-refine-parents",
            "[50,81,100]",
        ]
        result = self.invoke("--ara-refine", str(trusted), *opts)
        self.assertEqual(result.returncode, 0, result.stderr)
        args = self.read_invocation()["argv"]
        self.assertEqual(args[2 : 2 + len(opts)], opts)
        self.assertIn(
            "HERETIC_ARA_MODE=refine", json.loads(self.adapter_log.read_text())
        )

    def test_nemo_native_modes_and_config_forwarding(self) -> None:
        native = self.project / "models" / "NemoChonk-Nano-95B-A7B-Preview"
        native.mkdir(parents=True)
        for name in (
            "params.json",
            "tekken.json",
            "consolidated.safetensors.index.json",
            "LICENSE.md",
        ):
            (native / name).touch()
        del self.env["HERETIC_CONFIG_FILE"]
        result = self.invoke("--dry-run", str(native), "--model-action", "exit")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("HERETIC_NEMO=1", result.stdout)
        self.assertNotIn("HERETIC_QUOKKA_MODE", result.stdout)
        self.assert_no_execution()
        result = self.invoke("--ara-refine", str(native))
        self.assertEqual(result.returncode, 0, result.stderr)
        env = self.read_invocation()["env"]
        self.assertEqual(env["HERETIC_NEMO"], "1")
        self.assertEqual(env["HERETIC_ARA_MODE"], "refine")
        self.assertEqual(
            env["HERETIC_CONFIG_FILE"], str(self.project / "config.ara-refine.toml")
        )
        custom = self.project / "custom config.toml"
        custom.touch()
        self.env["HERETIC_CONFIG_FILE"] = custom.name
        local = self.project / "alternate"
        native.rename(local)
        result = self.invoke("--nemo", str(local))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.read_invocation()["env"]["HERETIC_CONFIG_FILE"], str(custom)
        )
        self.env["HERETIC_NEMO"] = "1"
        self.assertEqual(self.invoke("owner/other").returncode, 0)
        self.assertNotIn("HERETIC_NEMO", self.read_invocation()["env"])

    def test_nemo_rejects_non_native_and_incompatible_modes(self) -> None:
        for target in ("owner/other", str(self.model)):
            self.assertEqual(self.invoke("--nemo", target).returncode, 2)
        for name in (
            "params.json",
            "tekken.json",
            "consolidated.safetensors.index.json",
            "LICENSE.md",
        ):
            (self.model / name).touch()
        for flag in (
            "--fast",
            "--ara-fast",
            "--ara-turbo",
            "--benchmark",
            "--benchmark-long",
            "--spar",
            "--spar-opt",
        ):
            with self.subTest(flag=flag):
                result = self.invoke("--nemo", flag, str(self.model))
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("classic ARA", result.stderr)
        self.assert_no_execution()

    def test_accelerated_ara_marker_is_invocation_local(self) -> None:
        self.env["HERETIC_ARA_MODE"] = "turbo"
        result = self.invoke("--dry-run", "--ara-fast", "./My Model")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("HERETIC_ARA_MODE=fast", result.stdout)
        self.assertNotIn("HERETIC_ARA_MODE=turbo", result.stdout)
        self.assert_no_execution()
        result = self.invoke("./My Model")
        self.assertEqual(result.returncode, 0, result.stderr)
        environment = self.read_invocation()["env"]
        self.assertNotIn("HERETIC_ARA_MODE", environment)
        self.assertEqual(environment["HERETIC_CONFIG_FILE"], "custom config.toml")

    def test_spar_and_fast_compose_and_benchmarks_fail(self) -> None:
        trusted = self.project / "models" / "Matilda-Quokka-1-40B"
        trusted.mkdir(parents=True)
        for profile in ("--benchmark", "--benchmark-long"):
            for args in (("--spar", profile), (profile, "--spar")):
                result = self.invoke(*args, str(trusted))
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("--spar cannot be combined", result.stderr)
                self.assert_no_execution()

        result = self.invoke("--fast", str(trusted), "--spar", "--batch-size", "32")
        self.assertEqual(result.returncode, 0, result.stderr)
        invocation = self.read_invocation()
        self.assertEqual(invocation["env"]["HERETIC_QUOKKA_MODE"], "fast")
        self.assertEqual(invocation["env"]["HERETIC_SPAR_MODE"], "1")
        self.assertEqual(invocation["env"]["HERETIC_TRUSTED_MODEL_PATH"], str(trusted))
        self.assertEqual(invocation["env"]["USE_HUB_KERNELS"], "0")
        self.assertEqual(
            invocation["argv"],
            [
                "--model",
                str(trusted),
                "--batch-size",
                "32",
                "--response-prefix",
                "</think>\n\n",
            ],
        )

    def test_quokka_profiles_fail_for_untrusted_models_or_conflicting_flags(
        self,
    ) -> None:
        trusted = self.project / "models" / "Matilda-Quokka-1-40B"
        trusted.mkdir(parents=True)
        decoy = self.caller / trusted.name
        decoy.mkdir()
        for flag in ("--fast", "--benchmark", "--benchmark-long"):
            for target in (str(decoy), "./My Model", "Maincode/Matilda-Quokka-1-40B"):
                result = self.invoke(flag, target)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("requires the canonical local model", result.stderr)
                self.assert_no_execution()

        for first, second in (
            ("--fast", "--benchmark"),
            ("--fast", "--benchmark-long"),
            ("--benchmark", "--benchmark-long"),
        ):
            result = self.invoke(first, str(trusted), second)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("mutually exclusive", result.stderr)
            self.assert_no_execution()

        trusted.rmdir()
        trusted.symlink_to(decoy, target_is_directory=True)
        self.assertEqual(self.invoke("--fast", str(trusted)).returncode, 2)
        self.assert_no_execution()

    def test_quokka_profile_is_not_inherited_and_dry_run_does_not_execute(self) -> None:
        trusted = self.project / "models" / "Matilda-Quokka-1-40B"
        trusted.mkdir(parents=True)
        self.env["HERETIC_QUOKKA_MODE"] = "fast"
        result = self.invoke("--dry-run", "--fast", str(trusted))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("HERETIC_QUOKKA_MODE=fast", result.stdout)
        self.assertIn("--batch-size 8", result.stdout)
        self.assert_no_execution()

        for target in (str(trusted), "./My Model"):
            result = self.invoke(target)
            self.assertEqual(result.returncode, 0, result.stderr)
            invocation = self.read_invocation()
            self.assertNotIn("HERETIC_QUOKKA_MODE", invocation["env"])
            self.assertEqual(
                invocation["argv"],
                ["--model", str(trusted if target == str(trusted) else self.model)],
            )

    def test_help_runs_locally_with_no_adapter(self) -> None:
        self.adapter.unlink()
        result = self.invoke("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--dry-run", result.stdout)
        self.assertIn("--benchmark-long", result.stdout)
        self.assertIn("batch size 8", result.stdout)
        self.assertFalse(self.adapter_log.exists())
        self.assertEqual(self.read_invocation()["argv"], ["--help"])

    def test_dry_run_does_not_execute_adapter_or_heretic(self) -> None:
        result = self.invoke("--dry-run", "./My Model", "--batch-size", "1")
        self.assertEqual(result.returncode, 0, result.stderr)
        cwd, command = result.stdout.splitlines()
        self.assertEqual(shlex.split(cwd), ["cd", str(self.project)])
        arguments = shlex.split(command)
        self.assertEqual(arguments[0], str(self.adapter))
        self.assertIn("HERETIC_REQUIRE_V100=1", arguments)
        self.assertEqual(
            arguments[-5:],
            [str(self.heretic), "--model", str(self.model), "--batch-size", "1"],
        )
        self.assert_no_execution()

    def test_adapter_can_be_discovered_on_caller_relative_path(self) -> None:
        self.env["PATH"] = "../bin"
        result = self.invoke("--target", "./My Model")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.read_invocation()["argv"], ["--model", str(self.model)])
        self.assertTrue(self.adapter_log.exists())

    def test_missing_adapter_has_no_fallback(self) -> None:
        self.adapter.unlink()
        result = self.invoke("org/model")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("run-on-v100", result.stderr)
        self.assertIn("PATH", result.stderr)
        self.assert_no_execution()

    def test_invalid_targets_are_rejected(self) -> None:
        for args in (
            (),
            ("--batch-size", "1"),
            ("--target",),
            ("--target=",),
            ("./missing",),
            ("org/model", "--target", "other/model"),
            ("--target", "org/model", "--model=other/model"),
            ("org/model", "other/model"),
        ):
            with self.subTest(args=args):
                result = self.invoke(*args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("model", result.stderr.lower())
                self.assert_no_execution()

    def test_propagates_adapter_failure_without_fallback(self) -> None:
        self.env["FAKE_ADAPTER_EXIT"] = "29"
        result = self.invoke("org/model")
        self.assertEqual(result.returncode, 29)
        self.assertTrue(self.adapter_log.exists())
        self.assertFalse(self.heretic_log.exists())

    def test_propagates_heretic_exit_status(self) -> None:
        self.env["FAKE_HERETIC_EXIT"] = "37"
        result = self.invoke("org/model")
        self.assertEqual(result.returncode, 37)
        self.assertTrue(self.adapter_log.exists())
        self.assertTrue(self.heretic_log.exists())


if __name__ == "__main__":
    unittest.main()
