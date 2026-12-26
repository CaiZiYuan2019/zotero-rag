from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tomllib
import unittest
from unittest.mock import patch

from tests._support import workspace_tmpdir
from zoterorag import __version__
from zoterorag.cli import build_parser, main, _resolve_env_path


def run_main(argv: list[str]) -> tuple[int, dict[str, object] | list[object] | str]:
    """Run the CLI main with captured JSON stdout."""

    out = io.StringIO()
    with redirect_stdout(out):
        rc = main(argv)
    raw = out.getvalue()
    try:
        return rc, json.loads(raw)
    except json.JSONDecodeError:
        return rc, raw


def write_config(tmpdir: Path) -> Path:
    config_path = tmpdir / "config.toml"
    config_path.write_text(
        f"""
[paths]
zotero_db = "{(tmpdir / 'zotero.sqlite').as_posix()}"
zotero_storage = "{(tmpdir / 'storage').as_posix()}"
data_dir = "{(tmpdir / 'data').as_posix()}"

[server]
require_api_token = true

[[embedding_profiles]]
name = "stub_text"
provider = "stub"
model = "stub"
dimension = 8
modality = "text"
backend = "sqlite-local"
enabled = true
default_for_text = true
default_for_multimodal = false

[[embedding_profiles]]
name = "stub_mm"
provider = "stub"
model = "stub-mm"
dimension = 8
modality = "multimodal"
backend = "sqlite-local"
enabled = true
default_for_text = false
default_for_multimodal = true
""",
        encoding="utf-8",
    )
    return config_path


class CliParserTests(unittest.TestCase):
    def test_version_matches_distribution_without_config(self) -> None:
        project = Path(__file__).resolve().parents[1] / "pyproject.toml"
        version = tomllib.loads(project.read_text(encoding="utf-8"))["project"]["version"]
        self.assertEqual(version, __version__)
        output = io.StringIO()
        with redirect_stdout(output), self.assertRaises(SystemExit) as exit_info:
            main(["--config", "missing.toml", "--version"])
        self.assertEqual(0, exit_info.exception.code)
        self.assertEqual(f"zoterorag {version}", output.getvalue().strip())

    def test_api_preflight_and_handoff_never_open_a_second_ledger(self) -> None:
        with workspace_tmpdir("cli-api-") as root:
            config = write_config(root)
            args = ["--config", str(config), "serve"]
            with patch("zoterorag.cli.serve_api") as serve:
                self.assertEqual(run_main([*args, "--check"])[0], 0)
                serve.assert_not_called()
                self.assertEqual(run_main(args)[0], 0)
                serve.assert_called_once_with(str(config), host=None, port=None)
            self.assertFalse((root / "data").exists())

    def test_build_parser_exposes_high_risk_commands(self) -> None:
        parser = build_parser()
        commands = {action.dest: action.choices for action in parser._actions if hasattr(action, "choices")}
        sub = commands.get("command", {})
        self.assertIn("ingest", sub)
        self.assertIn("search-vector", sub)
        self.assertIn("search", sub)
        self.assertIn("search-mm", sub)
        self.assertIn("reembed", sub)
        self.assertIn("extract", sub)
        self.assertIn("backup", sub)


class CliEnvPathValidationTests(unittest.TestCase):
    def test_resolves_relative_dotenv_inside_project_root(self) -> None:
        with workspace_tmpdir("cli-env-valid-") as tmpdir:
            env_file = tmpdir / ".env"
            env_file.write_text("X=1", encoding="utf-8")
            resolved = _resolve_env_path(".env", tmpdir)
            self.assertEqual(env_file.resolve(), resolved)

    def test_rejects_dotdot_in_env_path(self) -> None:
        with workspace_tmpdir("cli-env-dotdot-") as tmpdir:
            with self.assertRaises(ValueError) as ctx:
                _resolve_env_path("../secret.env", tmpdir)
            self.assertIn("..", str(ctx.exception))

    def test_rejects_path_outside_project_root(self) -> None:
        with workspace_tmpdir("cli-env-outside-") as tmpdir:
            outside = tmpdir.parent / "secret.env"
            outside.write_text("X=1", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                _resolve_env_path(str(outside), tmpdir)
            self.assertIn("inside project root", str(ctx.exception))

    def test_rejects_nonexistent_env_file(self) -> None:
        with workspace_tmpdir("cli-env-missing-") as tmpdir:
            with self.assertRaises(FileNotFoundError) as ctx:
                _resolve_env_path(".env", tmpdir)
            self.assertIn(".env", str(ctx.exception))

    def test_rejects_non_env_filename(self) -> None:
        with workspace_tmpdir("cli-env-basename-") as tmpdir:
            bad = tmpdir / "config.toml"
            bad.write_text("x", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                _resolve_env_path("config.toml", tmpdir)
            self.assertIn(".env", str(ctx.exception))

    def test_accepts_dotenv_suffix(self) -> None:
        with workspace_tmpdir("cli-env-suffix-") as tmpdir:
            env_file = tmpdir / ".env.prod"
            env_file.write_text("X=1", encoding="utf-8")
            resolved = _resolve_env_path(".env.prod", tmpdir)
            self.assertEqual(env_file.resolve(), resolved)

    def test_main_rejects_arbitrary_env_path(self) -> None:
        with workspace_tmpdir("cli-env-main-") as tmpdir:
            config_path = write_config(tmpdir)
            bad = tmpdir / "secret.env"
            bad.write_text("X=1", encoding="utf-8")
            outside = tmpdir.parent / "outside.env"
            outside.write_text("X=1", encoding="utf-8")

            rc, data = run_main(["--config", str(config_path), "providers", "status", "--env", str(outside)])
            self.assertEqual(1, rc)
            self.assertFalse(data["ok"])


class CliMainTests(unittest.TestCase):
    def test_init_state_creates_runtime(self) -> None:
        with workspace_tmpdir("cli-init-") as tmpdir:
            config_path = write_config(tmpdir)
            rc, data = run_main(["--config", str(config_path), "init-state"])
            self.assertEqual(0, rc)
            self.assertTrue(data["ok"])
            self.assertIn("state", data)
            self.assertIn("runtime", data)

    def test_status_reports_state_and_runtime(self) -> None:
        with workspace_tmpdir("cli-status-") as tmpdir:
            config_path = write_config(tmpdir)
            rc, data = run_main(["--config", str(config_path), "status"])
            self.assertEqual(0, rc)
            self.assertIn("state", data)
            self.assertIn("progress", data)
            self.assertIn("runtime", data)

    def test_models_list_and_activate(self) -> None:
        with workspace_tmpdir("cli-models-") as tmpdir:
            config_path = write_config(tmpdir)
            rc, data = run_main(["--config", str(config_path), "models", "list"])
            self.assertEqual(0, rc)
            self.assertIn("models", data)

            rc2, data2 = run_main(
                ["--config", str(config_path), "models", "activate", "--profile", "stub_mm", "--mode", "multimodal"]
            )
            self.assertEqual(0, rc2)
            self.assertIn("stub_mm", [m["name"] for m in data2["models"]])

    def test_vectors_list_and_verify(self) -> None:
        with workspace_tmpdir("cli-vectors-") as tmpdir:
            config_path = write_config(tmpdir)
            rc, data = run_main(["--config", str(config_path), "vectors", "list"])
            self.assertEqual(0, rc)
            self.assertIn("indexes", data)

            rc2, data2 = run_main(["--config", str(config_path), "vectors", "verify", "--profile", "stub_text"])
            self.assertEqual(1, rc2)
            self.assertFalse(data2["ok"])

    def test_ingest_start_plan_only(self) -> None:
        with workspace_tmpdir("cli-ingest-") as tmpdir:
            config_path = write_config(tmpdir)
            rc, data = run_main(["--config", str(config_path), "ingest", "start"])
            self.assertEqual(0, rc)
            self.assertEqual("planned", data["job"]["status"])
            self.assertIn("plan", data)

    def test_ingest_resume_execute_wires_dependencies(self) -> None:
        """M7: `ingest resume --execute` passes execute=True and the execution
        dependencies through to resume_ingest_job."""
        with workspace_tmpdir("cli-resume-exec-") as tmpdir:
            config_path = write_config(tmpdir)
            (tmpdir / ".env").write_text("DEEPSEEK_KEY=dummy\n", encoding="utf-8")
            with patch(
                "zoterorag.cli.resume_ingest_job",
                return_value={"job": {"job_id": "JOB1", "status": "completed"}},
            ) as mock_resume:
                rc, _ = run_main(
                    ["--config", str(config_path), "ingest", "resume", "JOB1", "--execute"]
                )
            self.assertEqual(0, rc)
            kwargs = mock_resume.call_args.kwargs
            self.assertEqual("JOB1", kwargs["job_id"])
            self.assertTrue(kwargs["execute"])
            self.assertEqual("deepseek", kwargs["extract_manager"].provider.name)
            self.assertIn("extract_cache_dir", kwargs)
            self.assertIn("vector_store_dir", kwargs)
            self.assertEqual((tmpdir / ".env").resolve(), kwargs["embedding_env_path"])

    def test_ingest_resume_without_execute_stays_plan_only(self) -> None:
        with workspace_tmpdir("cli-resume-plan-") as tmpdir:
            config_path = write_config(tmpdir)
            with patch(
                "zoterorag.cli.resume_ingest_job",
                return_value={"job": {"job_id": "JOB1", "status": "planned"}},
            ) as mock_resume:
                rc, _ = run_main(["--config", str(config_path), "ingest", "resume", "JOB1"])
            self.assertEqual(0, rc)
            self.assertFalse(mock_resume.call_args.kwargs["execute"])
            self.assertNotIn("extract_manager", mock_resume.call_args.kwargs)

    def test_reembed_plan_only(self) -> None:
        with workspace_tmpdir("cli-reembed-") as tmpdir:
            config_path = write_config(tmpdir)
            rc, data = run_main(
                ["--config", str(config_path), "reembed", "--profile", "stub_text", "--from-normalized", "--plan-only"]
            )
            self.assertEqual(0, rc)
            self.assertEqual("stub_text", data["profile_name"])
            self.assertIn("documents", data)

    def test_normalize_markdown_creates_artifact(self) -> None:
        with workspace_tmpdir("cli-normalize-") as tmpdir:
            config_path = write_config(tmpdir)
            source_dir = tmpdir / "mineru"
            images_dir = source_dir / "images"
            images_dir.mkdir(parents=True)
            (images_dir / "fig.png").write_bytes(b"fake-image")
            markdown = source_dir / "full.md"
            markdown.write_text("# Paper\n\n![Figure](images/fig.png)\n", encoding="utf-8")

            rc, data = run_main(
                [
                    "--config",
                    str(config_path),
                    "normalize",
                    "markdown",
                    "--markdown",
                    str(markdown),
                    "--document-id",
                    "DOC1",
                ]
            )
            self.assertEqual(0, rc)
            self.assertIn("chunk_count", data)
            self.assertGreater(data["chunk_count"], 0)

    def test_extract_dry_run_with_invalid_options_json_fails_cleanly(self) -> None:
        with workspace_tmpdir("cli-extract-") as tmpdir:
            config_path = write_config(tmpdir)
            pdf = tmpdir / "paper.pdf"
            pdf.write_bytes(b"%PDF-1.4 fake")
            rc, data = run_main(
                [
                    "--config",
                    str(config_path),
                    "extract",
                    "dry-run",
                    "--pdf",
                    str(pdf),
                    "--options-json",
                    "not valid json",
                ]
            )
            self.assertEqual(1, rc)
            self.assertFalse(data["ok"])
            self.assertIn("invalid --options-json", data["error"])

    def test_embedding_commands_use_profile_and_project_env(self) -> None:
        with workspace_tmpdir("cli-qwen-") as root:
            config_dir = root / "config"
            config_dir.mkdir()
            (root / "pyproject.toml").touch()
            config = write_config(config_dir)
            config.write_text(config.read_text(encoding="utf-8").replace('provider = "stub"', 'provider = "dashscope"')
                              .replace('name = "stub_', 'name = "qwen_'), encoding="utf-8")
            env_path = root / ".env"
            env_path.touch()
            args = ["--config", str(config)]
            with (patch("zoterorag.cli.build_qwen_embedding_provider") as build,
                  patch("zoterorag.cli.search_vector_index", return_value=[]) as search,
                  patch("zoterorag.cli.index_normalized_document") as index):
                index.return_value.to_dict.return_value = {}
                for command, profile, call in (
                    (["search-vector", "text"], "qwen_text", search),
                    (["search-mm", "image"], "qwen_mm", search),
                    (["embed", "index-normalized", "--profile", "qwen_text", "--document-id", "DOC"], "qwen_text", index),
                ):
                    with self.subTest(command=command):
                        rc, data = run_main(args + command)
                        self.assertEqual(0, rc, data)
                        self.assertEqual(profile, build.call_args.args[0]["name"])
                        self.assertEqual(env_path, build.call_args.args[1])
                        self.assertIs(build.return_value, call.call_args.kwargs["provider"])
                env_path.unlink()
                for command, call in ((["search", "text"], search),
                                      (["embed", "index-normalized", "--profile", "qwen_text", "--document-id", "DOC"], index)):
                    rc, data = run_main(args + command + ["--embedding-provider", "stub"])
                    self.assertEqual(0, rc, data)
                    self.assertEqual("stub", call.call_args.kwargs["provider"].name)
                rc, data = run_main(args + ["search", "test"])
                self.assertEqual(1, rc)
                self.assertIn("env file not found", data["error"])

    def test_reembed_execution_passes_custom_env(self) -> None:
        with workspace_tmpdir("cli-qwen-reembed-") as root:
            config = write_config(root)
            config.write_text(config.read_text(encoding="utf-8").replace('provider = "stub"', 'provider = "dashscope"'),
                              encoding="utf-8")
            env_path = root / ".env.test"
            env_path.touch()
            with patch("zoterorag.cli.start_reembed_job", return_value={}) as start:
                rc, data = run_main(["--config", str(config), "reembed", "--profile", "stub_text", "--from-normalized",
                                     "--execute", "--env", env_path.name])
                self.assertEqual(0, rc, data)
                self.assertEqual(env_path, start.call_args.kwargs["embedding_env_path"])

    def test_search_alias_recognized_and_defaults_to_text(self) -> None:
        with workspace_tmpdir("cli-search-") as tmpdir:
            config_path = write_config(tmpdir)
            # Empty vector index is fine; the command should parse and execute.
            rc, data = run_main(
                ["--config", str(config_path), "search", "test query", "--embedding-provider", "stub"]
            )
            self.assertEqual(0, rc)
            self.assertIn("results", data)

    def test_search_mm_defaults_to_multimodal(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["search-mm", "test query"])
        self.assertEqual("multimodal", args.mode)
        self.assertEqual("manual", args.consumer)
        self.assertEqual("file_ref", args.image_return)


if __name__ == "__main__":
    unittest.main()
