"""Unit tests for minillama.models (Ollama takeover, naming, rm isolation).

Assumptions
- models.takeover_ollama(store=..., progress=...) scans every host folder under
  manifests/, hard-links (os.link) into config.models_dir() as <name>.gguf, and
  returns {'store','found','models':[{name,mode,error,mmproj}],'ok'}.
  found == 0 is never ok.
- _ollama_name: registry.ollama.ai/library/<name>/<tag> -> <name>-<tag>;
  hf.co/<user>/<repo>/<tag> -> hf.co-<user>-<repo>-<tag> (see models.slug).
- Projector layers become <name>.mmproj.gguf. Blobs whose first 4 bytes are not
  GGUF are skipped. Source files are never deleted or moved.
- models.rm(name) only moves MiniLlama's own files under models_dir(); it never
  touches the Ollama store. (CLI confirmation / --trash behaviour is in
  test_unit_cli_rm.py.)
- models.parse_repo_spec / resolve accept Ollama-style hf.co/<user>/<repo>:<quant>.
- Unit tests use temp dirs only; no real %LOCALAPPDATA%\\MiniLlama, no GPUs.
"""
from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import helpers
from helpers import IsolatedTestCase, write_gguf, write_ollama_model


class TakeoverTests(IsolatedTestCase):
    def _takeover(self, store=None):
        from minillama import models
        return models.takeover_ollama(store=store or self.ollama_models)

    def test_slug_hf_co_and_colon_tag(self):
        from minillama import models
        self.assertEqual(
            models.slug("hf.co/Abiray/Inkling-2-Mini-Uncensored-GGUF:Q8_0"),
            "hf.co-Abiray-Inkling-2-Mini-Uncensored-GGUF-Q8_0",
        )
        self.assertEqual(models.slug("llama3:latest"), "llama3-latest")

    def test_parse_repo_spec_accepts_hf_co_prefix(self):
        from minillama import models
        repo, quant = models.parse_repo_spec("hf.co/LiquidAI/LFM3-VL-2B-GGUF:Q8_0")
        self.assertEqual(repo, "LiquidAI/LFM3-VL-2B-GGUF")
        self.assertEqual(quant, "Q8_0")
        repo2, quant2 = models.parse_repo_spec("Abiray/Inkling-2-Mini-Uncensored-GGUF:Q8_0")
        self.assertEqual(repo2, "Abiray/Inkling-2-Mini-Uncensored-GGUF")
        self.assertEqual(quant2, "Q8_0")

    def test_takeover_scans_every_host_folder_under_manifests(self):
        write_ollama_model(
            self.ollama_models,
            ("registry.ollama.ai", "library", "llama3", "latest"),
        )
        write_ollama_model(
            self.ollama_models,
            ("hf.co", "Abiray", "Inkling-2-Mini-Uncensored-GGUF", "Q8_0"),
        )
        # decoys that must be ignored
        (self.ollama_models / "manifests" / "not_a_host.txt").write_text("nope", encoding="utf-8")
        (self.ollama_models / "manifests" / "registry.ollama.ai" / "readme.txt").write_text("x", encoding="utf-8")
        res = self._takeover()
        names = sorted(m["name"] for m in res["models"])
        self.assertEqual(res["found"], 2)
        self.assertIn("llama3-latest", names)
        self.assertIn("hf.co-Abiray-Inkling-2-Mini-Uncensored-GGUF-Q8_0", names)

    def test_takeover_creates_hard_link_named_name_dash_tag(self):
        src = write_ollama_model(
            self.ollama_models,
            ("registry.ollama.ai", "library", "llama3", "latest"),
        )
        res = self._takeover()
        self.assertTrue(res["ok"])
        dest = self.models_dir / "llama3-latest.gguf"
        self.assertTrue(dest.is_file())
        self.assertTrue(os.path.samefile(src["blob"], dest))
        self.assertGreaterEqual(dest.stat().st_nlink, 2)
        self.assertEqual(res["models"][0]["mode"], "link")

    def test_takeover_hf_co_name_includes_host_user_repo_tag(self):
        write_ollama_model(
            self.ollama_models,
            ("hf.co", "Abiray", "Inkling-2-Mini-Uncensored-GGUF", "Q8_0"),
        )
        res = self._takeover()
        self.assertEqual(res["models"][0]["name"], "hf.co-Abiray-Inkling-2-Mini-Uncensored-GGUF-Q8_0")
        self.assertTrue((self.models_dir / "hf.co-Abiray-Inkling-2-Mini-Uncensored-GGUF-Q8_0.gguf").is_file())

    def test_takeover_links_mmproj_from_projector_layer(self):
        write_ollama_model(
            self.ollama_models,
            ("hf.co", "Abiray", "Inkling-2-Mini-Uncensored-GGUF", "Q8_0"),
            mmproj=True,
        )
        res = self._takeover()
        self.assertTrue(res["models"][0]["mmproj"])
        self.assertTrue((self.models_dir / "hf.co-Abiray-Inkling-2-Mini-Uncensored-GGUF-Q8_0.mmproj.gguf").is_file())

    def test_takeover_skips_blobs_without_gguf_magic(self):
        write_ollama_model(
            self.ollama_models,
            ("registry.ollama.ai", "library", "notgguf", "latest"),
            gguf=False,
        )
        write_ollama_model(
            self.ollama_models,
            ("registry.ollama.ai", "library", "okmodel", "q4"),
            gguf=True,
        )
        res = self._takeover()
        names = [m["name"] for m in res["models"]]
        self.assertEqual(res["found"], 1)
        self.assertEqual(names, ["okmodel-q4"])
        self.assertFalse((self.models_dir / "notgguf-latest.gguf").exists())

    def test_takeover_zero_models_is_never_ok(self):
        res = self._takeover()
        self.assertEqual(res["found"], 0)
        self.assertFalse(res["ok"])
        self.assertEqual(res["models"], [])

    def test_takeover_does_not_delete_or_move_ollama_files(self):
        src = write_ollama_model(
            self.ollama_models,
            ("registry.ollama.ai", "library", "llama3", "latest"),
            mmproj=True,
        )
        blob_bytes = src["blob"].read_bytes()
        self._takeover()
        self.assertTrue(src["blob"].is_file())
        self.assertTrue(src["manifest"].is_file())
        self.assertTrue(src["proj"].is_file())
        self.assertEqual(src["blob"].read_bytes(), blob_bytes)

    def test_takeover_copies_when_hard_link_is_not_possible(self):
        write_ollama_model(
            self.ollama_models,
            ("registry.ollama.ai", "library", "llama3", "latest"),
        )
        with mock.patch("os.link", side_effect=OSError(18, "cross-device link")):
            res = self._takeover()
        self.assertEqual(res["models"][0]["mode"], "copy")
        dest = self.models_dir / "llama3-latest.gguf"
        self.assertTrue(dest.is_file())
        self.assertTrue(dest.stat().st_nlink == 1 or not os.path.samefile(
            dest, Path(res["store"]) / "blobs" / dest.name
        ))


class ModelStoreTests(IsolatedTestCase):
    def test_list_and_resolve_imported_model(self):
        from minillama import models
        write_gguf(self.models_dir / "hf.co-Abiray-Inkling-2-Mini-Uncensored-GGUF-Q8_0.gguf", 2048)
        write_gguf(self.models_dir / "hf.co-Abiray-Inkling-2-Mini-Uncensored-GGUF-Q8_0.mmproj.gguf", 256)
        found = models.list_models()
        names = [m.name for m in found]
        self.assertIn("hf.co-Abiray-Inkling-2-Mini-Uncensored-GGUF-Q8_0", names)
        info = models.resolve("hf.co/Abiray/Inkling-2-Mini-Uncensored-GGUF:Q8_0")
        self.assertEqual(info.name, "hf.co-Abiray-Inkling-2-Mini-Uncensored-GGUF-Q8_0")
        self.assertTrue(info.mmproj)

    def test_rm_never_touches_ollama_store(self):
        from minillama import models
        src = write_ollama_model(
            self.ollama_models,
            ("registry.ollama.ai", "library", "llama3", "latest"),
        )
        models.takeover_ollama(store=self.ollama_models)
        models.rm("llama3-latest")
        self.assertTrue(src["blob"].is_file())
        self.assertTrue(src["manifest"].is_file())
        self.assertFalse((self.models_dir / "llama3-latest.gguf").exists())

    def test_rm_unknown_model_raises_keyerror(self):
        from minillama import models
        with self.assertRaises(KeyError):
            models.rm("definitely-missing-model")


class TakeoverCliMessageTests(IsolatedTestCase):
    """CLI messages around uninstall safety (models.takeover_ollama + cli._takeover)."""

    def test_cli_zero_models_does_not_say_safe_to_uninstall(self):
        from helpers import SAFE_MSG, run_cli
        r = run_cli(["takeover", "ollama", "--no-test"])
        self.assertNotIn(SAFE_MSG.lower(), r.out.lower())
        self.assertNotRegex(r.out, r"(?i)safe to uninstall")

    def test_cli_import_ollama_is_an_alias_of_takeover(self):
        from helpers import SAFE_MSG, run_cli
        write_ollama_model(
            self.ollama_models,
            ("registry.ollama.ai", "library", "llama3", "latest"),
        )
        r = run_cli(["import", "ollama", "--no-test"])
        self.assertEqual(r.code, 0, r)
        self.assertTrue((self.models_dir / "llama3-latest.gguf").is_file())
        self.assertNotIn(SAFE_MSG.lower(), r.out.lower())  # --no-test must not claim it's safe

    def test_cli_all_tests_pass_says_safe(self):
        from helpers import SAFE_MSG_SUFFIX, run_cli
        from unittest import mock
        write_ollama_model(
            self.ollama_models,
            ("hf.co", "Abiray", "Inkling-2-Mini-Uncensored-GGUF", "Q8_0"),
        )
        with mock.patch("minillama.server.test_load", return_value=(True, "ok")):
            r = run_cli(["takeover", "ollama"])
        self.assertEqual(r.code, 0, r)
        self.assertIn("It's safe to uninstall Ollama now.", r.out)
        self.assertIn("All 1 Ollama models work in MiniLlama.", r.out)
        self.assertTrue(r.out.strip().endswith(SAFE_MSG_SUFFIX) or SAFE_MSG_SUFFIX in r.out)

    def test_cli_failed_test_load_says_not_safe(self):
        from helpers import SAFE_MSG, run_cli
        from unittest import mock
        write_ollama_model(
            self.ollama_models,
            ("registry.ollama.ai", "library", "broken", "latest"),
        )
        with mock.patch("minillama.server.test_load", return_value=(False, "oom")):
            r = run_cli(["takeover", "ollama"])
        self.assertNotEqual(r.code, 0, r)
        self.assertNotIn(SAFE_MSG, r.out)
        self.assertRegex(r.out, r"NOT safe to uninstall")
        self.assertIn("broken-latest", r.out)
