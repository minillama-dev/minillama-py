"""Unit tests for ``minillama rm`` and ``minillama trash``.

Assumptions
- ``minillama rm <model>`` asks y/n and shows the model size. Answer ``n`` keeps
  the files; ``y`` deletes the GGUF and its mmproj from models_dir().
- ``minillama rm <model> --trash`` moves those files to a trash folder (under
  MiniLlama's data dir) instead of deleting them.
- ``minillama trash list`` lists trashed files; ``minillama trash empty`` clears
  the trash folder.
- rm refuses to delete a model that is currently loaded (it must not unload-and
  delete; the user has to unload first). Unknown names error cleanly (non-zero
  exit, no files changed).
- rm / trash only touch MiniLlama's models folder (and the MiniLlama trash
  folder). Ollama blobs, manifests, and any decoy files outside models_dir are
  left alone.
- Confirmation is via input(); tests mock stdin with 'y' / 'n'.
"""
from __future__ import annotations

from pathlib import Path

from helpers import IsolatedTestCase, control, run_cli, write_gguf, write_ollama_model


MODEL = "hf.co-Abiray-Inkling-2-Mini-Uncensored-GGUF-Q8_0"


class RmPromptTests(IsolatedTestCase):
    def setUp(self):
        super().setUp()
        self.put_model(MODEL)

    def _gguf(self) -> Path:
        return self.models_dir / f"{MODEL}.gguf"

    def _mmproj(self) -> Path:
        return self.models_dir / f"{MODEL}.mmproj.gguf"

    def test_rm_n_keeps_files(self):
        r = run_cli(["rm", MODEL], stdin="n\n")
        self.assertTrue(self._gguf().is_file())
        self.assertTrue(self._mmproj().is_file())
        # non-zero or zero are both acceptable as long as files stay; prefer 0/1
        self.assertIn(r.code, (0, 1), r)
        self.assertRegex(r.out, r"(?i)size|GB|MB|trash|delete|remove")

    def test_rm_y_deletes_model_and_mmproj_from_models_dir(self):
        r = run_cli(["rm", MODEL], stdin="y\n")
        self.assertEqual(r.code, 0, r)
        self.assertFalse(self._gguf().exists(), "rm y must remove the GGUF from models_dir")
        self.assertFalse(self._mmproj().exists(), "rm y must remove the mmproj from models_dir")
        # default rm is a delete, not a trash move
        leftovers = [p for p in self.data_dir.rglob("*")
                     if p.is_file() and MODEL in p.name and p.suffix in (".gguf",)]
        self.assertEqual(leftovers, [], f"rm without --trash should delete, not leave {leftovers}")

    def test_rm_shows_size_in_the_prompt(self):
        r = run_cli(["rm", MODEL], stdin="n\n")
        self.assertRegex(r.out, r"(?i)(\d+(\.\d+)?\s*(GB|MB|KiB|bytes)|size)")


class RmTrashTests(IsolatedTestCase):
    def setUp(self):
        super().setUp()
        self.put_model(MODEL)

    def _trashed(self):
        hits = []
        for p in self.data_dir.rglob("*"):
            if p.is_file() and MODEL in p.name and p.suffix == ".gguf":
                if self.models_dir.resolve() not in p.resolve().parents and p.parent.resolve() != self.models_dir.resolve():
                    hits.append(p)
        return hits

    def test_rm_trash_moves_to_trash_folder(self):
        r = run_cli(["rm", MODEL, "--trash"], stdin="y\n")
        self.assertEqual(r.code, 0, r)
        self.assertFalse((self.models_dir / f"{MODEL}.gguf").exists())
        self.assertFalse((self.models_dir / f"{MODEL}.mmproj.gguf").exists())
        trashed = self._trashed()
        self.assertTrue(trashed, " --trash must move the files into a MiniLlama trash folder")
        self.assertTrue(any(MODEL in p.name and "mmproj" not in p.name.lower() for p in trashed))
        self.assertTrue(any("mmproj" in p.name.lower() for p in trashed))

    def test_trash_list_shows_trashed_files(self):
        run_cli(["rm", MODEL, "--trash"], stdin="y\n")
        r = run_cli(["trash", "list"])
        self.assertEqual(r.code, 0, r)
        self.assertIn(MODEL, r.out)

    def test_trash_empty_clears_trash(self):
        run_cli(["rm", MODEL, "--trash"], stdin="y\n")
        r = run_cli(["trash", "empty"])
        self.assertEqual(r.code, 0, r)
        self.assertFalse(self._trashed(), "trash empty must clear the trash folder")
        # original files must not come back
        self.assertFalse((self.models_dir / f"{MODEL}.gguf").exists())


class RmSafetyTests(IsolatedTestCase):
    def test_rm_refuses_if_model_is_loaded(self):
        self.put_model(MODEL)
        self.start_proxy()
        st, body, _ = control(self.port, "POST", "/minillama/load",
                              {"model": MODEL, "ctx": 512}, timeout=20)
        self.assertEqual(st, 200)
        self.assertTrue(body.get("running"))
        r = run_cli(["rm", MODEL], stdin="y\n")
        self.assertNotEqual(r.code, 0, "rm must refuse to delete a loaded model")
        self.assertTrue((self.models_dir / f"{MODEL}.gguf").is_file())
        self.assertTrue((self.models_dir / f"{MODEL}.mmproj.gguf").is_file())
        st, ps, _ = control(self.port, "GET", "/minillama/ps")
        self.assertTrue(ps.get("running"), "rm must not unload a loaded model as a side effect")

    def test_rm_unknown_model_errors_cleanly(self):
        write_gguf(self.models_dir / f"{MODEL}.gguf", 1024)
        r = run_cli(["rm", "no-such-model-xyz"], stdin="y\n")
        self.assertNotEqual(r.code, 0, r)
        self.assertTrue((self.models_dir / f"{MODEL}.gguf").is_file())
        self.assertRegex(r.out, r"(?i)not found|unknown|error")

    def test_rm_never_touches_files_outside_models_dir(self):
        self.put_model(MODEL)
        src = write_ollama_model(
            self.ollama_models,
            ("hf.co", "Abiray", "Inkling-2-Mini-Uncensored-GGUF", "Q8_0"),
        )
        decoy_dir = self.user / "outside"
        decoy_dir.mkdir(parents=True, exist_ok=True)
        decoy = decoy_dir / f"{MODEL}.gguf"
        write_gguf(decoy, 2048)
        # a similarly named file sitting next to the project, not in models_dir
        sibling = self.root / f"{MODEL}.gguf"
        write_gguf(sibling, 2048)
        blob_before = src["blob"].read_bytes()
        decoy_before = decoy.read_bytes()

        r = run_cli(["rm", MODEL], stdin="y\n")
        self.assertEqual(r.code, 0, r)
        self.assertFalse((self.models_dir / f"{MODEL}.gguf").exists())
        self.assertTrue(src["blob"].is_file())
        self.assertTrue(src["manifest"].is_file())
        self.assertEqual(src["blob"].read_bytes(), blob_before)
        self.assertTrue(decoy.is_file())
        self.assertEqual(decoy.read_bytes(), decoy_before)
        self.assertTrue(sibling.is_file())
