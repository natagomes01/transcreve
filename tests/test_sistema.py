import importlib
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import transcreve  # noqa: E402


class PastaDoModelo(unittest.TestCase):
    def tearDown(self):
        importlib.reload(transcreve)

    def test_whisper_modelos_troca_a_pasta(self):
        with mock.patch.dict(os.environ, {"WHISPER_MODELOS": str(Path("/outro/disco/modelos"))}):
            importlib.reload(transcreve)
            self.assertEqual(transcreve.MODEL_DIR, Path("/outro/disco/modelos"))

    def test_sem_variavel_fica_no_cache_do_home(self):
        env = {k: v for k, v in os.environ.items() if k != "WHISPER_MODELOS"}
        with mock.patch.dict(os.environ, env, clear=True):
            importlib.reload(transcreve)
            self.assertEqual(transcreve.MODEL_DIR, Path.home() / ".cache" / "whisper-models")


class DicaDeInstalacao(unittest.TestCase):
    def falha(self, binario, plataforma):
        with mock.patch.object(transcreve.shutil, "which", return_value=None), \
             mock.patch.object(transcreve.sys, "platform", plataforma):
            with self.assertRaises(transcreve.Falha) as erro:
                transcreve.exige(binario)
        return str(erro.exception)

    def test_mac_usa_brew(self):
        self.assertIn("brew install whisper-cpp", self.falha("whisper-cli", "darwin"))

    def test_windows_usa_winget_e_o_zip(self):
        self.assertIn("winget install", self.falha("ffmpeg", "win32"))
        self.assertIn("whisper-blas-bin-x64", self.falha("whisper-cli", "win32"))


if __name__ == "__main__":
    unittest.main()
