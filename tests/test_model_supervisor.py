#!/usr/bin/env python3

import importlib.util
import unittest
from unittest.mock import patch
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location(
    "ds4_model_supervisor", ROOT / "scripts" / "ds4_model_supervisor.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ModelSupervisorProfilesTest(unittest.TestCase):
    def setUp(self):
        self.profiles = MODULE.model_profiles()
        self.supervisor = MODULE.ModelSupervisor(
            "100.109.208.12", 8000, "test-token", 10)

    def test_profile_catalog_matches_pi_gui_contract(self):
        self.assertEqual(set(self.profiles), {
            "deepseek-v4", "deepseek-v4-vision", "deepseek-v41",
            "glm53", "glm53-vision", "qwen-next", "qwen-next-vision",
            "qwen4-35b", "qwen4-35b-vision", "qwen4-35b-dflash",
            "mistral5-nano", "mistral5-nano-uncensored",
            "qwen35", "qwen27-q8", "qwen27-q4", "darkstar-qwen27",
            "glm53-uncensored", "glm53-uncensored-vision",
        })
        self.assertEqual(self.profiles["deepseek-v4"].context, 262144)
        self.assertEqual(self.profiles["glm53"].context, 262144)
        self.assertEqual(self.profiles["qwen-next"].context, 262144)
        self.assertEqual(self.profiles["qwen4-35b"].context, 262144)
        self.assertEqual(self.profiles["qwen4-35b-vision"].context, 262144)
        self.assertEqual(self.profiles["qwen35"].context, 262144)
        self.assertEqual(self.profiles["qwen27-q8"].context, 131072)
        self.assertEqual(self.profiles["qwen27-q4"].context, 131072)
        self.assertEqual(self.profiles["darkstar-qwen27"].context, 131072)

    def test_darkstar_uses_its_own_weights_and_mtp(self):
        profile = self.profiles["darkstar-qwen27"]
        self.assertEqual(profile.model_id, "qwen")
        self.assertFalse(profile.disk_kv)
        self.assertIn("darkstar-qwen27", profile.model)
        self.assertIn("darkstar-qwen27", profile.mtp_head)
        self.assertNotEqual(profile.mtp_head, self.profiles["qwen27-q4"].mtp_head)

    def test_commands_bind_only_the_requested_tailscale_address(self):
        command = self.supervisor._worker_command(self.profiles["glm53"])
        self.assertEqual(command[command.index("--host") + 1], "100.109.208.12")
        self.assertEqual(command[command.index("--port") + 1], "8000")
        self.assertIn("--mtp", command)
        self.assertIn("--mtp-exact-sampling", command)

    def test_small_qwen_omits_unsupported_disk_kv(self):
        command = self.supervisor._worker_command(self.profiles["qwen27-q4"])
        self.assertNotIn("--kv-disk-dir", command)
        self.assertIsNotNone(self.profiles["qwen27-q4"].mtp_head)

    def test_uncensored_profiles_are_bounded_source_matched_and_isolated(self):
        for name in ("glm53-uncensored", "glm53-uncensored-vision"):
            profile = self.profiles[name]
            command = self.supervisor._worker_command(profile)
            self.assertEqual(profile.context, 4096)
            self.assertEqual(profile.prefill_chunk, 512)
            self.assertIn("Uncensored", profile.model)
            self.assertIn("Provisional", profile.model)
            self.assertIsNone(profile.mtp_head)  # Embedded modified-source head.
            if name == "glm53-uncensored":
                self.assertIn("--mtp-exact-sampling", command)
            else:
                self.assertIn("--mtp", command)
                self.assertIn("--mtp-exact-sampling", command)
                self.assertEqual(self.supervisor._worker_environment(profile)["DS4_PROMPT_LOOKUP_DISABLE"], "1")
            self.assertEqual(Path(command[command.index("--kv-disk-dir") + 1]).name, name)
            self.assertTrue(all("Uncensored" in p for p in self.supervisor._dependencies(profile)))
        self.assertIn("--vision", self.profiles["glm53-uncensored-vision"].extra)

    def test_new_resource_policy_does_not_change_existing_profiles(self):
        with patch.dict(MODULE.os.environ, {"DS4_GLM53_PREFILL_CHUNK": "999", "DS4_QWEN_MTP_HEAD": "inherited"}):
            old = self.supervisor._worker_environment(self.profiles["glm53"])
            new = self.supervisor._worker_environment(self.profiles["glm53-uncensored"])
            self.assertEqual(old["DS4_GLM53_PREFILL_CHUNK"], "999")
            self.assertEqual(new["DS4_GLM53_PREFILL_CHUNK"], "512")
            self.assertNotIn("DS4_QWEN_MTP_HEAD", old)
            self.assertNotIn("DS4_QWEN_MTP_HEAD", new)
        old_command = self.supervisor._worker_command(self.profiles["glm53"])
        self.assertEqual(old_command[old_command.index("--kv-disk-dir") + 1], str(self.supervisor.cache_dir))
        self.assertEqual(self.profiles["glm53"].context, 262144)

    def test_qwen4_35b_profiles_enable_nax_and_mtp_tuning(self):
        for name in ("qwen4-35b", "qwen4-35b-vision"):
            profile = self.profiles[name]
            self.assertEqual(profile.model_id, "qwen4-35b-a3b")
            self.assertEqual(Path(profile.model).name, "Qwen4-35B-A3B-Uncensored-DS4-Q8_ROW_MOE.gguf")
            command = self.supervisor._worker_command(profile)
            self.assertIn("--mtp", command)
            self.assertIn("--mtp-exact-sampling", command)
            self.assertEqual(Path(command[command.index("--kv-disk-dir") + 1]).name, "qwen4-35b")
            env = self.supervisor._worker_environment(profile)
            self.assertEqual(env["DS4_QWEN4_MOE_MM_NAX"], "2")
            self.assertEqual(env["DS4_QWEN4_MTP_DRAFT_ROWS"], "65536")
            self.assertEqual(env["DS4_QWEN4_MTP_DEPTH"], "auto")
            self.assertEqual(env["DS4_METAL_Q8_ROW_INT8"], "1")
        self.assertIn("--vision", self.profiles["qwen4-35b-vision"].extra)
        df = self.profiles["qwen4-35b-dflash"]
        self.assertEqual(df.model_id, "qwen4-35b-a3b")
        self.assertEqual(df.context, 262144)
        df_cmd = self.supervisor._worker_command(df)
        self.assertIn("--dflash", df_cmd)
        self.assertIn("--vision", df_cmd)
        self.assertEqual(Path(df_cmd[df_cmd.index("--dflash") + 1]).name, "Qwen4-35B-A3B-DFlash2.gguf")
        self.assertTrue(any(Path(p).name == "Qwen4-35B-A3B-DFlash2.gguf" for p in self.supervisor._dependencies(df)))
        self.assertTrue(any(Path(p).name == "mmproj-Qwen4-35B-A3B-Uncensored-F16.gguf" for p in self.supervisor._dependencies(df)))
        for name in ("mistral5-nano", "mistral5-nano-uncensored"):
            m5 = self.profiles[name]
            self.assertEqual(m5.model_id, "mistral-5-nano")
            self.assertEqual(m5.context, 262144)
            m5_cmd = self.supervisor._worker_command(m5)
            self.assertIn("--mtp", m5_cmd)
            self.assertEqual(Path(m5_cmd[m5_cmd.index("--kv-disk-dir") + 1]).name, name)
            m5_env = self.supervisor._worker_environment(m5)
            self.assertEqual(m5_env["DS4_M5_MTP_DRAFT_ROWS"], "65536")
            self.assertEqual(m5_env["DS4_M5_MTP_DEPTH"], "auto")
            self.assertEqual(m5_env["DS4_METAL_Q8_ROW_INT8"], "1")
        self.assertIn("OBLITERATED", self.profiles["mistral5-nano-uncensored"].model)
        self.assertNotEqual(
            self.profiles["mistral5-nano"].model,
            self.profiles["mistral5-nano-uncensored"].model,
        )
        for name in ("qwen-next", "qwen-next-vision"):
            env = self.supervisor._worker_environment(self.profiles[name])
            self.assertEqual(env["DS4_METAL_Q8_ROW_INT8"], "1")
        for name in ("glm53", "deepseek-v4"):
            env = self.supervisor._worker_environment(self.profiles[name])
            self.assertNotIn("DS4_METAL_Q8_ROW_INT8", env)

    def test_deepseek_v41_auto_upgrades_to_1214_tq2_when_present(self):
        orig_is_file = Path.is_file

        def fake_is_file(path_self: Path) -> bool:
            if path_self.name == "DeepSeek-V4.1-Flash-1214-TQ2-TQ2_5-layer.gguf":
                return True
            return orig_is_file(path_self)

        with patch.object(Path, "is_file", autospec=True, side_effect=fake_is_file):
            profiles = MODULE.model_profiles()
        v41 = profiles["deepseek-v41"]
        self.assertEqual(v41.model_id, "deepseek-v4.1-flash")
        self.assertEqual(v41.context, 32768)
        self.assertEqual(Path(v41.model).name, "DeepSeek-V4.1-Flash-1214-TQ2-TQ2_5-layer.gguf")
        self.assertEqual(v41.cache_namespace, "deepseek-v41-tq2")
        self.assertEqual(Path(v41.server_root).name, "ds4-v41-upstream")
        cmd = self.supervisor._worker_command(v41)
        self.assertEqual(Path(cmd[0]).parent.name, "ds4-v41-upstream")
        self.assertIn("--ssd-streaming", cmd)
        self.assertNotIn("--engram", cmd)
        self.assertEqual(Path(cmd[cmd.index("--vision") + 1]).name, "DeepSeek-V4.1-Flash-1214-Vision.gguf")
        self.assertEqual(Path(cmd[cmd.index("--kv-disk-dir") + 1]).name, "deepseek-v41-tq2")

    def test_every_required_artifact_is_installed(self):
        for name, profile in self.profiles.items():
            with self.subTest(profile=name):
                for path in self.supervisor._dependencies(profile):
                    self.assertTrue(Path(path).is_file(), path)


if __name__ == "__main__":
    unittest.main()
