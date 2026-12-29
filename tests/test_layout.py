import json
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as handle:
        return json.load(handle)


class LayoutTests(unittest.TestCase):
    def test_marketplace_plugins_and_skills(self):
        market = load(".claude-plugin", "marketplace.json")
        self.assertEqual(market["name"], "lucian-skills")
        for entry in market["plugins"]:
            name, source = entry["name"], entry["source"]
            manifest = load(source, ".claude-plugin", "plugin.json")
            self.assertEqual(manifest["name"], name)
            skill = os.path.join(ROOT, source, "skills", name)
            with open(os.path.join(skill, "SKILL.md"), encoding="utf-8") as handle:
                text = handle.read()
            self.assertRegex(text, rf"\A---\nname: {name}\ndescription: .+\n---\n")
            self.assertLess(len(text.split("---\n", 2)[2].splitlines()), 90)
            for script in re.findall(r"\$\{CLAUDE_SKILL_DIR\}/([\w/.]+)", text):
                self.assertTrue(os.path.isfile(os.path.join(skill, script)), script)


if __name__ == "__main__":
    unittest.main()
