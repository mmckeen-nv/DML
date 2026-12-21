"""Unit checks for the opt-in tool delivery stage."""
import dataclasses
import json
import unittest

from daystrom_dml.tool_delivery import Delivery


class ToolDeliveryTests(unittest.TestCase):
    def setUp(self):
        self.raw = "\n".join(f"component {i} offset={i+3} signal=active" for i in range(230))
        self.store = Delivery()

    def test_select_and_restore(self):
        raw = self.raw.replace("component 101", "target_offset")
        entry = self.store.select("read", raw, "locate target_offset")
        self.assertIn("target_offset", entry.excerpt)
        self.assertEqual(entry, self.store.select("read", raw, "other detail"))
        self.assertEqual(raw, self.store.restore(entry.handle))
        with self.assertRaises(KeyError):
            Delivery().restore(entry.handle)
        self.store.records[entry.handle] = dataclasses.replace(entry, source="wrong")
        with self.assertRaises(ValueError):
            self.store.restore(entry.handle)

    def test_skip(self):
        self.assertIsNone(Delivery(capacity=10).select("read", self.raw))
        self.assertIsNone(self.store.select("write", self.raw))
        for q in ("read entire file", "all rows", "every record", "largest offset"):
            self.assertIsNone(self.store.select("read", self.raw, q))
        for body in (self.raw+"\nerror", self.raw+"\nTraceback", "x"*10000,
                     json.dumps({"exit_code": 1, "output": self.raw})):
            self.assertIsNone(self.store.select("bash", body))

    def test_table(self):
        rows = [dict(component_identifier=i, measured_pressure_kpa=300+i) for i in range(150)]
        raw = json.dumps(rows)
        entry = self.store.select("bash", raw)
        data = json.loads(entry.excerpt.split("\n", 1)[1])
        self.assertEqual(rows, [dict(zip(data["columns"], r)) for r in data["rows"]])
        self.assertEqual(raw, self.store.restore(entry.handle))

    def test_hermes(self):
        raw = json.dumps(dict(content=self.raw, truncated=False))
        entry = self.store.select("read_file", raw)
        self.assertIn("DML excerpt", json.loads(entry.excerpt)["content"])
        self.assertEqual(raw, self.store.restore(entry.handle))
        self.assertIsNone(self.store.select("read_file", json.dumps(dict(content=self.raw, truncated=True))))
