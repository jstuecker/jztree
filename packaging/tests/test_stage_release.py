"""Release selection rejects incomplete or mixed builds before staging files."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

spec = importlib.util.spec_from_file_location('stage_release', Path(__file__).parents[1] / 'stage-release.py')
staging = importlib.util.module_from_spec(spec)
spec.loader.exec_module(staging)


class StageReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for mode, tags in {'main': ['py3'], 'cu12': ['cp311','cp312','cp313'],
                           'cu13': ['cp311','cp312','cp313','cp314']}.items():
            directory = self.root / 'packaging/output' / mode
            directory.mkdir(parents=True)
            wheels = {}
            for tag in tags:
                name = 'jztree' if mode == 'main' else 'jztree_'+mode
                wheel = directory / f'{name}-1.2.0-{tag}-none-any.whl'
                with zipfile.ZipFile(wheel, 'w') as archive:
                    archive.writestr(f'{name}-1.2.0.dist-info/METADATA',
                        f'Name: {name.replace("_", "-")}\nVersion: 1.2.0\n')
                wheels[str(wheel.relative_to(self.root))] = hashlib.sha256(wheel.read_bytes()).hexdigest()
            (directory/'latest.json').write_text(json.dumps(dict(source='same-source',wheels=wheels)))

    def test_complete_selection_and_no_overwrite(self):
        dest = self.root/'release'
        staging.stage(self.root,dest)
        self.assertEqual(len(list(dest.glob('*.whl'))),8)
        with self.assertRaises(FileExistsError): staging.stage(self.root,dest)

    def test_subset_manifest_rejected(self):
        p=self.root/'packaging/output/cu13/latest.json';v=json.loads(p.read_text())
        v['wheels'].pop(next(iter(v['wheels'])));p.write_text(json.dumps(v))
        with self.assertRaisesRegex(ValueError,'Incomplete'): staging.stage(self.root,self.root/'release')
        self.assertFalse((self.root/'release').exists())

    def test_mixed_source_rejected(self):
        p=self.root/'packaging/output/cu12/latest.json';v=json.loads(p.read_text())
        v['source']='different-source';p.write_text(json.dumps(v))
        with self.assertRaisesRegex(ValueError,'different source'): staging.stage(self.root,self.root/'release')
