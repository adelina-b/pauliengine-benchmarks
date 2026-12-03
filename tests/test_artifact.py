import itertools
import math
import hashlib
import re
import tarfile
import unittest
from benchmarks.cluster.model import digest, product_word, inputs
from benchmarks.cluster.ratio_extension import encode, decode, phase, reference_coefficients, packed
from benchmarks.cluster.sparse_refresh import reference
from pebench.data import ROOT,read,verify


class ArtifactTests(unittest.TestCase):
    def test_pauli_phases(self):
        for a,b in itertools.product('IXYZ',repeat=2):
            c,w=product_word(a,b)
            x,z=encode(a);u,v=encode(b)
            self.assertEqual(phase((x,z),(u,v)),c)
            self.assertEqual(decode((x^u,z^v),1),w)

    def test_recorded_operand(self):
        recipes=read(ROOT/'releases/paper-v1/data/ordinary/inputs.json')
        recipe=next(r for r in recipes.values() if 'operand_sha256' in r and r['n_qubits']<=64)
        task=dict(recipe,scan=recipe['input_scan']);self.assertEqual(digest(inputs(task)),recipe['operand_sha256'])

    def test_projected_coefficients(self):
        a=[('XI',1.),('YI',2.)];b=[('XI',3.),('ZI',4.)];targets=[encode(''.join(x)) for x in itertools.product('IXYZ',repeat=2)]
        for op in ('product','commutator'):
            full=reference(a,b,op);p=reference_coefficients(packed(a),packed(b),targets,op)
            for key,coeff in p.items():
                label=','.join(f'{i}{c}' for i,c in enumerate(decode(key,2)) if c!='I')
                self.assertAlmostEqual(abs(coeff-complex(*full.get(label,[0.,0.]))),0.)

    def test_release(self):
        report=verify(ROOT/'releases/paper-v1');self.assertEqual(report['ordinary']['timings'],414460)

    def test_public_source_snapshots(self):
        release=ROOT/'releases/paper-v1'
        snapshots=read(release/'provenance/source-snapshots.json')
        for snapshot in snapshots.values():
            with tarfile.open(release/snapshot['source_archive'],'r:gz') as archive:
                names=set()
                for member in archive:
                    self.assertTrue(member.isfile())
                    names.add(member.name)
                    data=archive.extractfile(member).read()
                    self.assertEqual(hashlib.sha256(data).hexdigest(),snapshot['files'][member.name]['public_sha256'])
                    self.assertIsNone(re.search(rb'--account=[A-Za-z0-9._-]+',data))
                self.assertEqual(names,set(snapshot['files']))

    def test_public_account_normalization(self):
        from tools.export_release import public
        self.assertEqual(public('--account=example-allocation'), '--account=<account>')
        self.assertEqual(public('/hpc/gpfs42/scratch/u/example-user/results'), '<cluster-work>/results')


if __name__=='__main__':unittest.main()
