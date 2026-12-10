"""Use only generated files and mocked GitHub transport. No real repository is touched."""
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
if __package__:
    from . import mm08_storage as app
else:
    import mm08_storage as app


class StorageSafety(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home=Path(tmp.name).resolve()
        self.root=self.home/'dog and arm'
        self.root.mkdir()
        self.source=self.root/'copy.txt'
        self.source.write_bytes(b'synthetic')
        self.args=SimpleNamespace(root=self.root,selection=self.home/'selection.jsonl',log=self.home/'ledger.jsonl',apply=True)
        self.remote=self.source.read_bytes()
        self.head='f'*40
        self.row=dict(path=self.source.name,github_path='results/copy.txt',reason='synthetic spare',
                      sha256=hashlib.sha256(self.remote).hexdigest(),closed=True,unreferenced=True,disposable_copy=True)
        self.protected=[]
        self.mode=b'100644'
        self.on_head=lambda:None
        for obj,name,value in [(app,'H_DRIVE',self.root),(app,'index',lambda:dict(minimum_protected=self.protected)),
                               (app.subprocess,'Popen',self.pipe),(app.subprocess,'check_output',self.git)]:
            m=patch.object(obj,name,value)
            m.start()
            self.addCleanup(m.stop)

    def git(self,argv,**kwargs):
        command=argv[3]
        if command=='rev-parse':return b'f'*40+b'\n'
        if command=='ls-tree':return self.mode+b' blob '+b'd'*40+b'\tresults/copy.txt\0'
        if command=='ls-remote':
            self.on_head()
            return (self.head+'\trefs/heads/main\n').encode()
        if command=='remote' and argv[4]=='get-url':return app.REPO.encode()+b'\n'
        self.assertIn(command,('init','remote','config','fetch'))
        return b''

    def pipe(self,argv,**kwargs):
        self.assertEqual(argv[3:5],['cat-file','blob'])
        from contextlib import nullcontext
        return nullcontext(SimpleNamespace(stdout=io.BytesIO(self.remote),returncode=0))

    def check(self,**changes):
        self.args.selection.write_text(json.dumps(self.row|changes)+'\n')
        self.args.log=self.home/f'ledger{len(list(self.home.glob("ledger*")))}.jsonl'
        app.verify(self.args)
        return [json.loads(row) for row in self.args.log.read_text().splitlines()]

    def test_path_and_worktree(self):
        for path in ('.','..','../a','a/.','./file','C:/a','f:ads','\\server','a//b','CON.txt','LPT1.csv','x. /doc','a/*','.git/config','/tmp'):
            with self.subTest(path=path), self.assertRaises(ValueError):app.safe(path)
        (self.home/'.git').write_text('gitdir: elsewhere')
        with self.assertRaises(ValueError):self.check()
        self.assertTrue(self.source.exists())

    def test_links_and_dependencies(self):
        target=self.root/'data'
        target.mkdir()
        (target/'input.txt').write_bytes(self.remote)
        self.assertFalse(self.check(path='data/input.txt')[-1]['deleted'])
        self.assertTrue((target/'input.txt').exists())
        os.link(self.source,self.root/'twin.txt')
        self.assertFalse(self.check()[-1]['deleted'])
        self.assertTrue(self.source.exists())

    def test_no_apply_and_missing_checks(self):
        self.args.apply=False
        self.assertTrue(self.check()[-1]['verified'])
        self.assertTrue(self.source.exists())
        self.args.apply=True
        for change in ({'closed':False},{'unreferenced':1},{'disposable_copy':None},{'reason':' '},
                       {'sha256':'0'*64},{'github_path':'absent.txt'}):
            self.assertFalse(self.check(**change)[-1]['deleted'])
            self.assertTrue(self.source.exists())

    def test_protected_and_remote_mismatch(self):
        self.protected.append(dict(path='x',sha256=self.row['sha256']))
        self.assertFalse(self.check()[-1]['deleted'])
        self.protected.clear()
        self.mode=b'120000'
        self.assertFalse(self.check()[-1]['deleted'])
        self.mode=b'100644'
        self.remote=b'version https://git-lfs.github.com/spec/v1\n'
        self.assertFalse(self.check()[-1]['deleted'])
        self.remote=self.source.read_bytes()
        self.head='a'*40
        self.assertFalse(self.check()[-1]['deleted'])
        self.assertTrue(self.source.exists())

    def test_change_during_remote_check(self):
        self.on_head=lambda:self.source.write_bytes(b'replaced')
        self.assertFalse(self.check()[-1]['deleted'])
        self.assertEqual(self.source.read_bytes(),b'replaced')

    def test_server_only_known_unpinned_deploy(self):
        rel='L2/A/1701/deploy-u0001024.pt'
        src=self.root/rel
        src.parent.mkdir(parents=True)
        src.write_bytes(self.remote)
        assets=[]
        with patch.object(app,'D54',self.root),patch.object(app,'read',lambda _:dict(files=assets)):
            self.assertFalse(self.check()[-1]['deleted'])
            self.assertFalse(self.check(path=rel)[-1]['deleted'])
            assets.append(dict(path=str(src),sha256=self.row['sha256']))
            self.protected.append(dict(path=str(src),sha256='1'*64))
            self.assertFalse(self.check(path=rel)[-1]['deleted'])
            self.assertTrue(src.exists())
            self.protected.clear()
            self.assertTrue(self.check(path=rel)[-1]['deleted'])
            self.assertTrue(self.source.exists())

    def test_verified_copy_only(self):
        logs=self.check()
        self.assertEqual(logs[0]['action'],'before_unlink')
        self.assertTrue(logs[-1]['verified'] and logs[-1]['deleted'])
        self.assertFalse(self.source.exists())


if __name__=='__main__':
    unittest.main()
